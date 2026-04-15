"""
score_variants.py
─────────────────
Score one or more variants with AlphaGenome's recommended variant scorers
across ALL output types and ALL tissues/cell types, then save a tidy
per-track score table for downstream prioritization.

Covers: DNASE, ATAC, CHIP_TF, CHIP_HISTONE, CAGE, PROCAP, RNA_SEQ,
        SPLICE_SITES, SPLICE_SITE_USAGE, SPLICE_JUNCTIONS, CONTACT_MAPS

Input formats
-------------
VCF (.vcf / .vcf.gz):
    Standard VCF — uses CHROM, POS, REF, ALT columns.

TSV/CSV (.tsv / .csv / .txt):
    Tab or comma separated with columns: chrom, pos, ref, alt
    Optional extra columns (e.g. variant_id, gene) are preserved.

Output
------
<output>.tsv
    Full tidy per-track scores for all scorers, output types, and tissues.
    One row per variant × scorer × track. Columns include:
      variant_id, output_type, variant_scorer, track_name,
      biosample_name, ontology_curie, transcription_factor,
      histone_mark, gene_name, raw_score

<output>_summary.tsv
    One row per variant. Max |raw_score| per output type as columns.
    Sorted by max score across all output types — use this for ranking.

score_plots/<variant_id>_scores.png
    Horizontal bar chart of top N tracks by |raw_score| per variant.

Usage
-----
# Score a single variant (all assays, all tissues):
    python scripts/score_variants.py \\
        --input variants.tsv \\
        --output results/scores.tsv

# Score a VCF:
    python scripts/score_variants.py \\
        --input variants.vcf \\
        --output results/scores.tsv

# Only save accessibility + TF binding + splicing (skip RNA/histone):
    python scripts/score_variants.py \\
        --input variants.tsv \\
        --output-types DNASE,ATAC,CHIP_TF,SPLICE_SITE_USAGE,SPLICE_JUNCTIONS \\
        --output results/scores.tsv

# Cap to N variants for testing:
    python scripts/score_variants.py \\
        --input variants.tsv \\
        --max-variants 5 \\
        --output results/test_scores.tsv

# Automatically visualize top N hits after scoring:
    python scripts/score_variants.py \\
        --input variants.tsv \\
        --output results/scores.tsv \\
        --plot-top 5

On HPC via Singularity:
    singularity exec --nv \\
        --env HF_HOME=/zata/zippy/andrewsg/hf_cache \\
        -B /data/:/data/ -B /zata/:/zata/ \\
        /zata/zippy/andrewsg/bin/alphagenome.sif \\
        python scripts/score_variants.py \\
            --input variants.tsv \\
            --output results/scores.tsv
"""

import argparse
import gzip
import os
import sys
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# All output types supported by the recommended scorers
ALL_OUTPUT_TYPES = [
    "DNASE", "ATAC", "CHIP_TF", "CHIP_HISTONE", "CAGE", "PROCAP",
    "RNA_SEQ", "RNA_SEQ_ACTIVE",
    "SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS",
    "CONTACT_MAPS", "POLYADENYLATION",
    "DNASE_ACTIVE", "ATAC_ACTIVE", "CHIP_TF_ACTIVE",
    "CHIP_HISTONE_ACTIVE", "CAGE_ACTIVE", "PROCAP_ACTIVE",
]

# Reuse tissue lookup from variant_effect.py if available
sys.path.insert(0, str(Path(__file__).parent))
try:
    from variant_effect import resolve_ontology_terms
except ImportError:
    def resolve_ontology_terms(t):
        return [t.strip()]


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="AlphaGenome batch variant scorer — all assays, all tissues",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", "-i", required=True, type=Path,
                        help="Input variants file (VCF or TSV/CSV)")
    parser.add_argument("--output", "-o", required=True, type=Path,
                        help="Output TSV path for full scored table")
    parser.add_argument(
        "--output-types", default=None,
        help=(
            "Comma-separated subset of output types to score. "
            "Default: all types covered by RECOMMENDED_VARIANT_SCORERS. "
            "Example: DNASE,ATAC,CHIP_TF,SPLICE_SITE_USAGE"
        ),
    )
    parser.add_argument(
        "--folds", default="all_folds",
        choices=["all_folds", "fold1", "fold2", "fold3", "fold4", "fold5"],
        help="Model fold to load (default: all_folds)",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=None,
        help="HuggingFace cache directory",
    )

    parser.add_argument(
        "--plot-top", type=int, default=0,
        help="Auto-visualize top N variants by max |score| (default: 0 = off)",
    )
    parser.add_argument(
        "--plot-interval-size", type=int, default=32768,
        help="Interval size for --plot-top visualizations (default: 32768)",
    )
    parser.add_argument(
        "--max-variants", type=int, default=None,
        help="Cap number of variants to score, useful for testing",
    )
    parser.add_argument(
        "--top-n-plot", type=int, default=30,
        help="Number of top tracks to show in per-variant bar plot (default: 30)",
    )
    return parser.parse_args()


# ── Input parsing ─────────────────────────────────────────────────────────────

def parse_vcf(path: Path) -> pd.DataFrame:
    rows = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            chrom, pos, vid, ref, alt = parts[:5]
            for a in alt.split(","):
                rows.append({
                    "chrom": chrom, "pos": int(pos), "ref": ref, "alt": a.strip(),
                    "variant_id": vid if vid != "." else f"{chrom}:{pos}:{ref}:{a}",
                })
    df = pd.DataFrame(rows)
    print(f"[INFO] Parsed {len(df)} variant(s) from VCF")
    return df


def parse_tsv(path: Path) -> pd.DataFrame:
    sep = "," if path.suffix == ".csv" else "\t"
    df = pd.read_csv(path, sep=sep, dtype={"chrom": str, "pos": int,
                                            "ref": str, "alt": str})
    df.columns = [c.lower().strip() for c in df.columns]
    missing = {"chrom", "pos", "ref", "alt"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")
    if "variant_id" not in df.columns:
        df["variant_id"] = (df["chrom"].astype(str) + ":" + df["pos"].astype(str)
                            + ":" + df["ref"] + ":" + df["alt"])
    print(f"[INFO] Parsed {len(df)} variant(s) from TSV/CSV")
    return df


def load_variants(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".vcf" or str(path).endswith(".vcf.gz"):
        return parse_vcf(path)
    elif suffix in (".tsv", ".csv", ".txt"):
        return parse_tsv(path)
    else:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as f:
            first = f.readline()
        return parse_vcf(path) if first.startswith("##fileformat=VCF") else parse_tsv(path)


# ── Scoring ───────────────────────────────────────────────────────────────────


def build_scorers(output_type_filter=None):
    """
    Build scorer list from RECOMMENDED_VARIANT_SCORERS.

    Covers all output types: DNASE, ATAC, CHIP_TF, CHIP_HISTONE, CAGE,
    PROCAP, RNA_SEQ, RNA_SEQ_ACTIVE, SPLICE_SITES, SPLICE_SITE_USAGE,
    SPLICE_JUNCTIONS, CONTACT_MAPS, POLYADENYLATION, and *_ACTIVE variants.

    RNA-seq uses GeneMaskLFCScorer which requires no external GTF —
    the research model handles gene annotation internally.
    """
    from alphagenome.models.variant_scorers import RECOMMENDED_VARIANT_SCORERS

    if output_type_filter is None:
        scorers = list(RECOMMENDED_VARIANT_SCORERS.values())
        names = list(RECOMMENDED_VARIANT_SCORERS.keys())
    else:
        filter_set = {o.strip().upper() for o in output_type_filter.split(",")}
        scorers = [v for k, v in RECOMMENDED_VARIANT_SCORERS.items()
                   if k.upper() in filter_set]
        names = [k for k in RECOMMENDED_VARIANT_SCORERS.keys()
                 if k.upper() in filter_set]
        missing = filter_set - set(RECOMMENDED_VARIANT_SCORERS.keys())
        if missing:
            print(f"[WARN] Output types not in RECOMMENDED_VARIANT_SCORERS: {missing}")
            print(f"[INFO] Available: {list(RECOMMENDED_VARIANT_SCORERS.keys())}")

    print(f"[INFO] Using {len(scorers)} scorer(s): {names}")
    return scorers


def score_one_variant(model, variant, scorers):
    """
    Score a single variant across all scorers.
    Returns a tidy DataFrame with all tracks and tissues.
    """
    from alphagenome.models import variant_scorers

    interval = variant.reference_interval.resize(2**20)  # 1MB centred on variant

    score_results = model.score_variant(
        interval=interval,
        variant=variant,
        variant_scorers=scorers,
    )

    tidy_df = variant_scorers.tidy_scores(score_results)
    return tidy_df


# ── Score bar plot ────────────────────────────────────────────────────────────

# ── Scorer groups for separate plots ─────────────────────────────────────────
SCORER_GROUPS = {
    "chromatin": {
        "match": ["DIFF_LOG2_SUM"],
        "output_types": ["ATAC", "DNASE", "CHIP_TF", "CHIP_HISTONE",
                         "CAGE", "PROCAP", "CONTACT_MAPS"],
        "xlabel": "Raw score  DIFF_LOG2_SUM  (positive = ALT gain, negative = ALT loss)",
        "title_suffix": "Chromatin / TF binding  (CenterMask DIFF_LOG2_SUM)",
    },
    "expression": {
        "match": ["GeneMaskLFCScorer"],
        "output_types": ["RNA_SEQ"],
        "xlabel": "Raw score  GeneMaskLFC  (positive = ALT gain, negative = ALT loss)",
        "title_suffix": "Gene expression  (GeneMaskLFC — per gene body)",
    },
    "splicing": {
        "match": ["GeneMaskSplicingScorer", "SpliceJunctionScorer"],
        "output_types": ["SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS"],
        "xlabel": "Raw score  GeneMaskSplicing  (delta PSI — positive = ALT gain)",
        "title_suffix": "Splicing  (GeneMaskSplicing — per gene)",
    },
}


def _label(r):
    parts = [f"[{r.output_type}]", str(r.biosample_name)[:25]]
    tf = getattr(r, "transcription_factor", None)
    hm = getattr(r, "histone_mark", None)
    gn = getattr(r, "gene_name", None)
    if pd.notna(tf): parts.append(str(tf))
    elif pd.notna(hm): parts.append(str(hm))
    elif pd.notna(gn): parts.append(str(gn))
    return " | ".join(parts)


def _make_bar_plot(df: pd.DataFrame, variant_id: str, output_path: Path,
                   n: int, xlabel: str, title_suffix: str):
    """Draw and save a single horizontal bar chart. Returns True if saved."""
    if df.empty:
        return False
    df = df.copy()
    df["abs_score"] = df["raw_score"].abs()
    top = df.nlargest(n, "abs_score")

    colors = ["crimson" if s > 0 else "steelblue" for s in top["raw_score"]]
    labels = [_label(r) for r in top.itertuples()]

    fig, ax = plt.subplots(figsize=(12, max(4, len(top) * 0.38 + 1.5)))
    ax.barh(range(len(top)), top["raw_score"].values, color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(
        f"{variant_id}\n{title_suffix}  |  top {len(top)}  |  "
        f"red=ALT gain, blue=ALT loss",
        fontsize=9,
    )
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Score plot: {output_path}")
    return True


def plot_score_summary(score_df: pd.DataFrame, variant_id: str,
                       output_path: Path, n: int = 30):
    """
    Generate one bar chart per scorer group:
      <stem>_chromatin_scores.png  — ATAC/DNase/CHIP_TF/CHIP_HISTONE (DIFF_LOG2_SUM)
      <stem>_expression_scores.png — RNA_SEQ gene body LFC (GeneMaskLFC)
      <stem>_splicing_scores.png   — splice site / usage delta PSI (GeneMaskSplicing)
    Only creates a file for groups that have data.
    """
    # Exclude ACTIVE_SUM and GeneMaskActiveScorer from all plots
    diff_df = score_df[
        ~score_df["variant_scorer"].str.contains("ACTIVE_SUM|GeneMaskActiveScorer", na=False)
    ].copy()

    stem = output_path.with_suffix("")  # strip .png
    any_plotted = False

    for group_name, cfg in SCORER_GROUPS.items():
        mask = (
            diff_df["variant_scorer"].apply(
                lambda s: any(m in str(s) for m in cfg["match"])
            ) |
            diff_df["output_type"].isin(cfg["output_types"])
        )
        group_df = diff_df[mask]
        if group_df.empty:
            continue
        group_path = Path(f"{stem}_{group_name}_scores.png")
        if _make_bar_plot(group_df, variant_id, group_path, n,
                          cfg["xlabel"], cfg["title_suffix"]):
            any_plotted = True

    if not any_plotted:
        print(f"[WARN] No differential scores to plot for {variant_id}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("=" * 60)
    print("  AlphaGenome — Batch Variant Scorer")
    print("  (All assays · All tissues · All scorers)")
    print("=" * 60)

    if args.cache_dir:
        os.environ["HF_HOME"] = str(args.cache_dir)

    # Load variants
    variants_df = load_variants(args.input)
    if args.max_variants:
        variants_df = variants_df.head(args.max_variants)
        print(f"[INFO] Capped at {args.max_variants} variant(s) (--max-variants)")
    print(f"[INFO] Scoring {len(variants_df)} variant(s)")

    # Build scorers
    scorers = build_scorers(args.output_types)

    # Load model
    print(f"\n[INFO] Loading model (folds={args.folds}) …")
    from alphagenome_research.model import dna_model
    t0 = time.time()
    model = dna_model.create_from_huggingface(args.folds)
    print(f"[OK] Model loaded in {time.time()-t0:.1f}s")

    # Score each variant
    all_dfs = []
    n_total = len(variants_df)

    for idx, row in variants_df.iterrows():
        vid = row.get("variant_id", f"{row.chrom}:{row.pos}:{row.ref}:{row.alt}")
        print(f"\n[{idx+1}/{n_total}] {vid}")

        try:
            from alphagenome.data import genome
            variant = genome.Variant(
                chromosome=str(row.chrom),
                position=int(row.pos),
                reference_bases=str(row.ref).upper(),
                alternate_bases=str(row.alt).upper(),
                name=vid,
            )

            t0 = time.time()
            tidy_df = score_one_variant(model, variant, scorers)
            print(f"  {len(tidy_df):,} track scores in {time.time()-t0:.1f}s")

            # Attach any extra metadata columns from input (e.g. gene, notes)
            extra = {k: row[k] for k in row.index
                     if k not in ("chrom", "pos", "ref", "alt", "variant_id")}
            for k, v in extra.items():
                tidy_df[k] = v

            all_dfs.append(tidy_df)

        except Exception as e:
            print(f"  [FAIL] {e}")
            traceback.print_exc()

    if not all_dfs:
        print("\n[ERROR] No variants scored successfully.")
        sys.exit(1)

    # Concatenate all results
    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df["abs_raw_score"] = full_df["raw_score"].abs()

    # Save full table
    args.output.parent.mkdir(parents=True, exist_ok=True)
    full_df.sort_values("abs_raw_score", ascending=False).to_csv(
        args.output, sep="\t", index=False
    )
    print(f"\n[OK] Full scores ({len(full_df):,} rows): {args.output}")

    # ── Summary table: max |score| per variant per output type ───────────────
    # Focus on DIFF scorers for the summary (most interpretable for ranking)
    # Ensure variant_id is a plain string (tidy_scores may store Variant objects)
    full_df["variant_id"] = full_df["variant_id"].astype(str)

    # Select differential scorers for the summary:
    # - CenterMaskScorer: keep DIFF_LOG2_SUM, exclude ACTIVE_SUM
    # - GeneMaskLFCScorer: differential by design (log fold change)
    # - GeneMaskSplicingScorer: differential by design (delta PSI)
    # - ContactMapScorer: keep as-is (only one scorer type)
    # Exclude: GeneMaskActiveScorer and CenterMask ACTIVE_SUM
    diff_df = full_df[
        ~full_df["variant_scorer"].str.contains("ACTIVE_SUM|GeneMaskActiveScorer", na=False)
    ]

    id_cols = ["variant_id"]
    extra_id_cols = [c for c in variants_df.columns
                     if c not in ("chrom", "pos", "ref", "alt", "variant_id")]
    id_cols += [c for c in extra_id_cols if c in full_df.columns]

    summary = (
        diff_df.groupby(id_cols + ["output_type"])["abs_raw_score"]
        .max()
        .unstack("output_type")
        .reset_index()
    )
    summary.columns.name = None
    score_cols = [c for c in summary.columns if c not in id_cols]
    summary["max_abs_score"] = summary[score_cols].max(axis=1)
    summary = summary.sort_values("max_abs_score", ascending=False)

    summary_path = args.output.with_name(args.output.stem + "_summary.tsv")
    summary.to_csv(summary_path, sep="\t", index=False)
    print(f"[OK] Summary table: {summary_path}")

    print(f"\n── Top variants by max |score| ──────────────────────────")
    print(summary.head(10).to_string(index=False))

    # ── Splicing summary ──────────────────────────────────────────────────────
    # GeneMaskSplicingScorer doesn't contain "DIFF" — use full_df not diff_df
    splice_types = ["SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS"]
    splice_df = full_df[full_df["output_type"].isin(splice_types)]
    if not splice_df.empty:
        # Per-gene splice summary: max absolute score per gene per output type
        splice_summary = (
            splice_df.groupby(["variant_id", "output_type", "gene_name"])["raw_score"]
            .agg(max_score="max", min_score="min", mean_score="mean", n_tracks="count")
            .reset_index()
        )
        splice_summary["max_abs_score"] = (
            splice_summary[["max_score", "min_score"]].abs().max(axis=1)
        )
        splice_summary = splice_summary.sort_values("max_abs_score", ascending=False)

        splice_path = args.output.with_name(args.output.stem + "_splicing.tsv")
        splice_summary.to_csv(splice_path, sep="\t", index=False)
        print(f"\n[OK] Splicing summary ({len(splice_summary)} gene rows): {splice_path}")
        print("\nTop splicing effects by gene:")
        print(splice_summary.head(15).to_string(index=False))
    else:
        print("\n[INFO] No splicing scores returned.")

    # ── Per-variant score bar plots ───────────────────────────────────────────
    plot_dir = args.output.parent / "score_plots"
    plot_dir.mkdir(exist_ok=True)
    for vid in full_df["variant_id"].unique():
        vdf = full_df[full_df["variant_id"] == vid]
        slug = str(vid).replace(":", "_").replace(">", "_")[:80]
        try:
            plot_score_summary(vdf, vid, plot_dir / f"{slug}_scores.png",
                               n=args.top_n_plot)
        except Exception as e:
            print(f"[WARN] Could not plot {vid}: {e}")

    # ── Auto-visualize top N hits ─────────────────────────────────────────────
    if args.plot_top > 0:
        print(f"\n── Auto-visualizing top {args.plot_top} hit(s) ──────────────")
        script = Path(__file__).parent / "variant_effect.py"
        for _, vrow in summary.head(args.plot_top).iterrows():
            # Look up original variant coords
            orig = variants_df[variants_df["variant_id"] == vrow["variant_id"]]
            if orig.empty:
                continue
            r = orig.iloc[0]
            out_name = (f"results/{r.chrom}_{r.pos}_{r.ref}_"
                        f"{str(r.alt)[:10]}_top_hit.png")
            cmd = (
                f"python {script} "
                f"--chrom {r.chrom} --pos {r.pos} "
                f"--ref {r['ref']} --alt {r['alt']} "
                f"--output-types RNA_SEQ,DNASE,CHIP_TF,CHIP_HISTONE "
                f"--interval-size {args.plot_interval_size} "
                f"--output {out_name}"
            )
            print(f"  {cmd}")
            os.system(cmd)

    print("\n" + "=" * 60)
    print("  Scoring complete ✓")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()