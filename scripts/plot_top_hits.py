"""
plot_top_hits.py
────────────────
Read the scores TSV output from score_variants.py and generate
variant_effect.py visualizations for the top scoring tracks.

Designed to be run after score_variants.py without re-running the model.

Usage
-----
# Plot top 5 variants by max score (all output types):
    python scripts/plot_top_hits.py \\
        --scores results/scores.tsv \\
        --top 5

# Plot top hits filtered to specific output types:
    python scripts/plot_top_hits.py \\
        --scores results/scores.tsv \\
        --output-types CHIP_TF,DNASE \\
        --top 5

# Plot top hits filtered to specific tissues:
    python scripts/plot_top_hits.py \\
        --scores results/scores.tsv \\
        --tissue EFO:0001187 \\
        --top 5

# Plot top hits for a specific TF:
    python scripts/plot_top_hits.py \\
        --scores results/scores.tsv \\
        --tf-filter HNF4A,HNF4G \\
        --top 5

# Combine filters and customize visualization:
    python scripts/plot_top_hits.py \\
        --scores results/scores.tsv \\
        --output-types CHIP_TF,DNASE,ATAC \\
        --tissue EFO:0001187 \\
        --tf-filter HNF4A,HNF4G \\
        --interval-size 32768 \\
        --top 10 \\
        --outdir results/top_hit_plots

On HPC via Singularity:
    singularity exec --nv \\
        --env HF_HOME=/zata/zippy/andrewsg/hf_cache \\
        -B /data/:/data/ -B /zata/:/zata/ \\
        /zata/zippy/andrewsg/bin/alphagenome.sif \\
        python scripts/plot_top_hits.py \\
            --scores results/scores.tsv \\
            --tissue EFO:0001187 \\
            --top 5
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path

import pandas as pd


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot top scoring variants from score_variants.py output",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--scores", "-s", required=True, type=Path,
        help="scores.tsv from score_variants.py",
    )
    parser.add_argument(
        "--top", "-n", type=int, default=5,
        help="Number of top variants to plot per output type group (default: 5)",
    )
    parser.add_argument(
        "--output-types", default=None,
        help=(
            "Comma-separated output types to filter scores before ranking. "
            "Example: CHIP_TF,DNASE,ATAC. Default: use all output types."
        ),
    )
    parser.add_argument(
        "--tissue", default=None,
        help=(
            "Filter scores to a specific tissue/ontology term before ranking. "
            "Example: EFO:0001187. Default: use all tissues."
        ),
    )
    parser.add_argument(
        "--tf-filter", default=None,
        help=(
            "Comma-separated TF names to filter CHIP_TF scores. "
            "Example: HNF4A,HNF4G"
        ),
    )
    parser.add_argument(
        "--scorer-filter", default="DIFF",
        help=(
            "String to match in variant_scorer column for ranking. "
            "Default: 'DIFF' (selects differential scorers only). "
            "Use '' to include all scorers."
        ),
    )
    parser.add_argument(
        "--interval-size", type=int, default=32768,
        help="Display window size for plots in bp (default: 32768)",
    )
    parser.add_argument(
        "--plot-output-types", default="RNA_SEQ,DNASE,ATAC,CHIP_TF,CHIP_HISTONE",
        help=(
            "Output types to show in the visualization plots. "
            "Default: RNA_SEQ,DNASE,ATAC,CHIP_TF,CHIP_HISTONE"
        ),
    )
    parser.add_argument(
        "--outdir", type=Path, default=None,
        help="Output directory for plots (default: same dir as --scores)",
    )
    parser.add_argument(
        "--variants-tsv", type=Path, default=None,
        help=(
            "Optional: original variants TSV used for scoring. "
            "Used to look up chrom/pos/ref/alt if not in scores.tsv."
        ),
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without running them",
    )
    return parser.parse_args()


# ── Score filtering & ranking ─────────────────────────────────────────────────

def filter_and_rank(df: pd.DataFrame, args) -> pd.DataFrame:
    """
    Apply filters and return top N variants ranked by max |raw_score|.
    """
    filtered = df.copy()

    # Differential scorer filter
    if args.scorer_filter:
        filtered = filtered[
            filtered["variant_scorer"].str.contains(args.scorer_filter, na=False)
            | filtered["variant_scorer"].str.contains("GeneMaskLFC|GeneMaskSplicing", na=False)
        ]

    # Output type filter
    if args.output_types:
        types = {t.strip().upper() for t in args.output_types.split(",")}
        filtered = filtered[filtered["output_type"].isin(types)]

    # Tissue filter
    if args.tissue:
        tissue_terms = {t.strip() for t in args.tissue.split(",")}
        filtered = filtered[filtered["ontology_curie"].isin(tissue_terms)]

    # TF filter
    if args.tf_filter:
        tfs = [t.strip().lower() for t in args.tf_filter.split(",")]
        tf_mask = filtered["transcription_factor"].str.lower().apply(
            lambda x: any(tf in str(x) for tf in tfs) if pd.notna(x) else False
        )
        filtered = filtered[tf_mask]

    if filtered.empty:
        print("[WARN] No scores remain after filtering. Check your filter options.")
        print(f"  Available output_types: {sorted(df['output_type'].unique())}")
        if 'ontology_curie' in df.columns:
            print(f"  Sample ontology_curies: {list(df['ontology_curie'].dropna().unique()[:10])}")
        return pd.DataFrame()

    # Rank by max |raw_score| per variant
    filtered["abs_score"] = filtered["raw_score"].abs()
    ranking = (
        filtered.groupby("variant_id")["abs_score"]
        .max()
        .reset_index()
        .sort_values("abs_score", ascending=False)
        .head(args.top)
    )

    print(f"\n── Top {len(ranking)} variant(s) by |score| after filtering ─────────────")
    print(ranking.to_string(index=False))

    # Show top tracks per variant
    for _, row in ranking.iterrows():
        vid = row["variant_id"]
        top_tracks = (
            filtered[filtered["variant_id"] == vid]
            .nlargest(5, "abs_score")
            [["output_type", "biosample_name", "transcription_factor",
              "histone_mark", "gene_name", "raw_score"]]
        )
        print(f"\n  {vid} — top 5 tracks:")
        print(top_tracks.to_string(index=False))

    return ranking


# ── Extract variant coordinates ───────────────────────────────────────────────

def extract_coords(variant_id: str, df: pd.DataFrame) -> dict | None:
    """
    Parse chrom/pos/ref/alt from variant_id string or from the scores DataFrame.
    Expected format: chr16:86072089:C>CTGT... or chr16:86072089:C:CTGT...
    """
    # Try to get from DataFrame columns first
    row = df[df["variant_id"] == variant_id]
    if not row.empty and all(c in row.columns for c in ["chrom", "pos", "ref", "alt"]):
        r = row.iloc[0]
        return {"chrom": r.chrom, "pos": int(r.pos), "ref": r.ref, "alt": r.alt}

    # Parse from variant_id string
    # Handles: chr16:86072089:C>CTGT or chr16:86072089:C:CTGT
    try:
        vid = str(variant_id)
        # Try colon-separated format: chr:pos:ref:alt
        parts = vid.split(":")
        if len(parts) >= 4:
            return {
                "chrom": parts[0],
                "pos": int(parts[1]),
                "ref": parts[2],
                "alt": parts[3],
            }
        # Try chr:pos:ref>alt format
        if len(parts) == 3 and ">" in parts[2]:
            ref, alt = parts[2].split(">", 1)
            return {
                "chrom": parts[0],
                "pos": int(parts[1]),
                "ref": ref,
                "alt": alt,
            }
    except Exception as e:
        print(f"[WARN] Could not parse coords from variant_id '{variant_id}': {e}")

    return None


# ── Build and run plot command ─────────────────────────────────────────────────

def extract_top_tracks(scores_df: pd.DataFrame, variant_id: str,
                       output_types: list, n_tissues: int = 3,
                       n_tfs: int = 5) -> tuple[str, str | None]:
    """
    From the scores for a given variant, extract:
    - The top N unique ontology terms (tissues) by max |score|
    - The top N unique TF names from CHIP_TF rows (if any)

    Returns (tissue_str, tf_filter_str) ready to pass to variant_effect.py.
    """
    vdf = scores_df[
        (scores_df["variant_id"] == variant_id) &
        scores_df["variant_scorer"].str.contains("DIFF|GeneMaskLFC|GeneMaskSplicing", na=False)
    ].copy()

    if output_types:
        vdf = vdf[vdf["output_type"].isin(output_types)]

    vdf["abs_score"] = vdf["raw_score"].abs()

    # Top tissues by max abs score
    tissue_ranking = (
        vdf.groupby("ontology_curie")["abs_score"]
        .max()
        .sort_values(ascending=False)
        .dropna()
        .head(n_tissues)
    )
    tissue_str = ",".join(tissue_ranking.index.tolist()) if len(tissue_ranking) else "EFO:0001187"

    # Top TFs from CHIP_TF rows
    chip_tf = vdf[vdf["output_type"] == "CHIP_TF"].dropna(subset=["transcription_factor"])
    tf_ranking = (
        chip_tf.groupby("transcription_factor")["abs_score"]
        .max()
        .sort_values(ascending=False)
        .head(n_tfs)
    )
    tf_str = ",".join(tf_ranking.index.tolist()) if len(tf_ranking) else None

    return tissue_str, tf_str


def build_plot_command(coords: dict, args, outdir: Path, label: str,
                       scores_df: pd.DataFrame) -> str:
    script = Path(__file__).parent / "variant_effect.py"
    slug = label.replace(":", "_").replace(">", "_")[:60]
    outfile = outdir / f"{slug}.png"

    # Auto-extract top tissues and TFs from the scores
    # unless the user explicitly overrode them
    output_type_filter = (
        [t.strip().upper() for t in args.output_types.split(",")]
        if args.output_types else None
    )
    auto_tissue, auto_tf = extract_top_tracks(
        scores_df, label,
        output_types=output_type_filter,
    )

    tissue = args.tissue if args.tissue else auto_tissue
    tf_filter = args.tf_filter if args.tf_filter else auto_tf

    print(f"  Tissues : {tissue}")
    if tf_filter:
        print(f"  TF filter: {tf_filter}")

    cmd_parts = [
        f"python {script}",
        f"--chrom {coords['chrom']}",
        f"--pos {coords['pos']}",
        f"--ref {coords['ref']}",
        f"--alt {coords['alt']}",
        f"--tissue {tissue}",
        f"--output-types {args.plot_output_types}",
        f"--interval-size {args.interval_size}",
        f"--output {outfile}",
    ]
    if tf_filter:
        cmd_parts.append(f"--tf-filter {tf_filter}")

    return " ".join(cmd_parts)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("=" * 60)
    print("  AlphaGenome — Plot Top Scoring Variants")
    print("=" * 60)

    # Load scores
    df = pd.read_csv(args.scores, sep="\t", dtype={"variant_id": str})
    print(f"\n[INFO] Loaded {len(df):,} rows from {args.scores}")
    print(f"[INFO] Variants: {df['variant_id'].nunique()}")
    print(f"[INFO] Output types: {sorted(df['output_type'].unique())}")

    # Filter and rank
    ranking = filter_and_rank(df, args)
    if ranking.empty:
        sys.exit(1)

    # Set output directory
    outdir = args.outdir or args.scores.parent / "top_hit_plots"
    outdir.mkdir(parents=True, exist_ok=True)

    # Generate plots
    print(f"\n── Generating {len(ranking)} plot(s) ────────────────────────────")
    print(f"   Output directory: {outdir}")

    for _, row in ranking.iterrows():
        vid = str(row["variant_id"])
        coords = extract_coords(vid, df)
        if coords is None:
            print(f"[SKIP] Could not extract coordinates for {vid}")
            continue

        cmd = build_plot_command(coords, args, outdir, vid, scores_df=df)
        print(f"\n[RUN] {vid}")
        print(f"  {cmd}")

        if not args.dry_run:
            ret = os.system(cmd)
            if ret != 0:
                print(f"  [WARN] Plot command exited with code {ret}")
            else:
                slug = vid.replace(":", "_").replace(">", "_")[:60]
                print(f"  [OK] Saved: {outdir}/{slug}.png")

    if args.dry_run:
        print("\n[INFO] Dry run — no plots generated. Remove --dry-run to execute.")

    print("\n" + "=" * 60)
    print("  Done ✓")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()