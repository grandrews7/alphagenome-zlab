"""
variant_effect.py
─────────────────
Given a variant and a tissue/cell type of interest, predict and visualize
the multi-modal effect across all relevant AlphaGenome output types.

Usage
-----
# Liver variant (UBERON term or friendly name):
    python scripts/variant_effect.py \\
        --chrom chr1 --pos 1234567 --ref A --alt T \\
        --tissue liver \\
        --output results/chr1_1234567_liver.png

# With an explicit UBERON/CL ontology term:
    python scripts/variant_effect.py \\
        --chrom chr1 --pos 1234567 --ref A --alt T \\
        --tissue UBERON:0002107 \\
        --output results/chr1_1234567_liver.png

# Multiple tissues comma-separated:
    python scripts/variant_effect.py \\
        --chrom chr1 --pos 1234567 --ref A --alt T \\
        --tissue liver,hepatocyte \\
        --output results/chr1_1234567.png

# On HPC via Singularity:
    singularity exec --nv \\
        --env HUGGING_FACE_HUB_TOKEN=hf_... \\
        --env HF_HOME=/zata/zippy/shared/hf_cache \\
        -B /data/:/data/ -B /zata/:/zata/ \\
        /zata/zippy/andrewsg/bin/alphagenome.sif \\
        python scripts/variant_effect.py \\
            --chrom chr1 --pos 1234567 --ref A --alt T \\
            --tissue liver --output results/out.png

Available built-in tissue names (--tissue):
    Run with --list-tissues to print the full table.
"""

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Built-in tissue → ontology term lookup ────────────────────────────────────
# Common tissues relevant to regulatory genomics research.
# Users can always pass a raw UBERON/CL term directly instead.
TISSUE_ONTOLOGY = {
    # Liver
    "liver":           "UBERON:0002107",
    "hepatocyte":      "CL:0000182",
    "right_liver":     "UBERON:0001114",
    "left_liver":      "UBERON:0001115",
    # Colon / GI
    "colon":           "UBERON:0001155",
    "colon_smooth_muscle": "UBERON:0001157",
    "small_intestine": "UBERON:0002108",
    # Heart
    "heart":           "UBERON:0000948",
    "cardiomyocyte":   "CL:0000746",
    "left_ventricle":  "UBERON:0002084",
    # Lung
    "lung":            "UBERON:0002048",
    "pneumocyte":      "CL:0000151",
    # Brain
    "brain":           "UBERON:0000955",
    "neuron":          "CL:0000540",
    "astrocyte":       "CL:0000127",
    "microglia":       "CL:0000129",
    # Blood / immune
    "blood":           "UBERON:0000178",
    "t_cell":          "CL:0000084",
    "b_cell":          "CL:0000236",
    "nk_cell":         "CL:0000623",
    "monocyte":        "CL:0000576",
    "macrophage":      "CL:0000235",
    "dendritic_cell":  "CL:0000451",
    "cd4_t_cell":      "CL:0000624",
    "cd8_t_cell":      "CL:0000625",
    "gm12878":         "CL:0000236",  # B-lymphocyte cell line
    # Stem cells
    "hesc":            "CL:0002322",
    "ipsc":            "CL:0002632",
    # Kidney
    "kidney":          "UBERON:0002113",
    # Skin
    "skin":            "UBERON:0002097",
    "fibroblast":      "CL:0000057",
    "keratinocyte":    "CL:0000312",
    # Pancreas
    "pancreas":        "UBERON:0001264",
    "beta_cell":       "CL:0000169",
    # Breast
    "breast":          "UBERON:0000310",
    # Prostate
    "prostate":        "UBERON:0002367",
    # Muscle
    "skeletal_muscle": "UBERON:0001134",
    "smooth_muscle":   "UBERON:0001135",
    # Adipose
    "adipose":         "UBERON:0001013",
    "adipocyte":       "CL:0000136",
    # Testis / ovary
    "testis":          "UBERON:0000473",
    "ovary":           "UBERON:0000992",
    # Thyroid
    "thyroid":         "UBERON:0002046",
    # Adrenal
    "adrenal":         "UBERON:0002369",
    # Common cancer cell lines
    "k562":            "CL:0000564",   # erythroleukemia
    "hepg2":           "CL:0000182",   # hepatocyte-derived
    "hela":            "CL:0002399",
    "mcf7":            "CL:0000000",
    "a549":            "CL:0000000",
}

# Output types to run — ordered for visual presentation top-to-bottom
OUTPUT_TYPES_DEFAULT = [
    "RNA_SEQ",
    "ATAC",
    "DNASE",
    "CAGE",
    "CHIP_HISTONE",
]

OUTPUT_LABELS = {
    "RNA_SEQ":      "RNA-seq\n(expression)",
    "ATAC":         "ATAC-seq\n(accessibility)",
    "DNASE":        "DNase-seq\n(accessibility)",
    "CAGE":         "CAGE\n(transcription initiation)",
    "CHIP_HISTONE": "ChIP-seq\n(histone marks)",
    "CHIP_TF":      "ChIP-seq\n(TF binding)",
    "SPLICE_SITES": "Splice sites",
}


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="AlphaGenome multi-modal variant effect prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--chrom",  required=True, help="Chromosome (e.g. chr1)")
    parser.add_argument("--pos",    required=True, type=int, help="Variant position (1-based)")
    parser.add_argument("--ref",    required=True, help="Reference allele (e.g. A)")
    parser.add_argument("--alt",    required=True, help="Alternate allele (e.g. T)")

    parser.add_argument(
        "--tissue", required=False, default="liver",
        help=(
            "Tissue/cell type name (e.g. 'liver', 'hepatocyte') or raw ontology term "
            "(e.g. 'UBERON:0002107'). Comma-separate for multiple. "
            "Run --list-tissues to see all built-in names. (default: liver)"
        ),
    )
    parser.add_argument(
        "--output", "-o", type=Path,
        default=None,
        help="Output PNG path. Default: <chrom>_<pos>_<tissue>_variant_effect.png",
    )
    parser.add_argument(
        "--interval-size", type=int, default=2**15,  # 32kb
        help="Genomic window (bp) to display in the plot (default: 32768)",
    )
    parser.add_argument(
        "--output-types", default=",".join(OUTPUT_TYPES_DEFAULT),
        help=(
            f"Comma-separated output types to predict. "
            f"Options: RNA_SEQ,ATAC,DNASE,CAGE,CHIP_HISTONE,CHIP_TF,SPLICE_SITES. "
            f"Default: {','.join(OUTPUT_TYPES_DEFAULT)}"
        ),
    )
    parser.add_argument(
        "--folds", default="all_folds",
        choices=["all_folds", "fold1", "fold2", "fold3", "fold4", "fold5"],
        help="Model fold to load (default: all_folds)",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=None,
        help="HuggingFace cache directory (default: $HF_HOME or ~/.cache/huggingface)",
    )
    parser.add_argument(
        "--dpi", type=int, default=150,
        help="DPI for saved figure (default: 150)",
    )
    parser.add_argument(
        "--tf-filter",
        default=None,
        help=(
            "Comma-separated TF names to filter CHIP_TF tracks by "
            "(case-insensitive substring match on track name). "
            "E.g. --tf-filter HNF4A,HNF4G shows only those TFs. "
            "Without this flag all available CHIP_TF tracks are shown."
        ),
    )
    parser.add_argument(
        "--list-tracks", action="store_true",
        help="Print all available CHIP_TF track names for the given tissue and exit.",
    )
    parser.add_argument(
        "--list-tissues", action="store_true",
        help="Print built-in tissue name -> ontology term table and exit",
    )
    return parser.parse_args()


def list_tissues():
    print(f"\n{'Tissue name':<25}  {'Ontology term'}")
    print("-" * 45)
    for name, term in sorted(TISSUE_ONTOLOGY.items()):
        print(f"{name:<25}  {term}")
    print()


def resolve_ontology_terms(tissue_str: str) -> list[str]:
    """Convert comma-separated tissue names/ontology terms to a list of UBERON/CL terms."""
    terms = []
    for t in tissue_str.split(","):
        t_original = t.strip()
        t = t_original.lower().replace(" ", "_")
        # Preserve original casing for ontology terms (EFO, UBERON, CL, NTR, etc.)
        # AlphaGenome's parser requires uppercase prefixes e.g. EFO:, UBERON:, CL:
        if ":" in t_original and t_original.split(":")[0].isalpha():
            terms.append(t_original.upper().replace(" ", "_"))
            continue
        if t in TISSUE_ONTOLOGY:
            terms.append(TISSUE_ONTOLOGY[t])
        else:
            # Try case-insensitive match
            matches = [v for k, v in TISSUE_ONTOLOGY.items() if k.lower() == t]
            if matches:
                terms.append(matches[0])
            else:
                print(f"[WARN] Unknown tissue '{t}' — passing as-is. "
                      f"Run --list-tissues to see valid names.")
                terms.append(t)
    return terms


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_contact_maps(outputs, variant, interval_size):
    """
    Plot contact maps as a three-panel figure: REF, ALT, and ALT-REF difference.
    Contact maps are 2D matrices and cannot be handled by OverlaidTracks.
    Returns a numpy image array, or None if no contact map data is available.
    """
    import io

    ref_maps = getattr(outputs.reference, "contact_maps", None)
    alt_maps = getattr(outputs.alternate, "contact_maps", None)

    if ref_maps is None or alt_maps is None:
        print("[WARN] No contact map data returned for this tissue.")
        return None

    try:
        # contact_maps.values shape: (n_bins, n_bins, n_tracks)
        # Average across tracks to produce a single matrix per allele
        ref_mat = ref_maps.values.mean(axis=-1)
        alt_mat = alt_maps.values.mean(axis=-1)
        diff_mat = alt_mat - ref_mat

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        vmax = max(ref_mat.max(), alt_mat.max())
        axes[0].imshow(ref_mat, cmap="RdYlBu_r", vmin=0, vmax=vmax, origin="upper",
                       aspect="auto")
        axes[0].set_title("REF", fontsize=10)

        axes[1].imshow(alt_mat, cmap="RdYlBu_r", vmin=0, vmax=vmax, origin="upper",
                       aspect="auto")
        axes[1].set_title("ALT", fontsize=10)

        # Difference map: blue = loss of contact, red = gain
        vlim = max(abs(diff_mat.min()), abs(diff_mat.max()))
        im = axes[2].imshow(diff_mat, cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                            origin="upper", aspect="auto")
        axes[2].set_title("ALT - REF (difference)", fontsize=10)
        plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

        # Mark the variant position on each panel
        n_bins = ref_mat.shape[0]
        interval = ref_maps.interval.resize(interval_size)
        bin_size = interval_size / n_bins
        var_bin = int((variant.position - interval.start) / bin_size)
        if 0 <= var_bin < n_bins:
            for ax in axes:
                ax.axvline(var_bin, color="gold", linewidth=1.5, alpha=0.8)
                ax.axhline(var_bin, color="gold", linewidth=1.5, alpha=0.8)

        for ax in axes:
            ax.set_xlabel("Genomic bin")
            ax.set_ylabel("Genomic bin")

        plt.suptitle(
            f"Contact maps  |  {variant.chromosome}:{variant.position:,}  |  "
            f"ALT-REF difference shows loop gain (red) / loss (blue)",
            fontsize=9, y=1.01,
        )
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return plt.imread(buf)

    except Exception as e:
        plt.close("all")
        print(f"[WARN] Could not plot contact_maps: {e}")
        return None


def plot_output_type(outputs, output_attr, variant, interval_size, label,
                     tf_filter=None):
    """
    Run plot_components.plot() for a single output type and return the
    resulting figure as a numpy RGBA image array.
    Returns None if the output type was empty or errored.

    tf_filter: optional list of TF name substrings (case-insensitive) to
               filter CHIP_TF tracks. Only tracks whose name contains at
               least one of the substrings are shown.
    """
    from alphagenome.visualization import plot_components
    import io

    ref_track = getattr(outputs.reference, output_attr, None)
    alt_track = getattr(outputs.alternate, output_attr, None)

    if ref_track is None or alt_track is None:
        return None

    # Apply TF name filter for CHIP_TF panels
    if tf_filter and output_attr == "chip_tf":
        filters_lower = [f.lower() for f in tf_filter]
        def _matches(name):
            n = str(name).lower()
            return any(f in n for f in filters_lower)
        try:
            keep = [i for i, name in enumerate(ref_track.names) if _matches(name)]
            if not keep:
                print(f"[WARN] --tf-filter matched no CHIP_TF tracks. "
                      f"Run --list-tracks to see available track names.")
                return None
            ref_track = ref_track.select_tracks_by_index(keep)
            alt_track = alt_track.select_tracks_by_index(keep)
            print(f"[INFO] CHIP_TF filter kept {len(keep)} track(s): "
                  f"{[ref_track.names[i] for i in range(len(keep))][:5]}")
        except Exception as e:
            print(f"[WARN] TF filter failed ({e}), showing all CHIP_TF tracks.")

    try:
        # plot_components.plot() creates and returns its own figure —
        # do not pass ax= as it is not a supported argument.
        plot_components.plot(
            [
                plot_components.OverlaidTracks(
                    tdata={"REF": ref_track, "ALT": alt_track},
                    colors={"REF": "dimgrey", "ALT": "crimson"},
                ),
            ],
            interval=ref_track.interval.resize(interval_size),
            annotations=[plot_components.VariantAnnotation([variant], alpha=0.7)],
        )
        fig = plt.gcf()

        # Render to an in-memory buffer and read back as a numpy array
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        img = plt.imread(buf)
        return img

    except Exception as e:
        plt.close("all")
        print(f"[WARN] Could not plot {output_attr}: {e}")
        return None


# ── Main workflow ─────────────────────────────────────────────────────────────

def run(args):
    from alphagenome.data import genome
    from alphagenome_research.model import dna_model

    if args.cache_dir is not None:
        os.environ["HF_HOME"] = str(args.cache_dir)

    # ── Resolve ontology terms ────────────────────────────────────────────────
    ontology_terms = resolve_ontology_terms(args.tissue)
    print(f"[INFO] Tissue query : {args.tissue}")
    print(f"[INFO] Ontology terms: {ontology_terms}")

    # ── Resolve output types ──────────────────────────────────────────────────
    requested_output_names = [o.strip() for o in args.output_types.split(",")]
    requested_outputs = []
    for name in requested_output_names:
        try:
            requested_outputs.append(dna_model.OutputType[name])
        except KeyError:
            print(f"[WARN] Unknown output type '{name}' — skipping.")
    if not requested_outputs:
        print("[ERROR] No valid output types specified.")
        sys.exit(1)
    print(f"[INFO] Output types : {[o.name for o in requested_outputs]}")

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"\n[INFO] Loading model (folds={args.folds}) …")
    t0 = time.time()
    model = dna_model.create_from_huggingface(args.folds)
    print(f"[OK] Model loaded in {time.time() - t0:.1f}s")

    # ── --list-tracks: print available CHIP_TF tracks for this tissue and exit ─
    if args.list_tracks:
        print(f"\n[INFO] Fetching CHIP_TF track metadata for {ontology_terms} …")
        meta = model.output_metadata()
        chip_tf_meta = meta.chip_tf
        mask = chip_tf_meta["ontology_curie"].isin(ontology_terms)
        filtered = chip_tf_meta[mask] if mask.any() else chip_tf_meta
        tfs = sorted(filtered["name"].unique())
        print(f"\nAvailable CHIP_TF tracks ({len(tfs)}) for tissue '{args.tissue}':")
        for t in tfs:
            print(f"  {t}")
        sys.exit(0)

    # ── Define variant & interval ─────────────────────────────────────────────
    # Centre a 1 Mb window on the variant position for prediction,
    # then zoom to interval_size for display.
    variant = genome.Variant(
        chromosome=args.chrom,
        position=args.pos,
        reference_bases=args.ref.upper(),
        alternate_bases=args.alt.upper(),
    )
    # AlphaGenome wants a ~1 Mb interval centred on the variant
    centre = args.pos
    half_mb = 2**19  # 524288 bp
    interval = genome.Interval(
        chromosome=args.chrom,
        start=max(0, centre - half_mb),
        end=centre + half_mb,
    )
    print(f"\n[INFO] Variant  : {args.chrom}:{args.pos} {args.ref}>{args.alt}")
    print(f"[INFO] Interval : {interval.chromosome}:{interval.start:,}-{interval.end:,}")

    # ── Run prediction ────────────────────────────────────────────────────────
    print(f"\n[INFO] Running predict_variant for {len(requested_outputs)} output type(s) …")
    t0 = time.time()
    outputs = model.predict_variant(
        interval=interval,
        variant=variant,
        ontology_terms=ontology_terms,
        requested_outputs=requested_outputs,
    )
    print(f"[OK] Prediction completed in {time.time() - t0:.1f}s")

    # ── Build figure ──────────────────────────────────────────────────────────
    print("\n[INFO] Generating figure …")

    attr_map = {
        "RNA_SEQ":      "rna_seq",
        "ATAC":         "atac",
        "DNASE":        "dnase",
        "CAGE":         "cage",
        "CHIP_HISTONE": "chip_histone",
        "CHIP_TF":      "chip_tf",
        "SPLICE_SITES": "splice_sites",
    }

    # Parse TF filter if provided
    tf_filter = [t.strip() for t in args.tf_filter.split(",")] if args.tf_filter else None
    if tf_filter:
        print(f"[INFO] TF filter     : {tf_filter}")

    # Render each output type to an image array
    panel_images = []
    panel_labels = []
    for out_name in requested_output_names:
        attr = attr_map.get(out_name, out_name.lower())
        label = OUTPUT_LABELS.get(out_name, out_name)

        # Contact maps require special 2D handling
        if out_name == "CONTACT_MAPS":
            img = plot_contact_maps(outputs, variant, args.interval_size)
        else:
            img = plot_output_type(outputs, attr, variant, args.interval_size, label,
                                   tf_filter=tf_filter)
        if img is not None:
            panel_images.append(img)
            panel_labels.append(label)
        else:
            print(f"[WARN] No data or plot error for {out_name} — skipping panel.")

    if not panel_images:
        print("[ERROR] No panels were generated.")
        sys.exit(1)

    # Stitch panels vertically into a single figure
    tissue_label = args.tissue.replace(",", " + ")
    n = len(panel_images)
    fig, axes = plt.subplots(n, 1, figsize=(14, 4.5 * n))
    if n == 1:
        axes = [axes]

    for ax, img, label in zip(axes, panel_images, panel_labels):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(label, fontsize=9, loc="left", pad=4, color="#333333")

    fig.suptitle(
        f"AlphaGenome variant effect  |  "
        f"{args.chrom}:{args.pos:,} {args.ref}>{args.alt}  |  "
        f"Tissue: {tissue_label}",
        fontsize=12, y=1.01, fontweight="bold",
    )
    plt.tight_layout()

    # ── Save ──────────────────────────────────────────────────────────────────
    if args.output is None:
        tissue_slug = args.tissue.replace(",", "_").replace(":", "").replace(" ", "_")
        args.output = Path(f"{args.chrom}_{args.pos}_{args.ref}_{args.alt}_{tissue_slug}_variant_effect.png")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close()
    print(f"[OK] Figure saved to: {args.output.resolve()}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.list_tissues:
        list_tissues()
        sys.exit(0)

    print("=" * 60)
    print("  AlphaGenome — Variant Effect Workflow")
    print("=" * 60)

    try:
        run(args)
    except Exception:
        print("\n[FAIL] Exception during variant effect prediction:")
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  Done ✓")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()