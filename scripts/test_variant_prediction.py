"""
test_variant_prediction.py
──────────────────────────
Smoke-test for AlphaGenome variant-effect prediction on a known chr22 locus.

Usage
-----
# Basic (saves plot to current directory):
    python test_variant_prediction.py

# Specify an output path:
    python test_variant_prediction.py --output /path/to/my_plot.png

# Use a specific model fold (default: all_folds):
    python test_variant_prediction.py --folds fold1

# Override the default HuggingFace cache dir:
    python test_variant_prediction.py --cache-dir /scratch/$USER/hf_cache

Inside Singularity on the HPC:
    singularity exec --nv alphagenome.sif \
        python test_variant_prediction.py --output results/test_plot.png
"""

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — safe on HPC/headless nodes
import matplotlib.pyplot as plt


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="AlphaGenome variant prediction smoke test"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("alphagenome_test_output.png"),
        help="Where to save the output plot (default: ./alphagenome_test_output.png)",
    )
    parser.add_argument(
        "--folds",
        default="all_folds",
        choices=["all_folds", "fold1", "fold2", "fold3", "fold4", "fold5"],
        help="Which model fold(s) to load from HuggingFace (default: all_folds)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="HuggingFace model cache directory (default: ~/.cache/huggingface)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="DPI for saved figure (default: 150)",
    )
    return parser.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def check_imports():
    """Verify all required packages are importable before doing heavy work."""
    required = {
        "alphagenome.data.genome": "alphagenome",
        "alphagenome.visualization.plot_components": "alphagenome",
        "alphagenome_research.model.dna_model": "alphagenome_research",
        "matplotlib": "matplotlib",
    }
    missing = []
    for module, package in required.items():
        try:
            __import__(module)
        except ImportError:
            missing.append((module, package))

    if missing:
        print("\n[ERROR] The following imports failed:")
        for mod, pkg in missing:
            print(f"  • {mod}  (install: pip install -e ./{pkg})")
        sys.exit(1)
    print("[OK] All imports successful.")


def check_gpu():
    """Print JAX device info — confirms GPU visibility."""
    try:
        import jax
        devices = jax.devices()
        gpu_devices = [d for d in devices if d.platform == "gpu"]
        if gpu_devices:
            print(f"[OK] JAX sees {len(gpu_devices)} GPU(s):")
            for d in gpu_devices:
                print(f"     {d}")
        else:
            print("[WARN] No GPUs found by JAX — running on CPU (will be slow).")
        return devices
    except Exception as e:
        print(f"[WARN] Could not query JAX devices: {e}")
        return []


# ── Main test ─────────────────────────────────────────────────────────────────

def run_test(args):
    # ── 1. Imports (deferred so check_imports() error messages are clean) ────
    from alphagenome.data import genome
    from alphagenome.visualization import plot_components
    from alphagenome_research.model import dna_model

    # ── 2. Configure HuggingFace cache if requested ───────────────────────────
    if args.cache_dir is not None:
        os.environ["HF_HOME"] = str(args.cache_dir)
        print(f"[INFO] HuggingFace cache dir set to: {args.cache_dir}")

    # ── 3. Load model ─────────────────────────────────────────────────────────
    print(f"\n[INFO] Loading model (folds={args.folds}) from HuggingFace …")
    print("       (This will download weights on first run — may take a while)\n")
    t0 = time.time()
    model = dna_model.create_from_huggingface(args.folds)
    print(f"[OK] Model loaded in {time.time() - t0:.1f}s")

    # ── 4. Define locus & variant ─────────────────────────────────────────────
    # chr22 locus spanning the COMT gene region — good canonical test case.
    interval = genome.Interval(
        chromosome='chr22',
        start=35_677_410,
        end=36_725_986,
    )
    variant = genome.Variant(
        chromosome='chr22',
        position=36_201_698,
        reference_bases='A',
        alternate_bases='C',
    )
    print(f"\n[INFO] Locus  : {interval.chromosome}:{interval.start:,}-{interval.end:,}")
    print(f"[INFO] Variant: {variant.chromosome}:{variant.position:,} "
          f"{variant.reference_bases}>{variant.alternate_bases}")

    # ── 5. Run prediction ─────────────────────────────────────────────────────
    print("\n[INFO] Running variant prediction (RNA-seq, colon smooth muscle) …")
    t0 = time.time()
    outputs = model.predict_variant(
        interval=interval,
        variant=variant,
        ontology_terms=['UBERON:0001157'],          # colon smooth muscle
        requested_outputs=[dna_model.OutputType.RNA_SEQ],
    )
    elapsed = time.time() - t0
    print(f"[OK] Prediction completed in {elapsed:.1f}s")

    # Basic sanity checks
    assert outputs.reference is not None, "Reference output is None"
    assert outputs.alternate is not None, "Alternate output is None"
    assert outputs.reference.rna_seq is not None, "RNA-seq track is None"
    print("[OK] Output sanity checks passed.")

    # ── 6. Plot ───────────────────────────────────────────────────────────────
    print("\n[INFO] Generating plot …")
    fig, ax = plt.subplots(figsize=(14, 4))

    plot_components.plot(
        [
            plot_components.OverlaidTracks(
                tdata={
                    'REF': outputs.reference.rna_seq,
                    'ALT': outputs.alternate.rna_seq,
                },
                colors={'REF': 'dimgrey', 'ALT': 'red'},
            ),
        ],
        interval=outputs.reference.rna_seq.interval.resize(2**15),
        annotations=[
            plot_components.VariantAnnotation([variant], alpha=0.8)
        ],
    )

    # Annotate the figure with test metadata
    plt.suptitle(
        f"AlphaGenome RNA-seq variant effect  |  "
        f"{variant.chromosome}:{variant.position:,} "
        f"{variant.reference_bases}>{variant.alternate_bases}  |  "
        f"UBERON:0001157 (colon smooth muscle)",
        fontsize=9,
        y=1.02,
    )

    # ── 7. Save ───────────────────────────────────────────────────────────────
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close()
    print(f"[OK] Plot saved to: {args.output.resolve()}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  AlphaGenome — Variant Prediction Smoke Test")
    print("=" * 60)

    args = parse_args()

    print("\n── Import check ─────────────────────────────────────────────")
    check_imports()

    print("\n── GPU check ────────────────────────────────────────────────")
    check_gpu()

    print("\n── Running prediction ───────────────────────────────────────")
    try:
        run_test(args)
    except Exception:
        print("\n[FAIL] Test raised an exception:")
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  All checks passed ✓")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()