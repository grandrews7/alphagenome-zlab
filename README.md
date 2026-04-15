# alphagenome-zlab

Scripts and notebooks for variant effect prediction using [AlphaGenome](https://github.com/google-deepmind/alphagenome_research) — a unified deep learning model that predicts functional genomic outputs from DNA sequence across chromatin accessibility, TF binding, histone modifications, gene expression, splicing, and 3D chromatin contact maps.

## Setup

All scripts are designed to run inside the lab Singularity container on the HPC cluster:

```bash
singularity exec --nv \
    --env HF_HOME=$HF_HOME \
    -B /data/:/data/ -B /zata/:/zata/ \
    /zata/zippy/andrewsg/bin/alphagenome.sif \
    python scripts/<script>.py [args]
```

Model weights are cached at `/zata/zippy/andrewsg/hf_cache`. Set `HF_HOME` in your environment:

```bash
source ~/.alphagenome_env
```

---

## Scripts

### `scripts/variant_effect.py` — single variant visualization

Generates a multi-panel figure showing predicted genomic tracks (REF vs ALT
overlaid) for a single variant across one or more tissues. Calls
`model.predict_variant()` to return full genome-wide track predictions, then
plots them using AlphaGenome's `plot_components` visualization library.

**Use this when you want to:**
- Understand the mechanism of a specific variant
- Generate publication-quality figures
- Explore what's happening at a locus in a specific tissue
- Visualize contact map changes at TAD boundaries

**Output:** PNG figure with one panel per output type.

```bash
# Basic usage
python scripts/variant_effect.py \
    --chrom chr16 --pos 86072089 \
    --ref C --alt CTGTCGCCACTGCTATGATTAAAGCTGGGGAAGCTGGACTT \
    --tissue EFO:0001187 \
    --output results/chr16_insertion_hepg2.png

# Specify output types and zoom level
python scripts/variant_effect.py \
    --chrom chr16 --pos 86072089 \
    --ref C --alt CTGTCGCCACTGCTATGATTAAAGCTGGGGAAGCTGGACTT \
    --tissue EFO:0001187 \
    --output-types RNA_SEQ,DNASE,CHIP_TF,CHIP_HISTONE,CONTACT_MAPS \
    --interval-size 32768 \
    --tf-filter HNF4A,HNF4G \
    --output results/chr16_insertion_hepg2_zoom.png

# List available tissues and output types
python scripts/variant_effect.py --list-tissues
python scripts/variant_effect.py --list-tracks --tissue EFO:0001187
```

**Key arguments:**

| Argument | Description |
|---|---|
| `--chrom` | Chromosome (e.g. `chr16`) |
| `--pos` | 1-based position |
| `--ref` | Reference allele |
| `--alt` | Alternate allele |
| `--tissue` | Ontology term(s), comma-separated (e.g. `EFO:0001187` for HepG2). Also accepts friendly names like `hepg2`, `liver`, `brain` |
| `--output-types` | Comma-separated output types: `DNASE`, `ATAC`, `CHIP_TF`, `CHIP_HISTONE`, `RNA_SEQ`, `CAGE`, `PROCAP`, `CONTACT_MAPS`, `SPLICE_SITE_USAGE` |
| `--interval-size` | Display window in bp (default: 32768). Does not affect prediction — AlphaGenome always predicts over 1Mb |
| `--tf-filter` | Comma-separated TF names to filter CHIP_TF tracks (e.g. `HNF4A,HNF4G`) |
| `--output` | Output PNG path |

---

### `scripts/score_variants.py` — batch variant scoring

Scores one or more variants across **all tissues and all assays** using
AlphaGenome's `RECOMMENDED_VARIANT_SCORERS`. Calls `model.score_variant()`
to produce a single aggregated effect size per track per variant, rather than
full genome-wide track predictions.

**Use this when you want to:**
- Process a list of variants (VCF or TSV input)
- Rank variants by predicted effect magnitude
- Identify which tissues and assays are most affected
- Quantify chromatin, expression, and splicing effects simultaneously

**Output:**
- `<o>.tsv` — full scores table (~63k rows per variant). One row per variant × scorer × track. Key columns: `variant_id`, `output_type`, `variant_scorer`, `biosample_name`, `ontology_curie`, `transcription_factor`, `gene_name`, `raw_score`
- `<o>_summary.tsv` — one row per variant, max |score| per output type as columns. Use this for ranking
- `<o>_splicing.tsv` — per-gene splicing scores (delta PSI)
- `results/score_plots/<variant>_chromatin_scores.png` — top 30 chromatin/TF effects (DIFF_LOG2_SUM)
- `results/score_plots/<variant>_expression_scores.png` — top 30 gene expression effects (GeneMaskLFC)
- `results/score_plots/<variant>_splicing_scores.png` — top 30 splicing effects (GeneMaskSplicing)

```bash
# Score a single variant (TSV input)
python scripts/score_variants.py \
    --input variants.tsv \
    --output results/scores.tsv

# Score a VCF
python scripts/score_variants.py \
    --input variants.vcf \
    --output results/scores.tsv

# Test on first variant only
python scripts/score_variants.py \
    --input variants.tsv \
    --max-variants 1 \
    --output results/test_scores.tsv

# Score subset of output types
python scripts/score_variants.py \
    --input variants.tsv \
    --output-types DNASE,ATAC,CHIP_TF,SPLICE_SITE_USAGE \
    --output results/scores.tsv
```

**Input TSV format:**

```
chrom   pos         ref     alt     variant_id
chr16   86072089    C       CTGT... chr16_insertion
chr7    107202048   C       A       chr7_ctcf_snv
```

**Scorer types and score interpretation:**

| Scorer | Output types | Metric | Interpretation |
|---|---|---|---|
| `CenterMaskScorer DIFF_LOG2_SUM` | DNASE, ATAC, CHIP_TF, CHIP_HISTONE, CAGE, PROCAP | log2(ALT/REF) summed over 501bp window | Positive = ALT gains signal; negative = ALT loses signal |
| `GeneMaskLFCScorer` | RNA_SEQ | log2 fold change over gene body | Predicted change in gene expression |
| `GeneMaskSplicingScorer` | SPLICE_SITES, SPLICE_SITE_USAGE | delta PSI | Predicted change in splice site usage; bounded ~±1 |
| `ContactMapScorer` | CONTACT_MAPS | correlation/distance between REF and ALT matrices | Higher = more different contact maps |

---

### `scripts/plot_top_hits.py` — visualize top scoring variants

Reads a scores TSV from `score_variants.py` and generates `variant_effect.py`
visualizations for the top N variants by predicted effect size. Automatically
extracts the most relevant tissues and TFs from the scores so you don't need
to specify them manually.

**Use this after `score_variants.py`** — no model loading required, runs in
seconds.

```bash
# Plot top 5 variants (auto-extract tissues and TFs)
python scripts/plot_top_hits.py \
    --scores results/scores.tsv \
    --top 5 \
    --dry-run   # preview commands first

# Run without --dry-run to execute
python scripts/plot_top_hits.py \
    --scores results/scores.tsv \
    --top 5

# Filter to specific output types before ranking
python scripts/plot_top_hits.py \
    --scores results/scores.tsv \
    --output-types CHIP_TF,DNASE \
    --top 5

# Override auto-extracted tissue/TF
python scripts/plot_top_hits.py \
    --scores results/scores.tsv \
    --tissue EFO:0001187 \
    --tf-filter HNF4A,HNF4G \
    --top 5
```

---

### `scripts/test_variant_prediction.py` — smoke test

Verifies that the container, GPU, and model weights are working correctly.
Run this first when setting up on a new node.

```bash
python scripts/test_variant_prediction.py
```

---

## Notebooks

### `notebooks/alphagenome_explore.ipynb`

Interactive notebook for exploring AlphaGenome predictions step by step.
Covers model loading, track metadata browsing (search by tissue, TF, or
ontology term), variant effect prediction, and plotting. Useful for
exploratory analysis before committing to batch scripts.

Launch on HPC:

```bash
singularity exec --nv \
    --env HF_HOME=$HF_HOME \
    -B /data/:/data/ -B /zata/:/zata/ \
    /zata/zippy/andrewsg/bin/alphagenome.sif \
    jupyter lab --ip=0.0.0.0 --no-browser --port=8888
```

Then SSH tunnel from your local machine: `ssh -L 8888:localhost:8888 z028`

---

## Typical workflow

```
1. Identify variants of interest (ClinVar, ChromBPNet hits, GWAS loci)
        │
        ▼
2. score_variants.py  ──►  scores.tsv  (all tissues, all assays, ~90s/variant)
        │
        ▼
3. Explore scores.tsv  ──►  which tissues? which genes? which assays?
        │
        ▼
4. plot_top_hits.py   ──►  auto-generated track figures for top hits
        │
        ▼
5. variant_effect.py  ──►  focused figures for specific tissues/assays
```

---

## Variants analyzed

| Variant | Gene | Phenotype | Primary mechanism |
|---|---|---|---|
| chr16:86,072,089 C>CTGTCG... | LINC01082 / FOXF1 | ClinVar pathogenic | De novo HNF4A/G binding site creation; GI chromatin opening |
| chr16:57,639,373 del15bp | ADGRG1 / GPR56 | Perisylvian polymicrogyria | RFX binding site loss; reduced lateral cortical GPR56 expression (Bae et al. 2014) |
| chr7:107,202,048 C>A | SLC26A4 | Pendred syndrome / hearing loss | CTCF motif disruption; TAD boundary weakening; aberrant SLC26A4 contacts |

---

## Output types reference

| Output type | Assay | What it measures |
|---|---|---|
| `DNASE` | DNase-seq | Chromatin accessibility |
| `ATAC` | ATAC-seq | Chromatin accessibility |
| `CHIP_TF` | TF ChIP-seq | Transcription factor binding |
| `CHIP_HISTONE` | Histone ChIP-seq | Histone modifications (H3K27ac, H3K4me3, etc.) |
| `RNA_SEQ` | RNA-seq | Gene expression (strand-specific) |
| `CAGE` | CAGE-seq | Transcription initiation |
| `PROCAP` | PRO-cap | Nascent transcription / enhancer RNA |
| `CONTACT_MAPS` | Hi-C / Micro-C | 3D chromatin contacts (log O/E) |
| `SPLICE_SITE_USAGE` | RNA-seq | Splice site usage fraction (PSI) |
| `SPLICE_JUNCTIONS` | RNA-seq | Splice junction coordinates and strength |