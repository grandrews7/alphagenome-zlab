# alphagenome-zlab

Sample inference, prediction, and visualization scripts for running [AlphaGenome](https://github.com/google-deepmind/alphagenome_research) on the Z-lab HPC cluster (NVIDIA H200).

AlphaGenome is a unified DNA sequence model from Google DeepMind that predicts functional genomic outputs — gene expression, splicing, chromatin accessibility, histone modifications, transcription factor binding, and chromatin contact maps — from up to 1 Mb of input sequence at single base-pair resolution.

---

## Contents

```
alphagenome-zlab/
├── src/
│   ├── alphagenome_zlab
    │   └── __init__.py     # Smoke test: variant effect on RNA-seq
├── img/
│   └── test.png            # Sample output from smoke test
├── pyproject.toml          # Package definition
├── uv.lock
├── .python-version
├── .gitignore
└── README.md
```

---

## Sample output

Variant effect prediction for `chr22:36,201,698 A>C` on RNA-seq signal in colon smooth muscle (UBERON:0001157). REF track in grey, ALT in red; vertical line marks the variant position.

![Sample variant prediction output](img/test.png)

---

## Setup

### Prerequisites

- A HuggingFace account with access to the AlphaGenome model weights
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

### 1. Install the alphagneome-zlab package

Since this is a  python package, you can install it how you normally would any other source python package. However, we recommend using `uv venv` for the best experience.

```bash
mkdir -p ~/alphagenome-zlab-demo
cd ~/alphagenome-zlab-demo
uv venv
uv pip install "git+https://github.com/grandrews7/alphagenome-zlab@main"
```

### 2. Get HuggingFace access

Two separate steps are required:

**a.** Create a free account and generate a **read token** at https://huggingface.co/settings/tokens

**b.** Request access to the model weights at https://huggingface.co/google/alphagenome-all-folds — approval is automated and near-instant

### 3. Store your token

```bash
echo 'export HUGGING_FACE_HUB_TOKEN=hf_yourtoken' > ~/.alphagenome_env
echo 'export HF_HOME=/zata/zippy/$USER/hf_cache'  >> ~/.alphagenome_env
chmod 600 ~/.alphagenome_env
```

> **Note:** Never commit your token to this repository. `.env` files are in `.gitignore`.
> Once the weights are downloaded to the shared `HF_HOME` cache, the token is no longer needed for day-to-day use.

---

## Running

### Smoke test

Runs a full variant effect prediction on a canonical chr22 locus and saves a plot:

```bash
cd ~/alphagenome-zlab-demo
source ~/.alphagenome_env
srun -p gpuh200 --gres=gpu:1 --pty /bin/bash
source .venv/bin/activate
alphagenome-zlab -o img/test.png 
```

Expected output:
```
============================================================
  AlphaGenome — Variant Prediction Smoke Test
============================================================
── Import check ─────────────────────────────────────────────
[OK] All imports successful.
── GPU check ────────────────────────────────────────────────
[OK] JAX sees 1 GPU(s):
     cuda:0
── Running prediction ───────────────────────────────────────
[INFO] Loading model (folds=all_folds) from HuggingFace …
       (This will download weights on first run — may take a while)
[OK] Model loaded in 25.0s
[INFO] Locus  : chr22:35,677,410-36,725,986
[INFO] Variant: chr22:36,201,698 A>C
[INFO] Running variant prediction (RNA-seq, colon smooth muscle) …
[OK] Prediction completed in 56.8s
[OK] Output sanity checks passed.
[INFO] Generating plot …
[OK] Plot saved to: .../img/test.png
============================================================
  All checks passed ✓
============================================================
```

### Script options

| Flag | Default | Description |
|------|---------|-------------|
| `--output` / `-o` | `alphagenome_test_output.png` | Path for saved plot |
| `--folds` | `all_folds` | Model fold(s) to load (`all_folds`, `fold1`–`fold5`) |
| `--cache-dir` | `$HF_HOME` | HuggingFace weights cache directory |
| `--dpi` | `150` | Output figure DPI |

---

## Hardware notes

Tested on NVIDIA H200 NVL (143 GB VRAM) with driver 580.95.05. The `all_folds` model requires substantial GPU memory — for multi-GPU jobs adjust `XLA_PYTHON_CLIENT_MEM_FRACTION` (default `0.90`) accordingly.

---

## References

- AlphaGenome paper: [Avsec et al., *Nature* 2025](https://www.nature.com/articles/s41586-025-10014-0)
- Model code: [google-deepmind/alphagenome_research](https://github.com/google-deepmind/alphagenome_research)
- API client: [google-deepmind/alphagenome](https://github.com/google-deepmind/alphagenome)
