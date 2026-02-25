# AlphaGenome Research - JAX + pip-bundled CUDA 12
# Targets NVIDIA H200 / H100 (Hopper architecture, sm_90)
#
# Uses plain ubuntu:22.04 (no nvidia/cuda base image) with CUDA delivered
# entirely via pip wheels — the same approach used in our working agront
# container. This avoids conflicts between the base image's CUDA stack and
# the pip-bundled one that JAX actually uses.
#
# Build:
#   docker build -t alphagenome:latest .
#
# Convert for Singularity/Apptainer:
#   singularity build alphagenome.sif docker-daemon://alphagenome:latest
#
# Run on HPC (one-time token needed to download weights):
#   singularity exec --nv \
#     --env HUGGING_FACE_HUB_TOKEN=hf_yourtoken \
#     --env HF_HOME=/zata/zippy/shared/hf_cache \
#     -B /data/:/data/ -B /zata/:/zata/ \
#     alphagenome.sif python scripts/test.py

FROM ubuntu:22.04

LABEL maintainer="your-email@institution.edu"
LABEL description="AlphaGenome research environment with JAX + pip-bundled CUDA 12 for H200 GPUs"

ENV DEBIAN_FRONTEND=noninteractive

# ── System packages ───────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        locales \
        wget \
        curl \
        git \
        gnupg \
        build-essential \
        unzip \
        less \
        nano \
        zlib1g-dev \
        libbz2-dev \
        liblzma-dev \
        libcurl4-openssl-dev \
        libssl-dev \
        libhdf5-dev \
        tabix \
        bedtools \
        samtools \
        bcftools \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 22.04 ships Python 3.10; alphagenome_research requires >=3.11.
# Add the deadsnakes PPA manually (add-apt-repository requires gpg-agent
# which isn't available in minimal Docker build environments).
RUN curl -fsSL https://keyserver.ubuntu.com/pks/lookup?op=get\&search=0xF23C5A6CF475977595C89F51BA6932366A755776 \
        | gpg --dearmor -o /etc/apt/trusted.gpg.d/deadsnakes.gpg \
    && echo "deb https://ppa.launchpadcontent.net/deadsnakes/ppa/ubuntu jammy main" \
        > /etc/apt/sources.list.d/deadsnakes.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-dev \
        python3.11-distutils \
        python3.11-venv \
    && rm -rf /var/lib/apt/lists/*

# Bootstrap pip for 3.11 (deadsnakes doesn't bundle it)
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11

RUN locale-gen en_US.UTF-8
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8

RUN update-alternatives --install /usr/bin/python  python  /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/pip    pip     /usr/local/bin/pip3.11 1

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# ── pip upgrade ───────────────────────────────────────────────────────────────
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

# ── JAX + pip-bundled CUDA ────────────────────────────────────────────────────
# jax-cuda12-plugin[with_cuda] is the key package — it explicitly bundles ALL
# required CUDA libraries (cusparse, cublas, cufft, curand, cudnn, nccl, etc.)
# as Python wheels, which is what makes this work reliably under Singularity
# without a nvidia/cuda base image.
RUN python -m pip install --no-cache-dir \
    "jax[cuda12_pip]" \
    "jax-cuda12-plugin[with_cuda]"

# ── AlphaGenome API client ────────────────────────────────────────────────────
RUN python -m pip install --no-cache-dir alphagenome

# ── AlphaGenome research code ─────────────────────────────────────────────────
RUN git clone https://github.com/google-deepmind/alphagenome_research.git /opt/alphagenome_research \
    && python -m pip install --no-cache-dir -e /opt/alphagenome_research

# ── Scientific + genomics stack ───────────────────────────────────────────────
RUN python -m pip install --no-cache-dir \
        numpy \
        pandas \
        scipy \
        matplotlib \
        seaborn \
        scikit-learn \
        tqdm \
        ipykernel \
        jupyterlab \
        pyfaidx \
        pyranges \
        pybedtools \
        polars \
        pyBigWig \
        h5py \
        pyarrow \
        huggingface_hub \
        aiohttp \
        requests

# ── Environment ───────────────────────────────────────────────────────────────
ENV JAX_PLATFORM_NAME=gpu
ENV XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
ENV TF_FORCE_GPU_ALLOW_GROWTH=true

# ── Sanity check at build time ────────────────────────────────────────────────
# GPU not visible during build — expected. Just confirms imports are intact.
RUN python -c "import jax; print('JAX version:', jax.__version__)" \
    && python -c "import alphagenome; print('alphagenome OK')" \
    && python -c "import alphagenome_research; print('alphagenome_research OK')"

WORKDIR /workspace
CMD ["/bin/bash"]