# Paper 4 MST/AIM — Colab CPU run

The package runs the locked UCI CKD grid with seeded Private-PGM MST and AIM. Both methods use the histogram benchmark's public bins, including the missing-value state. Each synthetic dataset is hashed and reused by both classifiers and both arms. This seeded utility benchmark does not establish a privacy guarantee for the returned files. Keep the input and results ZIPs private.

## Upload and install

1. Open [Google Colab](https://colab.research.google.com/) and create a notebook. Under **Runtime → Change runtime type**, select **CPU**.
2. In the left **Files** panel, upload **paper4_mst_aim_colab.zip**.
3. Paste this into a cell to extract the ZIP and install into a dedicated environment. Python 3.12 is recommended.

    ~~~bash
    %%bash
    set -euo pipefail
    cd /content
    test ! -e /content/paper4_mst_aim
    mkdir /content/paper4_mst_aim
    unzip -q /content/paper4_mst_aim_colab.zip -d /content/paper4_mst_aim
    cd /content/paper4_mst_aim
    python3 --version
    python3 -m pip install uv
    python3 -m uv venv --python 3.12 .venv312
    python3 -m uv pip install --python .venv312/bin/python pip -r requirements_colab.txt
    git init private-pgm
    git -C private-pgm remote add origin https://github.com/ryan112358/private-pgm.git
    git -C private-pgm fetch --depth 1 origin ca1f2869a563217f891fea65a2c5261697cebbcb
    git -C private-pgm checkout --detach FETCH_HEAD
    git -C private-pgm rev-parse HEAD
    MPLBACKEND=Agg JAX_PLATFORMS=cpu PYTHONPATH=private-pgm/mechanisms .venv312/bin/python -B -c 'import aim, mst'
    ~~~

## Two-minute smoke gate

Run the next cell. It uses data seed 11, the 10% subset, epsilon 1, and noise seed 1001, once per method. It reloads each saved file and checks all four classifier/arm results. Proceed only if you see **PASS**. If it fails or times out, save the cell output.

~~~bash
%%bash
set -euo pipefail
cd /content/paper4_mst_aim
export PYTHONHASHSEED=0 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
timeout --kill-after=5s 120s .venv312/bin/python -B run_mst_aim_colab.py smoke \
  --private-pgm private-pgm --output /content/paper4_smoke
~~~

If an earlier smoke failed on a missing Matplotlib import, install matplotlib==3.10.8 in .venv312 with uv and set the next smoke --output to a fresh directory such as /content/paper4_smoke_retry. Use that same directory for --smoke in the grid command.

## Run the grid and download

Run this cell after the smoke passes. The full grid has 2,000 generator conditions and 8,000 classifier/arm rows, including explicit failures. Colab sessions may expire before completion. To work in chunks, add **--limit 50** and rerun with the same output path. Each condition is checkpointed. To resume after a runtime reset, save the output and smoke directories privately before the reset, restore them, and recreate the same environment.

~~~bash
%%bash
set -euo pipefail
cd /content/paper4_mst_aim
export PYTHONHASHSEED=0 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv312/bin/python -B run_mst_aim_colab.py run --private-pgm private-pgm \
  --smoke /content/paper4_smoke --output /content/paper4_results --zip /content/results.zip
~~~

After **Packaged 2000 conditions** appears, refresh the **Files** panel, find **results.zip**, and use its menu to download it. Put it here on your laptop:

    D:/Research_v2/paper4/colab/returned/results.zip

The return verifier checks SHA-256, the input and output rosters, and every successful 10% sample's Brier, AUROC, and single-class flags. Local replay requires the pinned classifier stack and does not import JAX or Private-PGM. The verifier records any last-bit difference between Colab and Windows and stops before publishing the updated tables and figure. It does not rerun synthesis locally.

## Source and scope

- CKD data, attributed to L. Rubini, P. Soundarapandian and P. Eswaran, are licensed CC BY 4.0. The bundle contains the exact CSV representation used by the locked study. [UCI dataset and license](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)
- Private-PGM commit **ca1f2869a563217f891fea65a2c5261697cebbcb** is pinned. The runner reuses upstream AIM and the upstream MST steps, with the public subset size used as the sample count. [Official repository](https://github.com/ryan112358/private-pgm)
- Epsilon labels are replacement-equivalent. Each generator uses half the displayed epsilon and add/remove delta = 1e-9 / (1 + exp(half epsilon)). Requested mechanism parameters and source hashes are recorded.
- The smoke gate uses the upstream estimator settings. A timeout blocks the grid.
