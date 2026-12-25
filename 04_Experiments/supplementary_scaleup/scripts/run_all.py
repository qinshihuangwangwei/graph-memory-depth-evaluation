"""One-command orchestrator for Stage 1 supplementary scale-up experiments."""
from __future__ import annotations

import os
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
EXP4_PY = os.environ.get("EXP4_PYTHON", sys.executable)
CUDA_PY = os.environ.get("CUDA_PYTHON", sys.executable)
PLOT_PY = os.environ.get("PLOT_PYTHON", sys.executable)

ENV = os.environ.copy()
ENV.update({
    "PYTHONUTF8": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
})


def run_step(py: str, script: str, *args: str) -> None:
    cmd = [py, "-B", str(HERE / script), *args]
    print(">>>", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, env=ENV, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({res.returncode}): {' '.join(cmd)}")


def main() -> None:
    run_step(EXP4_PY, "task1_qmsum_prep.py", "--stage", "download_ner")
    run_step(CUDA_PY, "task1_qmsum_prep.py", "--stage", "encode_minilm")
    run_step(EXP4_PY, "task1_qmsum_eval.py")

    run_step(EXP4_PY, "task2_download_lmm.py")
    run_step(EXP4_PY, "task2_lmm_prepare_encode.py", "--stage", "prepare")
    run_step(CUDA_PY, "task2_lmm_prepare_encode.py", "--stage", "encode")
    run_step(EXP4_PY, "task2_lmm_features_infer_eval.py", "--stage", "features")
    run_step(EXP4_PY, "task2_lmm_features_infer_eval.py", "--stage", "infer_nbfnet")
    run_step(CUDA_PY, "task2_lmm_features_infer_eval.py", "--stage", "infer_gat")
    run_step(EXP4_PY, "task2_lmm_features_infer_eval.py", "--stage", "evaluate")
    run_step(PLOT_PY, "make_stage2_figures.py")


if __name__ == "__main__":
    main()
