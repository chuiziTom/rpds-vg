"""Record the environment in which R0.1 was executed.

Read-only: queries GPU/driver/CUDA/torch versions, conda envs and the other
processes running on the machine.  Nothing is modified.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rpds.common import PROJECT_ROOT, write_json


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"<error: {e}>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/r01_attention/environment.json")
    args = ap.parse_args()

    import torch

    info = {
        "timestamp": sh("date -Is"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_count": torch.cuda.device_count(),
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "nvidia_smi": sh("nvidia-smi --query-gpu=index,name,memory.total,memory.used,"
                         "memory.free,utilization.gpu,driver_version --format=csv"),
        "conda_envs": sh("ls ~/miniconda3/envs ~/.conda/envs 2>/dev/null"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "python_env_kind": "venv (--system-site-packages) over conda env igta-r10",
        "transformers": sh(f"{sys.executable} -c 'import transformers;print(transformers.__version__)'"),
        "timm": sh(f"{sys.executable} -c 'import timm;print(timm.__version__)'"),
        "numpy": sh(f"{sys.executable} -c 'import numpy;print(numpy.__version__)'"),
        "other_gpu_processes": sh("nvidia-smi --query-compute-apps=pid,used_memory "
                                  "--format=csv"),
        "python_processes": sh("ps -eo user,pid,etime,pcpu,pmem,cmd | grep python | "
                               "grep -v grep | head -20"),
        "disk": sh("df -h /home /data | tail -3"),
        "msdeformattn": None,
    }
    try:
        import MultiScaleDeformableAttention  # noqa: F401
        info["msdeformattn"] = "native CUDA extension importable"
    except Exception:
        info["msdeformattn"] = ("native CUDA extension NOT importable (built against "
                                "CUDA 11, libcudart.so.11.0 missing); using the upstream "
                                "pure-PyTorch reference implementation "
                                "multi_scale_deformable_attn_pytorch")
    out = PROJECT_ROOT / args.out
    write_json(out, info)
    print(json.dumps(info, indent=1)[:3000])


if __name__ == "__main__":
    main()
