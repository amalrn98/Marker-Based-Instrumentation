"""Probe remote GPU hardware and recommend Stage 2 dtype and batch settings."""

from __future__ import annotations

import json
import sys
from typing import Any

import torch


def probe() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if not torch.cuda.is_available():
        info["device"] = "cpu"
        info["recommended_dtype"] = "float32"
        info["recommended_batch_size"] = 32
        return info

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    info.update(
        {
            "device": "cuda",
            "gpu_name": props.name,
            "vram_gb": round(vram_gb, 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "bf16_supported": bf16_ok,
            "recommended_dtype": "bfloat16" if bf16_ok else "float16",
            "recommended_batch_size": 64 if vram_gb >= 20.0 else 32,
        }
    )
    return info


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
