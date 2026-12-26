from pathlib import Path

import torch
import torch_npu  # noqa: F401


torch.ops.load_library(
    str(Path(__file__).parent / "lib" / "libfused_qk_rope_cache_ascendc.so")
)
