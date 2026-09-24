from __future__ import annotations

import os
from typing import List, Optional, Sequence, Union


GpuSelection = Optional[Union[str, int, Sequence[int]]]


def parse_gpu_list(value: GpuSelection) -> List[int]:
    if isinstance(value, int):
        return [value]
    if value is not None and not isinstance(value, str):
        return [int(device) for device in value]
    if value is None or not str(value).strip() or str(value).lower() == "all":
        return []
    return [int(part.strip()) for part in str(value).split(",") if part.strip()]


def configure_visible_gpus(value: GpuSelection) -> List[int]:
    devices = parse_gpu_list(value)
    if devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(device) for device in devices)
    return devices
