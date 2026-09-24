from __future__ import annotations

import weakref

import torch


class SparseRuntime:
    """Owns MinkowskiEngine and CUDA cache cleanup outside the training logic."""

    _DICT_DIAGNOSTIC_ATTRIBUTES = (
        "last_match_distance_stats",
        "last_attention_stats",
    )
    _TENSOR_DIAGNOSTIC_ATTRIBUTES = ("last_path_aux",)

    def __init__(self, empty_cuda_cache_interval: int = 1):
        self.empty_cuda_cache_interval = max(int(empty_cuda_cache_interval), 0)
        self.last_empty_step = -1
        self._tracked_modules = []

    def track_diagnostics(self, *modules) -> None:
        self._tracked_modules = [weakref.ref(module) for module in modules if module is not None]

    def _clear_model_diagnostics(self) -> None:
        live_modules = []
        for module_ref in self._tracked_modules:
            module = module_ref()
            if module is None:
                continue
            live_modules.append(module_ref)
            for attribute in self._DICT_DIAGNOSTIC_ATTRIBUTES:
                if hasattr(module, attribute):
                    setattr(module, attribute, {})
            # ExactPathAux retains the complete recurrent autograd chain.  It
            # must never survive a branch cleanup or the graph accumulates
            # across optimizer steps until the next long-gap batch OOMs.
            for attribute in self._TENSOR_DIAGNOSTIC_ATTRIBUTES:
                if hasattr(module, attribute):
                    setattr(module, attribute, None)
        self._tracked_modules = live_modules

    def cleanup(self, step: int, force_cuda: bool = False) -> None:
        self._clear_model_diagnostics()
        try:
            import MinkowskiEngine as ME

            if hasattr(ME, "clear_global_coordinate_manager"):
                ME.clear_global_coordinate_manager()
        except ImportError:
            pass
        if (
            torch.cuda.is_available()
            and self.empty_cuda_cache_interval > 0
            and (
                force_cuda
                or (int(step) != self.last_empty_step and int(step) % self.empty_cuda_cache_interval == 0)
            )
        ):
            torch.cuda.empty_cache()
            self.last_empty_step = int(step)
