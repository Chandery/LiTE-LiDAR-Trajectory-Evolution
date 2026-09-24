from __future__ import annotations

import os
import random
import json
from datetime import timedelta
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from trajsculpt.config import ProjectConfig, create_run_dir, write_run_manifest
from trajsculpt.runtime.gpu import configure_visible_gpus


_SHARED_RUN_DIR_ENV = "TRAJSCULPT_INTERNAL_RUN_DIR"


def distributed_rank() -> int:
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))


def prepare_shared_run_dir(
    config: ProjectConfig,
    argv: Optional[List[str]] = None,
) -> Path:
    """Create one run directory on rank zero and reuse it in DDP workers."""

    rank = distributed_rank()
    inherited = os.environ.get(_SHARED_RUN_DIR_ENV)
    if rank != 0:
        if not inherited:
            raise RuntimeError("DDP worker did not inherit the shared TrajSculpt run directory")
        run_dir = Path(inherited)
        if not (run_dir / "resolved_config.yaml").is_file():
            raise RuntimeError("Shared TrajSculpt run directory is not initialized: %s" % run_dir)
        return run_dir

    run_dir = create_run_dir(config)
    write_run_manifest(config, run_dir, argv)
    os.environ[_SHARED_RUN_DIR_ENV] = str(run_dir)
    return run_dir


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def checkpoint_callback_kwargs(config: ProjectConfig, run_dir: Path) -> dict:
    """Keep frequent metric validation independent from large checkpoint writes."""
    return {
        "dirpath": str(run_dir / "checkpoints"),
        "filename": config.experiment + "-{epoch:02d}-{val_detail_score:.4f}-{val_gt_chamfer:.4f}",
        "monitor": config.trainer.checkpoint_monitor,
        "mode": config.trainer.checkpoint_mode,
        "save_top_k": config.trainer.checkpoint_top_k,
        "save_last": config.trainer.checkpoint_save_last,
        "save_on_train_epoch_end": True,
    }


def _module_parameter_diff(left, right) -> dict:
    if left is None or right is None:
        return {"max_abs": None, "max_relative": None}
    max_abs = 0.0
    max_relative = 0.0
    for (_, a), (_, b) in zip(left.named_parameters(), right.named_parameters()):
        delta = (a.detach().float() - b.detach().float()).abs()
        max_abs = max(max_abs, float(delta.max().item()))
        denom = b.detach().float().abs().clamp_min(1e-12)
        max_relative = max(max_relative, float((delta / denom).max().item()))
    return {"max_abs": max_abs, "max_relative": max_relative}


def _checkpoint_has_target(state_dict: dict) -> bool:
    return any(
        name.startswith("target_student.") or name.startswith("target_partial_encoder.")
        for name in state_dict
    )


def _student_only_state_dict(state_dict: dict) -> dict:
    return {
        name: value
        for name, value in state_dict.items()
        if not name.startswith("target_student.") and not name.startswith("target_partial_encoder.")
    }


def run_training(
    config: ProjectConfig,
    resume_checkpoint: Optional[str] = None,
    initial_checkpoint: Optional[str] = None,
    fast_dev_run: bool = False,
    argv: Optional[List[str]] = None,
) -> Path:
    if resume_checkpoint and initial_checkpoint:
        raise ValueError("resume_checkpoint and initial_checkpoint are mutually exclusive")
    devices = configure_visible_gpus(config.trainer.gpus)
    device_count = len(devices)
    # Respect NCCL transport selection from the host/environment. In particular,
    # do not disable P2P: H100 NVLink nodes should use their native GPU fabric.
    os.environ["LIDIFF_ROOT"] = config.paths.lidiff_root
    os.environ["LIDPM_ROOT"] = config.paths.lidpm_root
    os.environ.setdefault("OMP_NUM_THREADS", "16")

    from lightning.pytorch import Trainer, seed_everything
    from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
    from lightning.pytorch.strategies import DDPStrategy
    from lightning.pytorch.loggers import TensorBoardLogger
    import MinkowskiEngine as ME

    from trajsculpt.data.trajectories import CTMTrajectoryDataModule
    from trajsculpt.training.module import CTMDistillationModule

    seed_everything(config.trainer.seed, workers=False)
    set_deterministic(config.trainer.seed)
    ME.set_sparse_tensor_operation_mode(ME.SparseTensorOperationMode.SEPARATE_COORDINATE_MANAGER)

    if fast_dev_run:
        config.trainer.num_workers = 0
        config.trainer.persistent_workers = False
        config.trainer.shuffle = False

    run_dir = prepare_shared_run_dir(config, argv)
    legacy = config.to_legacy_dict()
    data = CTMTrajectoryDataModule(legacy)
    model = CTMDistillationModule(config)
    if initial_checkpoint:
        payload = torch.load(initial_checkpoint, map_location="cpu")
        state_dict = payload.get("state_dict", payload)
        checkpoint_has_target = _checkpoint_has_target(state_dict)
        if config.model.target_model:
            incompatible = model.load_state_dict(state_dict, strict=False)
            allowed_missing = {
                name
                for name in incompatible.missing_keys
                if name.startswith("target_partial_encoder.") or name.startswith("target_student.")
            }
            unexpected = list(incompatible.unexpected_keys)
            unexpected_missing = [
                name for name in incompatible.missing_keys if name not in allowed_missing
            ]
            if unexpected or unexpected_missing:
                raise RuntimeError(
                    "Initial checkpoint is incompatible with target-enabled model: "
                    "missing=%s unexpected=%s" % (unexpected_missing, unexpected)
                )
            if config.trainer.initialize_target_mode == "copy_student":
                model.copy_student_to_target()
            elif allowed_missing:
                raise RuntimeError("preserve_checkpoint_ema requires target weights in the checkpoint")
            report = {
                "checkpoint": str(initial_checkpoint),
                "mode": config.trainer.initialize_target_mode,
                "student_loaded": True,
                "checkpoint_has_ema_target": checkpoint_has_target,
                "target_copied_from_student": config.trainer.initialize_target_mode == "copy_student",
                "missing_keys": list(incompatible.missing_keys),
                "unexpected_keys": list(incompatible.unexpected_keys),
                "partial_encoder_parameter_diff": _module_parameter_diff(
                    model.partial_encoder, model.target_partial_encoder
                ),
                "student_parameter_diff": _module_parameter_diff(
                    model.student, model.target_student
                ),
            }
            if distributed_rank() == 0:
                (run_dir / "initialization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        else:
            incompatible = model.load_state_dict(_student_only_state_dict(state_dict), strict=False)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(
                    "Initial checkpoint is incompatible with student-only model: missing=%s unexpected=%s"
                    % (list(incompatible.missing_keys), list(incompatible.unexpected_keys))
                )
            if distributed_rank() == 0:
                report = {
                    "checkpoint": str(initial_checkpoint),
                    "mode": "student_only",
                    "student_loaded": True,
                    "checkpoint_has_ema_target": checkpoint_has_target,
                    "target_copied_from_student": False,
                }
                (run_dir / "initialization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    class SamplerEpochCallback(Callback):
        def on_train_epoch_start(self, trainer, pl_module) -> None:
            if trainer.datamodule is not None and hasattr(trainer.datamodule, "set_epoch"):
                trainer.datamodule.set_epoch(int(trainer.current_epoch))

    # Validation can run many times inside an epoch. Rank checkpoints with the
    # latest complete metric, but write the large files only once per epoch.
    checkpoint = ModelCheckpoint(**checkpoint_callback_kwargs(config, run_dir))
    logger = TensorBoardLogger(str(run_dir), name="logs", version="", default_hp_metric=False)
    callbacks = [SamplerEpochCallback(), LearningRateMonitor(logging_interval="step"), checkpoint]
    trainer_kwargs = {
        "accelerator": "gpu",
        "devices": device_count,
        "precision": config.trainer.precision,
        "max_epochs": config.trainer.max_epochs,
        "logger": logger,
        "callbacks": callbacks,
        "log_every_n_steps": 1,
        "check_val_every_n_epoch": config.trainer.validation_every_n_epochs,
        "num_sanity_val_steps": 0,
        "fast_dev_run": fast_dev_run,
    }
    if config.trainer.max_steps is not None:
        trainer_kwargs["max_steps"] = int(config.trainer.max_steps)
    if config.trainer.validation_interval_batches is not None:
        trainer_kwargs["val_check_interval"] = config.trainer.validation_interval_batches
    if device_count > 1:
        trainer_kwargs["strategy"] = DDPStrategy(
            find_unused_parameters=config.trainer.find_unused_parameters,
            timeout=timedelta(minutes=30),
        )
    trainer = Trainer(**trainer_kwargs)
    if config.trainer.validate_before_fit and not fast_dev_run:
        model._record_initial_validation = True
        parameter_diff = _module_parameter_diff(model.student, model.target_student)
        model._initial_student_target_parameter_diff = parameter_diff["max_abs"]
        if config.trainer.initialize_target_mode == "copy_student" and parameter_diff["max_abs"] is not None:
            if parameter_diff["max_abs"] >= 1e-6:
                raise RuntimeError("copy_student initialization did not produce an equivalent target")
        if distributed_rank() == 0 and initial_checkpoint:
            report_path = run_dir / "initialization_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["pre_fit_student_target_parameter_diff"] = parameter_diff
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        trainer.validate(model, datamodule=data, verbose=False)
    trainer.fit(model, datamodule=data, ckpt_path=resume_checkpoint)
    return run_dir
