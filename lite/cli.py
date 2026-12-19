from __future__ import annotations

from typing import Optional, Tuple

import click

from lite.config import load_config


CONTEXT = {"help_option_names": ["-h", "--help"]}


@click.group(context_settings=CONTEXT)
def main() -> None:
    """LiTE: maintainable CTM trajectory distillation."""


@main.command()
@click.option(
    "--config",
    "config_path",
    default="configs/lite_stage2.yaml",
    show_default=True,
    type=click.Path(exists=True),
)
@click.option("--set", "overrides", multiple=True, help="Validated dotted override, for example loss.target_mode=aligned_delta.")
@click.option("--resume", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option(
    "--initialize",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Load model/EMA weights only; start a fresh optimizer, scheduler, and epoch counter.",
)
@click.option("--fast-dev-run", is_flag=True)
def train(
    config_path: str,
    overrides: Tuple[str, ...],
    resume: Optional[str],
    initialize: Optional[str],
    fast_dev_run: bool,
) -> None:
    """Train a CTM student."""
    from lite.training.runner import run_training

    if resume and initialize:
        raise click.UsageError("--resume and --initialize are mutually exclusive")
    config = load_config(config_path, list(overrides))
    if resume or initialize:
        resume_checkpoint = resume
        initial_checkpoint = initialize
    else:
        resume_checkpoint = (
            str(config.path(config.trainer.resume_checkpoint))
            if config.trainer.resume_checkpoint
            else None
        )
        initial_checkpoint = (
            str(config.path(config.trainer.initialize_checkpoint))
            if config.trainer.initialize_checkpoint
            else None
        )
    run_dir = run_training(
        config,
        resume_checkpoint=resume_checkpoint,
        initial_checkpoint=initial_checkpoint,
        fast_dev_run=fast_dev_run,
    )
    click.echo(str(run_dir))


@main.command("eval")
@click.option(
    "--config",
    "config_path",
    default="configs/lite_stage2.yaml",
    show_default=True,
    type=click.Path(exists=True),
)
@click.option("--set", "overrides", multiple=True)
@click.option("--checkpoint", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--split", type=click.Choice(["train", "validation"]), default="validation")
@click.option("--output-dir", default=None, type=click.Path(file_okay=False))
@click.option("--max-batches", type=int, default=None)
@click.option("--steps", default=None, help="Comma-separated rollout step counts.")
def evaluate(
    config_path: str,
    overrides: Tuple[str, ...],
    checkpoint: str,
    split: str,
    output_dir: Optional[str],
    max_batches: Optional[int],
    steps: Optional[str],
) -> None:
    """Evaluate a LiTE checkpoint on cached trajectories."""
    from lite.tools.evaluate import evaluate_checkpoint

    config = load_config(config_path, list(overrides))
    parsed_steps = [int(value) for value in steps.split(",")] if steps else None
    run_dir = evaluate_checkpoint(config, checkpoint, split, output_dir, max_batches, parsed_steps)
    click.echo(str(run_dir))


@main.group()
def prepare() -> None:
    """Create and normalize reusable trajectory artifacts."""


@main.group()
def check() -> None:
    """Validate configuration, data, and trajectory artifacts."""


@check.command("config")
@click.option(
    "--config",
    "config_path",
    default="configs/lite_stage2.yaml",
    show_default=True,
    type=click.Path(exists=True),
)
@click.option("--set", "overrides", multiple=True)
def check_config(config_path: str, overrides: Tuple[str, ...]) -> None:
    config = load_config(config_path, list(overrides))
    click.echo("valid: %s" % config.experiment)


from lite.tools.precompute_trajectory import main as _prepare_trajectory
from lite.tools.convert_trajectory_cache import main as _convert_trajectory
from lite.tools.convert_base_cache import main as _convert_base
from lite.tools.sanitize_trajectory import main as _sanitize
from lite.tools.compute_drift_radius import main as _drift_radius
from lite.tools.prepare_geometry_sidecars import main as _geometry_sidecars
from lite.tools.check_data import main as _check_data
from lite.tools.check_trajectory_quality import main as _check_quality

prepare.add_command(_prepare_trajectory, "trajectory")
prepare.add_command(_convert_trajectory, "trajectory-sidecars")
prepare.add_command(_convert_base, "base-cache")
prepare.add_command(_sanitize, "sanitize")
prepare.add_command(_drift_radius, "drift-radius")
prepare.add_command(_geometry_sidecars, "geometry-sidecars")
check.add_command(_check_data, "data")
check.add_command(_check_quality, "trajectory-quality")

from lite.tools.infer import main as _infer, export_checkpoint as _export_checkpoint
from lite.tools.benchmark import main as _benchmark

main.add_command(_infer, "infer")
main.add_command(_export_checkpoint, "export-checkpoint")
main.add_command(_benchmark, "benchmark")


if __name__ == "__main__":
    main()

