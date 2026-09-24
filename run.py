"""Run TrajSculpt directly, using the selected YAML as the runtime source."""

import os
import sys

from trajsculpt.config import load_config


def configure_dependency_paths() -> None:
    config_path = "configs/ctm_radius_attn_random_hybrid_dsm_reentry.yaml"
    arguments = sys.argv[1:]
    overrides = []
    for index, argument in enumerate(arguments):
        if argument == "--config" and index + 1 < len(arguments):
            config_path = arguments[index + 1]
            break
        if argument.startswith("--config="):
            config_path = argument.split("=", 1)[1]
            break
    for index, argument in enumerate(arguments):
        if argument == "--set" and index + 1 < len(arguments):
            overrides.append(arguments[index + 1])
        elif argument.startswith("--set="):
            overrides.append(argument.split("=", 1)[1])
    config = load_config(config_path, overrides)
    os.environ["LIDIFF_ROOT"] = config.paths.lidiff_root
    os.environ["SEMANTICKITTI_ROOT"] = config.paths.semantic_kitti_root
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(device) for device in config.trainer.gpus)


if __name__ == "__main__":
    configure_dependency_paths()
    from trajsculpt.cli import main

    main()
