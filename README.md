# LiTE: LiDAR Trajectory Evolution

Official code release for **LiTE**, a fast diffusion-based method for LiDAR
scene completion. LiTE simulates multiple teacher-aligned micro steps at a
deep feature interface, so trajectory evolution is preserved while the full
denoising backbone is evaluated only once per student transition. Its
Visibility-Conditioned Latent Transport (VCLT) module refreshes scan-to-point
correspondences as the latent state evolves and uses sensor-ray visibility to
route local geometric refinement.

![LiTE overview](figures/intro_banner.png)

LiTE supports multiple inference depths with one trained model. On
SemanticKITTI, the released model provides the quality--efficiency trade-off
reported in the paper, including an 18.4x sampling speedup over the 50-step
LiDiff teacher and a 5.9x speedup over 8-step ScoreLiDAR.

## Repository contents

- `trajsculpt/`: LiTE model, training, data, and evaluation implementation.
- `configs/ctm_exact_recurrent_control_t3.yaml`: the paper training
  configuration.
- `run.py`: command-line entry point for training and evaluation.
- `scripts/run_ctm_exact_recurrent_control.sh`: training launcher.
- `figures/intro_banner.png`: overview figure used in the paper.
- `checkpoints/lite-ctm-base.ckpt`: the main checkpoint, distributed
  separately because of its size.

The LiDiff teacher checkout, SemanticKITTI, teacher trajectories, and cache
artifacts are external dependencies and are intentionally not included.

## Requirements

The reference environment uses Python 3.8, PyTorch 2.4.1 with CUDA 12.4,
Lightning 2.3.3, and MinkowskiEngine. The LiDiff teacher and its dependencies
must be available beside this repository or at the paths specified in the
configuration.

The release expects the following sibling layout by default:

```text
workspace/
  LiTE/
  LiDiff/
  SemanticKITTI/
```

Edit `paths.lidiff_root` and `paths.semantic_kitti_root` in
`configs/ctm_exact_recurrent_control_t3.yaml` when using a different layout.
The trajectory, base-cache, and geometry-sidecar directories referenced by the
same file must also be prepared from the LiDiff teacher pipeline.

## Setup

```bash
cd LiTE
./init.sh quick
python run.py check config \\
  --config configs/ctm_exact_recurrent_control_t3.yaml
```

The quick check validates the Python syntax and the paper configuration. A
CUDA-enabled environment with the external data artifacts is required for
training or full evaluation.

## Training

After preparing the LiDiff teacher artifacts and SemanticKITTI data, run:

```bash
./scripts/run_ctm_exact_recurrent_control.sh
```

The launcher reads all training choices from the YAML and writes checkpoints
and logs under `runs/`. To resume or initialize from a checkpoint, use the
corresponding `trainer` fields in the configuration or call `run.py train`
directly.

## Inference and evaluation

Place the released checkpoint at
`checkpoints/lite-ctm-base.ckpt`, then evaluate one, two, or four LiTE
transitions with:

```bash
python run.py eval \\
  --config configs/ctm_exact_recurrent_control_t3.yaml \\
  --checkpoint checkpoints/lite-ctm-base.ckpt \\
  --split validation \\
  --steps 1,2,4
```

For a quick smoke test, add `--max-batches 1`. Use `--output-dir` to select a
separate directory for predictions and metrics.

## Checkpoint download

The checkpoint is intentionally excluded from ordinary Git pushes because it
is approximately 516 MB. Upload `checkpoints/lite-ctm-base.ckpt` to the
project's anonymous file host or Google Drive and replace this sentence with
the public download link before submitting the paper. The expected SHA256 is:

```text
f7e8badfff6ae79bfb7c19ae3f059c4b5412e846486f8ac9b96d7b973c6ac761
```

## License

See `LICENSE` for the project license.
