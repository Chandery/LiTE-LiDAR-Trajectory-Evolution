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

- `lite/`: LiTE model, training, data, and evaluation implementation.
- `configs/ctm_exact_recurrent_control_t3.yaml`: the paper training
  configuration.
- `run.py`: command-line entry point for training and evaluation.
- `scripts/run_ctm_exact_recurrent_control.sh`: training launcher.
- `figures/intro_banner.png`: overview figure used in the paper.
- `checkpoints/lite-ctm-base.ckpt`: the main checkpoint, distributed
  separately because of its size.

The LiDiff teacher checkout, SemanticKITTI, teacher trajectories, and cache
artifacts are external dependencies and are intentionally not included.

## SemanticKITTI data

LiTE follows the SemanticKITTI scene-completion layout used by the official
[LiDiff repository](https://github.com/PRBonn/LiDiff). Download the Velodyne
scans, calibration and pose files from the
[SemanticKITTI dataset page](https://www.semantic-kitti.org/dataset.html),
then place them under `dataset/sequences/`:

```text
SemanticKITTI/
└── dataset/
    └── sequences/
        ├── 00/
        │   ├── velodyne/*.bin
        │   └── labels/*.label
        ├── ...
        ├── 08/                 # validation sequence
        └── 11/ ... 21/         # test sequences
```

Sequences 00--10 provide dense training annotations, sequence 08 is used for
validation in the paper, and sequences 11--21 form the held-out test split.
The `.label` files store one 32-bit value per point; the lower 16 bits encode
the semantic label and the upper 16 bits encode the temporally consistent
instance id. For scene completion, the voxel archives and the generated
sequence maps are also required. Follow the LiDiff preprocessing procedure to
generate the complete-scene maps from the scans and poses before preparing
LiTE's trajectory and cache artifacts.

The SemanticKITTI download is version 1.1 for scene completion. Please follow
the dataset license and cite SemanticKITTI when using the data.

## Requirements

The reference environment uses Python 3.8, PyTorch 2.4.1 with CUDA 12.4,
Lightning 2.3.3, and MinkowskiEngine. The LiDiff teacher and its dependencies
must be available beside this repository or at the paths specified in the
configuration.

LiTE uses the LiDiff refinement network during data preparation and evaluation.
The pretrained refinement weights are available from the LiDiff release:
[refine\_net.ckpt](https://www.ipb.uni-bonn.de/html/projects/lidiff/refine_net.ckpt).
Save the file at the location expected by the LiDiff configuration before
preparing the LiTE artifacts.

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
python run.py check config \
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
python run.py eval \
  --config configs/ctm_exact_recurrent_control_t3.yaml \
  --checkpoint checkpoints/lite-ctm-base.ckpt \
  --split validation \
  --steps 1,2,4
```

For a quick smoke test, add `--max-batches 1`. Use `--output-dir` to select a
separate directory for predictions and metrics.

## Checkpoint download

The checkpoint is intentionally excluded from ordinary Git pushes because it
is approximately 516 MB. Download the released checkpoint from
[Google Drive](https://drive.google.com/file/d/1uIXsFDzWu2230HaNiRs5fkLZT2zO0sxN/view?usp=sharing)
and place it at `checkpoints/lite-ctm-base.ckpt`.

## License

See `LICENSE` for the project license.
