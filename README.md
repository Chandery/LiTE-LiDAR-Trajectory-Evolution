# LiTE: LiDAR Trajectory Evolution

**Many Steps, One Pass: Latent Trajectory Simulation for Efficient LiDAR Scene
Completion** — accepted to **ICLR 2027**.

Official code release for **LiTE**, a fast diffusion-based method for LiDAR
scene completion. LiTE simulates multiple teacher-aligned micro steps at a
deep feature interface, so trajectory evolution is preserved while the full
denoising backbone is evaluated only once per student transition. Its
Visibility-Conditioned Latent Transport (VCLT) module refreshes scan-to-point
correspondences as the latent state evolves and uses sensor-ray visibility to
route local geometric refinement.

![LiTE overview](figures/intro_banner.png)

LiTE supports multiple inference depths with one trained model. On
SemanticKITTI, the released four-step model reduces denoising time by
15x relative to the 50-step LiDiff teacher and by 2.8x relative to 8-step
ScoreLiDAR (one NVIDIA H800, batch size 1), and achieves the best Chamfer
distance and JSD among few-step distillation methods.

## Results of the released checkpoint

Four LiTE transitions; † marks outputs passed through the fixed LiDiff refiner.
The same checkpoint is used on both datasets without retraining.

| Dataset | Output | CD ↓ | JSD ↓ | EMD ↓ | IoU 0.5 ↑ | IoU 0.2 ↑ | IoU 0.1 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| SemanticKITTI seq. 08 | LiTE | 0.359 | 0.395 | 18.71 | 34.82 | 17.19 | 4.93 |
| SemanticKITTI seq. 08 | LiTE† | 0.283 | 0.361 | 18.74 | 36.82 | 25.81 | 13.67 |
| KITTI-360 | LiTE | 0.447 | 0.407 | 17.55 | 31.03 | 12.91 | 3.29 |
| KITTI-360 | LiTE† | 0.377 | 0.388 | 17.69 | 31.93 | 20.92 | 9.18 |

## Repository contents

- `lite/`: LiTE model, training, data, and evaluation implementation.
- `configs/lite_stage1.yaml`: stage-1 training (20 epochs from random
  initialization).
- `configs/lite_stage2.yaml`: stage-2 fine-tuning with the terminal
  structural losses (5 epochs); also the configuration used for evaluation.
- `run.py`: command-line entry point (`infer`, `benchmark`, `train`, `eval`,
  `export-checkpoint`).
- `lite/inference.py`: teacher-free inference used by `infer` and
  `benchmark`.
- `scripts/train_stage1.sh`, `scripts/train_stage2.sh`: training launchers.
- `figures/intro_banner.png`: overview figure used in the paper.
- `checkpoints/lite.ckpt`: the released checkpoint behind the paper's main
  results (EMA weights only, 33.7 M parameters), distributed separately.

The LiDiff checkout and SemanticKITTI are external dependencies. Teacher
trajectories and cache artifacts are needed only for training and are not
distributed.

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
`configs/lite_stage1.yaml` and `configs/lite_stage2.yaml` when using a
different layout.
Training additionally needs the trajectory, base-cache, and geometry-sidecar
directories referenced by the same files, prepared from the LiDiff teacher
pipeline. Inference does not.

## Setup

```bash
cd LiTE
./init.sh quick
```

The quick check validates the Python syntax and both training
configurations. A
CUDA-enabled environment is required for inference and training.

## Training

Training has two stages. After preparing the LiDiff teacher artifacts and
SemanticKITTI data, run stage 1 (20 epochs, learning rate 1e-4 with a
half-cosine schedule):

```bash
./scripts/train_stage1.sh
```

Then fine-tune the last stage-1 checkpoint for 5 epochs at a constant
learning rate of 3e-5 with the terminal structural losses (multiscale voxel
occupancy, density collision, keypoint coverage, and corner angle):

```bash
./scripts/train_stage2.sh runs/lite_stage1/<run>/checkpoints/last.ckpt
```

Stage 2 requires the geometry sidecars referenced by
`data.geometry_sidecar_dir`. Each launcher writes checkpoints and logs under
`runs/`. The released checkpoint is the final (fifth) stage-2 epoch.

## Inference

Inference needs only the released checkpoint, this repository, and the LiDiff
checkout (scan preprocessing and the optional refiner). No teacher model,
teacher trajectory, or cache artifact is required. Complete a scan with four
LiTE transitions:

```bash
python run.py infer \
  --checkpoint checkpoints/lite.ckpt \
  --scan path/to/000000.bin \
  --steps 4 \
  --refine-checkpoint path/to/refine_net.ckpt \
  --output-dir outputs/inference
```

This writes `input.ply`, `step_4.ply` and, with `--refine-checkpoint`,
`step_4_refined.ply` (†) for every scan. `--scan` accepts KITTI `.bin`, `.npy`
or `.ply` and can be repeated; `--steps 1,2,4` runs several depths with the
same checkpoint. For SemanticKITTI scans, pass the matching `--label` file to
remove dynamic objects as in the LiDiff protocol.

## Reproducing the paper numbers

The benchmark follows the paper protocol on all 4,071 frames of
SemanticKITTI sequence 08 (it needs `map_clean.npy` from the LiDiff
preprocessing):

```bash
python run.py benchmark \
  --checkpoint checkpoints/lite.ckpt \
  --refine-checkpoint path/to/refine_net.ckpt \
  --steps 4 \
  --gpus 0,1,2,3
```

The run is resumable and writes per-frame records and `summary.md` under
`outputs/benchmark_seq08`. Use `--max-frames N` for a quick check.

By default (`--stats reference`), the per-frame normalization statistics
used by the VCLT matcher are computed, as in LiDiff's data loader, from the
full-map reference of the frame; this is the protocol behind the reported
numbers. `python run.py infer` and `--stats scan` compute them from the input
scan instead, which is the only option for new data.

## Validation during training

`python run.py eval` evaluates a training checkpoint on the cached teacher
trajectories prepared for training (sequence 08 validation frames). It is
used for checkpoint selection and requires the training artifacts.

## Checkpoint download

Download the released checkpoint (about 129 MB) from
[Google Drive](https://drive.google.com/file/d/1z7YV7Ki5eXtq2m3tVV-HCfs7FQ_ma7MU/view?usp=sharing)
and place it at `checkpoints/lite.ckpt`.

| File | MD5 |
|---|---|
| `lite.ckpt` | `0d3edad79a3388c2f96ed227072b72dc` |

It contains only the EMA weights used at inference. A full training
checkpoint can be converted the same way with
`python run.py export-checkpoint --source <training.ckpt> --output <file>`.

## Citation

```bibtex
@inproceedings{chen2027lite,
  title     = {Many Steps, One Pass: Latent Trajectory Simulation for Efficient LiDAR Scene Completion},
  author    = {Chen, Duoyou and Xu, Qianqian and Bao, Shilong and Yang, Zhiyong and Huang, Qingming},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

See `LICENSE` for the project license.
