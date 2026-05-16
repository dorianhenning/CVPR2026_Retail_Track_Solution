# VAND 4.0 Retail Track Solution

This repository contains a self-contained Regular-setting solution for the
VAND 4.0 Retail Track on Kaputt/Kaputt2. The model predicts an image-level
defect probability for each `capture_id`.

The code follows the official retail code-template layout:

- `src/retail/model.py`: DINOv2 retail classifier.
- `src/retail/train.py`: two-stage training entrypoint.
- `src/retail/test.py`: inference entrypoint that writes `predictions.csv`.
- `src/retail/submit.py`: CSV validation and zip packaging helper.
- `src/retail/configs/`: default teacher and student configs.

## Method

Training runs in two stages:

1. Train the teacher with
   `src/retail/configs/teacher_dinov2_vitb14_reg4_retail_lowlr_364_ema.yaml`.
2. Train the student with
   `src/retail/configs/student_dinov2_vits14_reg4_retail_lowlr_364_ema_distill.yaml`.

The student is a DINOv2 ViT-S/14 model distilled online from the ViT-B/14
teacher. Inference uses the student EMA checkpoint and fuses three prediction
branches from the model outputs: any-defect, defect-type noisy-or, and
severity-derived any-defect probability.

## Repository Setup

Install with `uv`:

```bash
uv sync
```

Or install with pip:

```bash
python -m pip install -e .
```

The default configs expect the dataset under:

```text
/root/autodl-tmp/Dataset
```

Current training data layout:

```text
/root/autodl-tmp/Dataset/
├── query-train.parquet
├── query-validation.parquet
├── query-test.parquet
├── reference-train.parquet
├── reference-validation.parquet
├── reference-test.parquet
└── data/
    ├── train/
    │   └── query-data/
    │       └── image/
    │           └── <capture_id>.jpg
    ├── validation/
    │   └── query-data/
    │       └── image/
    │           └── <capture_id>.jpg
    └── test/
        └── query-data/
            └── image/
                └── <capture_id>.jpg
```

Current Kaputt2 test data layout used for submission inference:

```text
/root/autodl-tmp/Dataset/Kaputt2/
├── query-test.csv
├── query-test.parquet
├── reference-test.parquet
└── data/
    └── test/
        └── query-data/
            └── image/
                └── <capture_id>.jpg
```

The parquet files store image paths relative to the selected dataset root. Use
`data.root=/root/autodl-tmp/Dataset` for training and
`data.root=/root/autodl-tmp/Dataset/Kaputt2` for final test inference.

## Pretrained Backbones

Download the DINOv2 register-token pretrained checkpoints:

```bash
wget -O /root/autodl-tmp/code/VAND/dinov2_vitb14_reg4_pretrain.pth \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth

wget -O /root/autodl-tmp/code/VAND/dinov2_vits14_reg4_pretrain.pth \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth
```

The default configs point to these absolute paths:

```text
/root/autodl-tmp/code/VAND/dinov2_vitb14_reg4_pretrain.pth
/root/autodl-tmp/code/VAND/dinov2_vits14_reg4_pretrain.pth
```

If the repository is moved to another machine, update the `model.choices.*.checkpoint`
fields in `src/retail/configs/*.yaml`, or pass an override from the command line.

## Training

Run the complete teacher-then-student pipeline:

```bash
uv run train-retail
```

Equivalent pip/Python entrypoint:

```bash
python -m retail.train
```

Common overrides:

```bash
# Change dataset root for both stages.
uv run train-retail --set data.root=/path/to/Kaputt

# Train only the student, reusing an existing teacher checkpoint directory.
uv run train-retail --skip-teacher \
  --set data.root=/path/to/Kaputt \
  --student-set train.distillation.checkpoint=outputs/dinov2_vitb14_reg4_retail_lowlr_364_ema

# Use fewer workers on a small machine.
uv run train-retail --set data.num_workers=4
```

Expected training outputs:

```text
outputs/dinov2_vitb14_reg4_retail_lowlr_364_ema/best_ema.pt
outputs/dinov2_vits14_reg4_retail_lowlr_364_ema_distill/best_ema.pt
```

## Inference

Generate the prediction CSV from the distilled student checkpoint:

```bash
uv run test-retail \
  --set data.root=/root/autodl-tmp/Dataset/Kaputt2 infer.batch_size=64
```

Equivalent pip/Python entrypoint:

```bash
python -m retail.test --set data.root=/root/autodl-tmp/Dataset/Kaputt2 infer.batch_size=64
```

Inference does not use `torch.compile` by default. To enable compile-based
acceleration for repeated forward passes, add `--compile`. The first batches may
be slower because PyTorch compiles the graph:

```bash
uv run test-retail --compile \
  --set data.root=/root/autodl-tmp/Dataset/Kaputt2 infer.batch_size=64

python -m retail.test --compile \
  --set data.root=/root/autodl-tmp/Dataset/Kaputt2 infer.batch_size=64
```

By default, inference reads:

```text
outputs/dinov2_vits14_reg4_retail_lowlr_364_ema_distill/best_ema.pt
```

and writes:

```text
predictions.csv
```

Use a custom checkpoint or output file:

```bash
uv run test-retail \
  --checkpoint /path/to/best_ema.pt \
  --output predictions_teamname.csv \
  --set data.root=/path/to/Kaputt2 infer.batch_size=16
```

## Packaging

The technical guidelines require a CSV with two columns, `capture_id,pred`, and
the Codabench upload should be a zipped CSV.

Package a generated CSV:

```bash
uv run submit-retail package predictions_teamname.csv
```

Validate the zip against the Kaputt2 test parquet:

```bash
uv run submit-retail validate predictions_teamname.zip \
  --ground-truth /path/to/Kaputt2/query-test.parquet
```

## Checkpoints

Trained checkpoints are provided for quick testing:

| Model | Download | Save as |
| --- | --- | --- |
| Teacher DINOv2 ViT-B/14 EMA | [Google Drive](https://drive.google.com/file/d/1wvRr0I_uTjrfjL4-m1oXqr1CgAZFXRso/view?usp=sharing) | `outputs/dinov2_vitb14_reg4_retail_lowlr_364_ema/best_ema.pt` |
| Student DINOv2 ViT-S/14 distill EMA | [Google Drive](https://drive.google.com/file/d/1oPeM9tMIR44cqIgOkCwcjpzzs4bsnfUG/view?usp=sharing) | `outputs/dinov2_vits14_reg4_retail_lowlr_364_ema_distill/best_ema.pt` |

Create the expected directories before placing the files:

```bash
mkdir -p outputs/dinov2_vitb14_reg4_retail_lowlr_364_ema
mkdir -p outputs/dinov2_vits14_reg4_retail_lowlr_364_ema_distill
```

The minimum checkpoint needed for inference is:

```text
outputs/dinov2_vits14_reg4_retail_lowlr_364_ema_distill/best_ema.pt
```

For full training reproducibility, also provide:

```text
outputs/dinov2_vitb14_reg4_retail_lowlr_364_ema/best_ema.pt
```

## License

This repository is released for non-commercial use under the PolyForm
Noncommercial License 1.0.0. Portions derived from the official VAND 4.0 code
template retain their original Apache-2.0 notices. See `LICENSE` and `NOTICE`.
