# LoRA fine-tuning of the VGGT-μ pose heads

Adapts VGGT-μ ([paper](https://arxiv.org/abs/2611.36151), [code](https://github.com/davnords/vggt-mu)) to converted
COLMAP scenes ([dataset_create](../dataset_create/README.md)) by training LoRA adapters on two heads:

| Part | Parameters | Here |
| --- | ---: | --- |
| Encoder, looped trunk, conditioner (the image features) | 90 M | frozen |
| `camera_head`: per-frame camera feature and focal lengths | 28.7 M | LoRA on every linear layer |
| `rel_head`: relative poses, information matrices, confidences | 1.8 M | LoRA on every linear layer |
| `scale_head`: metric scale | 0.4 M | frozen |

Trainable: 0.23 / 0.45 / 0.89 / 1.76 M parameters at rank 4 / 8 / 16 / 32.

## Running

```bash
pip install -r requirement.txt -r artifacts/vggt_mu_finetune_requirements.txt
git clone https://github.com/davnords/vggt-mu && git -C vggt-mu checkout 2d751cf && export PYTHONPATH=$PWD/vggt-mu/src

# Two datasets from different scenes; they hold metadata only, so a second one costs nothing.
python vggt_mu_finetune/dataset_create/convert_colmap_to_vggtmu.py --input <training scenes> --output /data/train
python vggt_mu_finetune/dataset_create/convert_colmap_to_vggtmu.py --input <held-out scenes> --output /data/validation

export DATA_ROOT=/data/train VALIDATION_ROOT=/data/validation METRIC_POSES=True
bash vggt_mu_finetune/head_lora/sweep.sh                                                  # rank 8, 3 learning rates
RANKS="4 16 32" LEARNING_RATES="<promising>" bash vggt_mu_finetune/head_lora/sweep.sh     # then the other ranks
```

- `GPUS` (default all) and `OUT_DIR` (default `output/vggt_mu_head_lora`) are environment variables too. Arguments go
  to `train.py`, e.g. `--num-steps 5000`; `python vggt_mu_finetune/head_lora/train.py --help` lists them.
- An interrupted run resumes from its `last.pt`: rerun the same command. Only `--data.num-workers` may differ.
- The logged s/step includes the wait for data. If the GPUs sit idle, raise `--data.num-workers` (8 per GPU): each step
  decodes 96 full-size images per GPU.
- Keep the sessions of the [localization benchmark](../../docs/localization_benchmark_dataset.md#keep-it-out-of-training)
  out of both datasets.
- Validation scenes need at least 10 connected images.

Each run writes `config.json`, `validation.csv` (row 0 is the pretrained model), `last.pt` and `vggtmu.pt`: plain
VGGT-μ weights, adapters merged in, of the best validation AUC@3. Load them with `VGGTMu.from_pretrained(path)`.
`compare_runs.py` tabulates the runs; `sweep.sh` calls it at the end.

`validation.csv`: AUC@3/5/30 of the relative poses after pose averaging (10-frame sequences, no conditioning, as in the
paper's Tab. 2), the pose loss, and `scale_error`, the median |log| ratio of the predicted metric scale to the ground
truth (`--metric-poses True`) or to the pretrained prediction (`False`).

## Metric scale

`scale_head` reads the feature that `camera_head` outputs, so training the camera head moves the scale although
`scale_head` is frozen. Upstream's loader marks no sequence as metric, which leaves the scale unsupervised.
`--metric-poses True` marks the single-scene sequences as metric, which turns on upstream's scale loss and scale
conditioning; use it only if the COLMAP models are in metres. With `False`, watch `scale_error`.

## Training settings

As in vggt-mu's `train.py`: data loader and augmentation, pose, information matrix, confidence, focal and scale losses
with their weights, conditioning, 8-16 loop steps, AdamW without weight decay, cosine schedule to 0, gradient clipping
at 1, EMA 0.999, 96 frames per GPU.

Left out: the feature distillation from VGGT-Ω. It only reaches the trunk, so with a frozen trunk its gradient is zero;
the teacher is not needed. `--loss.feature-weight` has no effect.

Changed for LoRA:

| Setting | vggt-mu | Here | Why |
| --- | --- | --- | --- |
| Peak learning rate | 2e-4 | 3e-4, swept over 1e-4 / 3e-4 / 1e-3 | Range of the papers below |
| Steps | 1 M | 20 k | Our choice: adapting trained heads, not training from scratch |
| Alpha | - | 8 at every rank | Scaled by alpha / rank, the best learning rate hardly depends on the rank |
| Layers | - | Attention and MLP | Attention alone underperforms in LoRA Without Regret |

[Fin3R](https://arxiv.org/abs/2511.22429) (VGGT) uses rank 8, alpha 8 and 1e-4;
[LoRA3D](https://arxiv.org/abs/2412.07746) (DUSt3R) rank 16 on attention only and 1e-3.
[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (language models) finds LoRA's best rate about 10x that of
full fine-tuning; it and [Chen et al.](https://arxiv.org/abs/2602.06204) are the sources for the alpha row.

A is initialized as in PEFT and B to 0, so step 0 is the pretrained model. The rank is capped at a layer's output count,
which only affects the last layers of the heads.

**Expect limited gains from the heads alone.** In the ablation of [AdaFF-SLAM](https://arxiv.org/abs/2612.41073) (online
LoRA on VGGT, Tab. VI), adapting the camera head made the reconstruction worse than the pretrained model (Chamfer 6.76
vs 6.21 cm), while adapting the aggregator improved it (3.60 cm). If AUC barely moves in the rank 8 stage, higher ranks
are unlikely to help; adapt the trunk instead, which needs the distillation loss back.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q vggt_mu_finetune/head_lora/tests
```

CPU, randomly initialized model. They cover the adapters, loss, validation, checkpoints and merging, not the training
loop of `train.py` (CUDA only).
