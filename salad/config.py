"""Training configuration: the YAML files in configs/ map onto TrainConfig."""

from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import yaml

from .model.head import PRESETS, SaladConfig


@dataclass(frozen=True)
class TrainConfig:
    model: str = "medium"  # a key of head.PRESETS
    head: dict = field(default_factory=dict)  # SaladConfig fields overriding the preset
    image_height: int = 256
    image_width: int = 224
    resize_mode: str = "center_crop"  # center_crop: run_vggt_mu_onnx.center_crop_resize; stretch: official SALAD
    cities: list | None = None  # GSV-Cities CSV names; None: every CSV in Dataframes/
    min_images_per_place: int = 4
    places_per_batch: int = 60
    images_per_place: int = 4
    internal_val_places: int = 1000  # held-out GSV-Cities places; 0 trains on all of them
    external_val_sets: list = field(default_factory=list)  # [{name, image_root, ground_truth_dir}]
    epochs: int = 4
    learning_rate: float = 6e-5
    weight_decay: float = 9.5e-9
    final_lr_factor: float = 0.2  # linear decay from 1 to this over all optimizer steps
    loss_alpha: float = 1.0
    loss_beta: float = 50.0
    loss_base: float = 0.0
    miner_epsilon: float = 0.1
    randaugment_ops: int = 3
    randaugment_magnitude: int = 9
    precision: str = "bf16"  # fp32, bf16 or fp16
    seed: int = 42
    encoder_micro_batch: int = 32
    val_batch_size: int = 64
    num_workers: int = 8
    pin_memory: bool = True
    log_every_steps: int = 20

    def __post_init__(self) -> None:
        if self.image_height % 16 or self.image_width % 16:
            raise ValueError("image_height and image_width must be multiples of 16")
        if self.model not in PRESETS:
            raise ValueError(f"model must be one of {list(PRESETS)}")
        if self.resize_mode not in ("center_crop", "stretch"):
            raise ValueError("resize_mode must be center_crop or stretch")
        if self.precision not in ("fp32", "bf16", "fp16"):
            raise ValueError("precision must be fp32, bf16 or fp16")
        if self.images_per_place > self.min_images_per_place:
            raise ValueError("images_per_place must not exceed min_images_per_place")
        if self.num_patches <= self.head_config.num_clusters:
            raise ValueError(f"{self.num_patches} patches, not more than {self.head_config.num_clusters} clusters")

    @property
    def head_config(self) -> SaladConfig:
        return replace(PRESETS[self.model], **self.head)

    @property
    def image_size(self) -> tuple[int, int]:
        return self.image_height, self.image_width

    @property
    def num_patches(self) -> int:
        return (self.image_height // 16) * (self.image_width // 16)


def load_config(path: Path | None, **overrides) -> TrainConfig:
    """The YAML file's values, then the overrides that are not None."""
    values = (yaml.safe_load(path.read_text()) or {}) if path else {}
    values |= {key: value for key, value in overrides.items() if value is not None}
    unknown = set(values) - {f.name for f in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    return TrainConfig(**values)
