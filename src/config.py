import dataclasses
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclasses.dataclass
class DataConfig:
    root: str = "data/processed"
    batch_size: int = 64
    num_workers: int = 2
    image_size: int = 32


@dataclasses.dataclass
class TrainingConfig:
    epochs: int = 20
    lr: float = 2e-4
    log_dir: str = "runs"
    checkpoint_dir: str = "artifacts"


@dataclasses.dataclass
class ModelConfig:
    latent_dim: int = 128
    base_channels: int = 32


@dataclasses.dataclass
class ExperimentConfig:
    seed: int = 42
    device: str = "auto"
    data: DataConfig = dataclasses.field(default_factory=DataConfig)
    training: TrainingConfig = dataclasses.field(default_factory=TrainingConfig)
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig)


def _update_dataclass(dc: Any, values: Dict[str, Any]) -> None:
    for key, value in values.items():
        if hasattr(dc, key):
            current = getattr(dc, key)
            if dataclasses.is_dataclass(current):
                _update_dataclass(current, value)
            else:
                setattr(dc, key, value)


def load_config(path: Optional[str]) -> ExperimentConfig:
    config = ExperimentConfig()
    if not path:
        return config
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a mapping")
    _update_dataclass(config, data)
    return config
