"""Every YAML config shipped in the repo must load into its Pydantic model."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from article_tagging.configs.models import (
    DatasetConfig,
    EvalConfig,
    ServingConfig,
    SiteConfig,
    TrainingConfig,
    load_config,
)

CONFIGS = Path(__file__).resolve().parent.parent / "configs"

CASES = [
    *[(p, TrainingConfig) for p in sorted(CONFIGS.glob("training_*.yaml"))],
    *[(p, ServingConfig) for p in sorted(CONFIGS.glob("serving_*.yaml"))],
    *[(p, EvalConfig) for p in sorted(CONFIGS.glob("eval_*.yaml"))],
    *[(p, DatasetConfig) for p in sorted(CONFIGS.glob("dataset_*.yaml"))],
    (CONFIGS / "sites" / "books_toscrape.yaml", SiteConfig),
]


@pytest.mark.parametrize(("path", "model_cls"), CASES, ids=lambda x: getattr(x, "name", ""))
def test_repo_config_loads(path, model_cls):
    assert isinstance(load_config(path, model_cls), model_cls)


def test_configs_are_frozen():
    config = load_config(CONFIGS / "training_fashion.yaml", TrainingConfig)
    with pytest.raises(ValidationError):
        config.epochs = 1
