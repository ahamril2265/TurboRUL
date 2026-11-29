import pytest
from pydantic import ValidationError

from turborul.config import Config, load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg.rul_cap == 125
    assert cfg.window_size == 30
    assert cfg.random_seed == 42
    assert cfg.val_fraction == 0.2


def test_invalid_val_fraction_rejected():
    with pytest.raises(ValidationError):
        Config(val_fraction=1.5)
