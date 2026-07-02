"""
Tests for configuration settings.
"""

from pathlib import Path

from src.config.settings import config


def test_path_config():
    """Test that paths are resolved correctly."""
    assert isinstance(config.paths.base_dir, Path)
    assert config.paths.data_dir == config.paths.base_dir / "data"
