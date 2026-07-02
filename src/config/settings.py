"""
Configuration module using dataclasses.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PathConfig:
    """Configuration for project paths."""

    base_dir: Path = Path(__file__).parent.parent.parent
    data_dir: Path = base_dir / "data"
    raw_data: Path = data_dir / "raw"
    processed_data: Path = data_dir / "processed"
    interim_data: Path = data_dir / "interim"
    models_dir: Path = base_dir / "models"
    outputs_dir: Path = base_dir / "outputs"
    figures_dir: Path = outputs_dir / "figures"
    reports_dir: Path = outputs_dir / "reports"


@dataclass
class ProjectConfig:
    """Main project configuration."""

    paths: PathConfig = field(default_factory=PathConfig)
    log_level: str = "INFO"


# Global configuration instance
config = ProjectConfig()
