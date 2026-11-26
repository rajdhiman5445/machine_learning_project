"""Configuration loading and project paths."""

import os
from dataclasses import dataclass

import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "configs", "experiment.yaml")


def load_config(path=DEFAULT_CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class Paths:
    """Filesystem layout. Data and outputs live outside version control."""

    data_dir: str
    output_dir: str

    @property
    def esc50_dir(self):
        return os.path.join(self.data_dir, "ESC-50")

    @property
    def esc50_audio_dir(self):
        return os.path.join(self.esc50_dir, "audio")

    @property
    def esc50_meta(self):
        return os.path.join(self.esc50_dir, "meta", "esc50.csv")

    @property
    def demand_dir(self):
        return os.path.join(self.data_dir, "DEMAND")

    @property
    def demand_extracted_dir(self):
        return os.path.join(self.demand_dir, "extracted")

    @property
    def checkpoint_dir(self):
        return os.path.join(self.output_dir, "checkpoints")

    @property
    def figure_dir(self):
        return os.path.join(self.output_dir, "figures")

    @property
    def cache_dir(self):
        return os.path.join(self.output_dir, "cache")

    def make_dirs(self):
        for d in (self.output_dir, self.checkpoint_dir, self.figure_dir, self.cache_dir):
            os.makedirs(d, exist_ok=True)


def default_paths(data_dir=None, output_dir=None):
    return Paths(
        data_dir=data_dir or os.path.join(REPO_ROOT, "data"),
        output_dir=output_dir or os.path.join(REPO_ROOT, "outputs"),
    )
