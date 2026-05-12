"""
Configuration management utilities
"""

import yaml
import json
from typing import Dict, Any


class Config:
    """Configuration container with dot notation access."""

    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict

    def __getattr__(self, name):
        if name.startswith('_'):
            return object.__getattribute__(self, name)

        value = self._config.get(name)
        if isinstance(value, dict):
            return Config(value)
        return value

    def __getitem__(self, key):
        return self._config[key]

    def get(self, key, default=None):
        return self._config.get(key, default)

    def to_dict(self):
        return self._config

    @classmethod
    def from_yaml(cls, path: str):
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(config_dict)

    @classmethod
    def from_json(cls, path: str):
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls(config_dict)

    def save_yaml(self, path: str):
        with open(path, 'w') as f:
            yaml.dump(self._config, f, default_flow_style=False)

    def save_json(self, path: str):
        with open(path, 'w') as f:
            json.dump(self._config, f, indent=2)
