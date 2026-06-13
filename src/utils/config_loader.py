"""
配置加载器: 统一加载和管理YAML配置文件
支持默认配置、实验配置的合并与覆盖
"""
import os
import yaml
from typing import Any, Dict, Optional


class ConfigLoader:
    """配置加载器, 支持多配置文件合并"""

    def __init__(self, config_path: str):
        self.config_path = config_path
        self.config: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

    def get(self, key: str, default: Any = None) -> Any:
        """支持点号分隔的嵌套key获取, 如 'model.name_or_path'"""
        keys = key.split(".")
        value = self.config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            if value is None:
                return default
        return value

    def set(self, key: str, value: Any) -> None:
        """支持点号分隔的嵌套key设置"""
        keys = key.split(".")
        d = self.config
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value

    def merge(self, override: Dict[str, Any]) -> None:
        """深度合并覆盖配置"""
        self._deep_merge(self.config, override)

    @staticmethod
    def _deep_merge(base: Dict, override: Dict) -> None:
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                ConfigLoader._deep_merge(base[key], value)
            else:
                base[key] = value

    def merge_from_yaml(self, override_path: str) -> None:
        with open(override_path, "r", encoding="utf-8") as f:
            override = yaml.safe_load(f)
        self.merge(override)

    def save(self, save_path: str) -> None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            yaml.dump(self.config, f, allow_unicode=True, default_flow_style=False)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.config)

    def __repr__(self) -> str:
        return f"ConfigLoader(path={self.config_path})"


def load_config(base_path: str = "./configs/default_config.yaml",
                override_path: Optional[str] = None) -> ConfigLoader:
    """便捷加载函数: 加载基础配置, 可选覆盖"""
    cfg = ConfigLoader(base_path)
    if override_path and os.path.exists(override_path):
        cfg.merge_from_yaml(override_path)
    return cfg