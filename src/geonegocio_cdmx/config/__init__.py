"""Carga la configuración del proyecto desde config.yaml."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Lee el YAML y convierte las rutas en objetos Path absolutos."""
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["paths"] = {name: PROJECT_ROOT / p for name, p in config["paths"].items()}
    return config
