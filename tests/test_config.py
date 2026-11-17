from geonegocio_cdmx.config import load_config


def test_load_config():
    config = load_config()
    assert isinstance(config["seed"], int)
    for path in config["paths"].values():
        assert path.is_absolute()
        assert path.is_dir()
