import yaml
from pathlib import Path

def load_config(path: str = "config/params.yaml") -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p.resolve()}")
    with open(p) as f:
        config = yaml.safe_load(f)
    _validate(config)
    return config

def _validate(config: dict) -> None:
    required = ["motion", "sensor", "ekf", "data_association", "dataset", "output"]
    missing  = [k for k in required if k not in config]
    if missing:
        raise KeyError(f"Config missing sections: {missing}")
    assert config["sensor"]["range_noise_std"] > 0
    assert config["sensor"]["bearing_noise_std"] > 0
    assert config["ekf"]["init_landmark_cov"] > 0