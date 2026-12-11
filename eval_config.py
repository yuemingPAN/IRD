"""Load complete, model-specific YAML configurations for batch evaluation."""

import math
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
MODEL_NAMES = ("ird-s", "ird-b", "ird-l", "ird-xl")
SECTIONS = {
    "model": {"name", "weights_dir"},
    "vae": {"ckpt_path"},
    "data": {"fid_stats", "prc_reference"},
    "sample": {"num_sampling_steps", "per_proc_batch_size", "cfg_scale", "temperature",
               "seed", "sampling_shards", "fid_num"},
}
PATH_FIELDS = {
    "weights_dir": ("model", "weights_dir"),
    "vae_ckpt": ("vae", "ckpt_path"),
    "fid_stats": ("data", "fid_stats"),
    "prc_reference": ("data", "prc_reference"),
    "output_dir": ("output_dir",),
}


def check_keys(value, expected, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    missing = expected - value.keys()
    unknown = value.keys() - expected
    if missing or unknown:
        raise ValueError(f"{label}: missing fields {sorted(missing, key=str)}, "
                         f"unknown fields {sorted(unknown, key=str)}")


def load_config(path, overrides=None):
    """Resolve YAML paths against the repository, and CLI paths against cwd."""
    path = Path(path)
    with path.open() as stream:
        config = yaml.safe_load(stream)
    check_keys(config, {*SECTIONS, "output_dir"}, str(path))
    for section, fields in SECTIONS.items():
        check_keys(config[section], fields, section)
    if config["model"]["name"] not in MODEL_NAMES:
        raise ValueError(f"model.name must be one of {MODEL_NAMES}")

    sample = config["sample"]
    for key in ("num_sampling_steps", "per_proc_batch_size", "sampling_shards", "fid_num"):
        if type(sample[key]) is not int or sample[key] <= 0:
            raise ValueError(f"sample.{key} must be a positive integer")
    if sample["fid_num"] % 1000:
        raise ValueError("sample.fid_num must be a positive multiple of 1000 for balanced classes")
    if type(sample["seed"]) is not int or not 0 <= sample["seed"] < 2**64:
        raise ValueError("sample.seed must be an unsigned 64-bit integer")
    # Validate even the largest derived batch seed before starting generation.
    last_batch = (sample["fid_num"] - 1) // sample["per_proc_batch_size"]
    step, shard = divmod(last_batch, sample["sampling_shards"])
    max_offset = 1009 * step + shard
    if step:
        max_offset = max(max_offset, 1009 * (step - 1) + sample["sampling_shards"] - 1)
    if sample["seed"] + max_offset >= 2**64:
        raise ValueError("sample.seed overflows unsigned 64-bit derived batch seeds")
    for key in ("cfg_scale", "temperature"):
        value = sample[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"sample.{key} must be finite and nonnegative")
        sample[key] = float(value)

    for option, keys in PATH_FIELDS.items():
        parent = config if len(keys) == 1 else config[keys[0]]
        key = keys[-1]
        value = parent[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{'.'.join(keys)} must be a nonempty path string")
        override = (overrides or {}).get(option)
        if override is not None:
            parent[key] = str(Path(override).expanduser().resolve())
        else:
            parent[key] = str((ROOT / Path(value).expanduser()).resolve())
    return config


def load_configs(model=None, config_path=None, overrides=None):
    if config_path is not None:
        config = load_config(config_path, overrides)
        if model is not None and model != config["model"]["name"]:
            raise ValueError("--model must match model.name in --config")
        return [config]
    names = MODEL_NAMES if model in (None, "all") else (model,)
    if any(name not in MODEL_NAMES for name in names):
        raise ValueError(f"--model must be one of {(*MODEL_NAMES, 'all')}")
    configs = []
    for name in names:
        config = load_config(ROOT / "configs" / "ird" / name / "inference.yaml", overrides)
        if config["model"]["name"] != name:
            raise ValueError(f"Default config for {name} has a different model.name")
        configs.append(config)
    return configs


def write_config(path, config):
    """Save the resolved configuration beside its sampling manifest."""
    path = Path(path)
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(config, sort_keys=False))
    tmp.replace(path)
