"""Load config.toml (with defaults) and find the input images it points to."""
import copy
import logging
import re
import tomllib
from pathlib import Path

log = logging.getLogger("config")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".ppm"}

DEFAULTS = {
    "input": {"image_dir": "img", "images": [], "source": "images", "crop": False,
              "sizes": [512, 1024, 2048, 4096]},
    "demo": {"image": "", "size": 1024, "k": 8},
    "benchmark": {"ks": [4, 8, 16, 32], "iters": 20, "runs": 5, "warmup": 1, "block": 256, "impl": "all",
                  "block_sizes": [64, 128, 256, 512, 1024]},
    "verify": {"min_label_match_pct": 99.9, "max_centroid_diff": 1.0},
    "profile": {"enabled": True, "size": 4096, "k": 8},
    "export": {"max_file_mb": 15},
}


def load_config(path="config.toml") -> dict:
    """Defaults overlaid with whatever config.toml sets. A missing file means all defaults."""
    cfg = copy.deepcopy(DEFAULTS)
    p = Path(path)
    if p.exists():
        with open(p, "rb") as f:
            user = tomllib.load(f)
        for section, values in user.items():
            if section not in cfg:
                log.warning("unknown section [%s] in %s ignored", section, p)
                continue
            for key, val in values.items():
                if key not in cfg[section]:
                    log.warning("unknown key %s.%s in %s ignored", section, key, p)
                    continue
                cfg[section][key] = val
        log.info("loaded %s", p)
    else:
        log.info("%s not found, using defaults", p)
    if cfg["input"]["source"] not in ("images", "synthetic", "both"):
        raise ValueError(f"input.source must be images, synthetic or both, not {cfg['input']['source']!r}")
    return cfg


def safe_name(stem: str) -> str:
    """File stem usable in file names and shell commands (no spaces or odd characters)."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "image"


def find_images(cfg: dict, root=".") -> list:
    """Image files selected by input.image_dir and input.images."""
    folder = Path(root) / cfg["input"]["image_dir"]
    wanted = cfg["input"]["images"]
    if wanted:
        files = [folder / name for name in wanted]
        missing = [str(f) for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"images listed in config not found: {missing}")
        return files
    if not folder.is_dir():
        return []
    return sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
