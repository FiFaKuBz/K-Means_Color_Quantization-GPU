#!/usr/bin/env python3
"""Prepare PPM test images at the benchmark sizes.

  # Everything config.toml asks for (photos in img/, and/or synthetic):
  python3 scripts/prepare_inputs.py --config config.toml

  # One photo, or synthetic images, without a config:
  python3 scripts/prepare_inputs.py --source my_photo.jpg --sizes 512 1024 2048 4096
  python3 scripts/prepare_inputs.py --synthetic --sizes 512 1024 2048 4096

Each image is resized to every size (keeping its aspect ratio with about size*size
pixels, or center-cropped to an exact square with --crop / crop = true), written as
data/<name>_<size>.ppm (binary P6, what build/kmeans_quant reads). A manifest
data/inputs.json lists {name: {size: path}} for the notebook and benchmark script.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_config import find_images, load_config, safe_name  # noqa: E402

log = logging.getLogger("prepare")


def center_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def synthetic(size: int, seed: int = 7) -> Image.Image:
    """Soft color blobs over a gradient plus mild noise (same output for the same seed/size)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = np.stack([60 + 120 * x, 60 + 120 * y, 180 - 100 * x * y], axis=-1)
    for _ in range(12):
        cx, cy, r = rng.random(), rng.random(), 0.08 + 0.2 * rng.random()
        color = rng.random(3) * 255
        w = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / r**2)[..., None]
        img = img * (1 - w) + color * w
    img += rng.uniform(-8, 8, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def target_size(base: Image.Image, s: int):
    """Same aspect ratio as `base`, about s*s pixels in total."""
    aspect = base.width / base.height
    return max(1, round(s * aspect ** 0.5)), max(1, round(s / aspect ** 0.5))


def write_sizes(name, base, sizes, out: Path) -> dict:
    """base=None means synthetic (always square). Returns {size: path}."""
    paths = {}
    if base is not None and base.width * base.height < max(sizes) ** 2:
        log.warning("        %s has only %dx%d pixels; larger sizes are upscaled", name, *base.size)
    for s in sizes:
        if base is None:
            img = synthetic(s)
        else:
            img = base.resize(target_size(base, s), Image.LANCZOS)
        path = out / f"{name}_{s}.ppm"
        img.save(path, format="PPM")
        paths[s] = str(path)
        log.info("        wrote %s (%dx%d = %.2f M pixels, %.1f MB)", path, img.width, img.height,
                 img.width * img.height / 1e6, path.stat().st_size / 2**20)
    return paths


def load_photo(path: Path, crop: bool) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if crop:
        log.info("        %s: %dx%d -> center-crop to %d^2", path, *img.size, min(img.size))
        return center_square(img)
    log.info("        %s: %dx%d, keeping the whole image and its aspect ratio", path, *img.size)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=Path, help="use config.toml ([input] section)")
    src.add_argument("--source", type=Path, help="one photo to crop/resize (any format Pillow reads)")
    src.add_argument("--synthetic", action="store_true", help="generate synthetic images")
    ap.add_argument("--sizes", type=int, nargs="+", help="sizes (default: config or 512 1024 2048 4096)")
    ap.add_argument("--name", help="output name prefix for --source/--synthetic")
    ap.add_argument("--crop", action="store_true", help="center-crop photos to a square (default: keep aspect)")
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(message)s", datefmt="%H:%M:%S")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}

    if args.config:
        cfg = load_config(args.config)
        sizes = args.sizes or cfg["input"]["sizes"]
        mode = cfg["input"]["source"]
        crop = args.crop or bool(cfg["input"]["crop"])
        photos = find_images(cfg) if mode in ("images", "both") else []
        log.info("step 1: source=%s, %d photo(s) in %s/, sizes=%s", mode, len(photos), cfg["input"]["image_dir"], sizes)
        if mode == "images" and not photos:
            log.warning("        no images found in %s/ - falling back to synthetic images", cfg["input"]["image_dir"])
            mode = "synthetic"
        log.info("step 2: writing images to %s/", args.out)
        used = set()
        for p in photos:
            name = safe_name(p.stem)
            while name in used:  # e.g. cat.jpg and cat.png
                name += "_x"
            used.add(name)
            manifest[name] = write_sizes(name, load_photo(p, crop), sizes, args.out)
        if mode in ("synthetic", "both"):
            log.info("        generating synthetic images")
            manifest["synthetic"] = write_sizes("synthetic", None, sizes, args.out)
    else:
        sizes = args.sizes or [512, 1024, 2048, 4096]
        name = safe_name(args.name or (args.source.stem if args.source else "synthetic"))
        log.info("step 1: %s", f"loading {args.source}" if args.source else "generating synthetic images")
        base = load_photo(args.source, args.crop) if args.source else None
        log.info("step 2: writing %d sizes to %s/", len(sizes), args.out)
        manifest[name] = write_sizes(name, base, sizes, args.out)

    mpath = args.out / "inputs.json"
    mpath.write_text(json.dumps(manifest, indent=2))
    log.info("step 3: manifest %s lists %d image set(s): %s", mpath, len(manifest), list(manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
