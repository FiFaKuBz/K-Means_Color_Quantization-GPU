#!/usr/bin/env python3
"""Unpack the results that the notebook's last cell printed into its output.

  python3 scripts/extract_results.py kmeans_quantization.ipynb [--out .]

Save the notebook in your editor first, so the outputs from the remote (Colab)
run are written into the local .ipynb file. Files are extracted to <out>/results/.
"""
import argparse
import base64
import io
import json
import logging
import sys
import tarfile
from pathlib import Path

log = logging.getLogger("extract")
BEGIN, END = "=====KMEANS-RESULTS-BEGIN=====", "=====KMEANS-RESULTS-END====="


def output_text(out) -> str:
    if out.get("output_type") == "stream":
        t = out.get("text", "")
    else:
        t = out.get("data", {}).get("text/plain", "")
    return "".join(t) if isinstance(t, list) else t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("notebook", type=Path)
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(message)s", datefmt="%H:%M:%S")

    log.info("step 1: reading %s", args.notebook)
    nb = json.loads(args.notebook.read_text())
    payload = None
    for cell in nb.get("cells", []):
        text = "".join(output_text(o) for o in cell.get("outputs", []))
        if BEGIN in text and END in text:  # keep the last one if the cell ran more than once
            payload = text.rsplit(BEGIN, 1)[1].split(END, 1)[0]
    if payload is None:
        log.error("no results found. Run the last notebook cell ('Send results back'), save the notebook, retry.")
        return 1

    data = base64.b64decode("".join(payload.split()))
    log.info("step 2: decoded %.2f MB archive", len(data) / 2**20)
    args.out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            if m.name.startswith("/") or ".." in Path(m.name).parts:
                log.error("refusing unsafe path in archive: %s", m.name)
                return 1
        try:
            tar.extractall(args.out, filter="data")
        except TypeError:  # Python < 3.12
            tar.extractall(args.out)
    for m in members:
        log.info("        %s", m.name)
    log.info("step 3: extracted %d files into %s", len(members), (args.out / "results").resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
