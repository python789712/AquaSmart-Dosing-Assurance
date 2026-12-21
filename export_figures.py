"""Export the nine figures supplied with this release. Requires PyMuPDF and Pillow."""
import argparse
import csv
import hashlib
import shutil
from pathlib import Path

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parent
ART = ROOT / "figures"


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out", type=Path, default=ROOT / "results" / "figures")
    args = arg.parse_args()
    if args.out.resolve() == ART.resolve():
        raise SystemExit("Choose a separate output directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    with (ART / "crop_index.csv").open(encoding="utf-8") as f:
        for item in csv.DictReader(f):
            src = ART / item["source"]
            if hashlib.sha256(src.read_bytes()).hexdigest() != item["source_sha256"]:
                raise ValueError(f"Unexpected input: {src.name}")
            target = args.out / item["file"]
            if src.suffix == ".pdf":
                with pymupdf.open(src) as doc:
                    assert len(doc) == 1
                    page = doc[0]
                    scale = 1904 / page.rect.width
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), annots=False)
                    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    image.save(target, dpi=(288,288))
            else:
                shutil.copyfile(src, target)
            print(target.name)


if __name__ == "__main__":
    main()
