#!/usr/bin/env python3
"""Watch a scanner output folder for tightly cropped Pokémon card fronts.

From the repository root, run:
    python examples/scanning_folder_watcher/example_scanning_folder_watcher.py scans --csv cards.csv

For a Ricoh fi-8170, start with 300 dpi simplex color, auto-crop and deskew.
Save one JPEG or PNG per front directly into scans/. See the adjacent README for
PaperStream Capture job settings and the Windows command to start a batch.

Use unique filenames across batches. Stop with Ctrl+C and restart with the
same folder and CSV to resume. Add --once to process a completed batch.
"""

import argparse
import csv
import time
from pathlib import Path

from PIL import Image, ImageOps

import collector_vision as cvg

FIELDS = [
    "filename",
    "status",
    "tcgplayer_id",
    "name",
    "set",
    "collector_number",
    "rarity",
    "score",
    "runner_up_id",
    "runner_up_score",
    "error",
]


def identify(path, catalog):
    # The scanner's auto-crop replaces corner detection and dewarping.
    with Image.open(path) as image:
        crop = ImageOps.exif_transpose(image).convert("RGB")
    if crop.width > crop.height:
        crop = crop.transpose(Image.Transpose.ROTATE_90)

    # Cards can enter the feeder in either direction.
    embeddings = catalog.embedder.embed([crop, cvg.rotate_card_180(crop)])
    results = [catalog.search_records(emb, top_k=2) for emb in embeddings]
    best, second = max(results, key=lambda hits: hits[0]["score"])
    metadata = best.get("metadata") or {}
    return {
        "status": "candidate",
        "tcgplayer_id": best["card_id"],
        "name": best["name"],
        "set": metadata.get("set"),
        "collector_number": metadata.get("collector_number"),
        "rarity": metadata.get("rarity"),
        "score": f"{best['score']:.4f}",
        "runner_up_id": second["card_id"],
        "runner_up_score": f"{second['score']:.4f}",
    }


def watch(folder, output, catalog, once=False):
    folder.mkdir(parents=True, exist_ok=True)
    with output.open("a+", newline="", encoding="utf-8") as stream:
        stream.seek(0)
        reader = csv.DictReader(stream)
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if reader.fieldnames is None:
            writer.writeheader()
            stream.flush()
        elif reader.fieldnames != FIELDS:
            raise SystemExit(f"Unexpected header in {output}. Choose a different CSV.")
        # Track scans by filename so multiple copies of one card all count.
        done = {row["filename"] for row in reader}
        stream.seek(0, 2)
        pending = {}
        print(f"Watching {folder.resolve()} -> {output.resolve()}", flush=True)
        while True:
            for path in sorted(folder.iterdir()):
                if path.name in done or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                # Wait for size and modification time to settle before decoding.
                signature = (stat.st_size, stat.st_mtime_ns)
                if not once and pending.get(path) != signature:
                    pending[path] = signature
                    continue
                try:
                    row = identify(path, catalog)
                except Exception as exc:
                    # Keep the batch moving and make failed scans visible in the CSV.
                    row = {"status": "error", "error": str(exc)}
                writer.writerow({"filename": path.name, **row})
                stream.flush()
                done.add(path.name)
                pending.pop(path, None)
                print(
                    path.name, row.get("name") or row.get("error"), row.get("score", ""), flush=True
                )
            if once:
                return
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--csv", type=Path, default=Path("cards.csv"))
    parser.add_argument("--once", action="store_true", help="Read a finished batch and exit")
    args = parser.parse_args()
    catalog = cvg.Catalog.load("pokemon")
    watch(args.folder, args.csv, catalog, args.once)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
