"""Retrieve the listed video files and verify their sizes and SHA-256 checksums."""

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


RADIUS = Path(__file__).resolve().parent / "data" / "radius"


def verified(path, record):
    if not path.is_file() or path.stat().st_size != record["size_bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"]


def fetch(record, check_only):
    name = record["name"]
    if Path(name).name != name or not name.lower().endswith(".mp4"):
        raise ValueError(f"Invalid video filename: {name}")
    target = RADIUS / name
    if verified(target, record):
        return f"Verified {name}"
    if check_only:
        raise ValueError(f"Missing video or checksum mismatch: {name}")

    request = Request(record["download_url"], headers={"User-Agent": "film-adhesion-data"})
    partial = None
    try:
        with urlopen(request, timeout=120) as source:
            with tempfile.NamedTemporaryFile(dir=RADIUS, suffix=".download", delete=False) as sink:
                partial = Path(sink.name)
                while block := source.read(1024 * 1024):
                    sink.write(block)
        if not verified(partial, record):
            raise ValueError(f"Video checksum mismatch: {name}")
        partial.replace(target)
    except URLError as error:
        raise RuntimeError(f"Could not download {name} from the video release: {error}") from error
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    return f"Downloaded and verified {name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify all local files without downloading.")
    parser.add_argument("--jobs", type=int, default=3, help="Maximum number of concurrent file checks or downloads.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    records = json.loads((RADIUS / "video_manifest.json").read_text(encoding="utf-8"))["videos"]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for status in pool.map(lambda record: fetch(record, args.check_only), records):
            print(status, flush=True)


if __name__ == "__main__":
    main()
