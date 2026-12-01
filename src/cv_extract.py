"""Pull files out of the Common Voice English .tar.gz without unpacking all of it.

The archive (~95 GB, ~2.6 M mp3s) is read once, start to finish, per pass:

  meta pass:  every .tsv and the README datasheet  -> <out>/meta/
  clips pass: only the clips named in a list file  -> <out>/clips/

Reading to the end also checks the gzip CRC, so a finished meta pass means the
download is intact. Members are extracted with tarfile's 'data' filter (no
absolute paths, no '..', no links), into a fresh folder.

Examples:
  python src/cv_extract.py meta  --archive D:/commonvoice/<file>.tar.gz --out data/cv
  python src/cv_extract.py clips --archive D:/commonvoice/<file>.tar.gz --out data/cv --list data/cv/clips.txt
"""

import argparse
import tarfile
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["meta", "clips"])
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", default="data/cv")
    ap.add_argument("--list", help="clips pass: text file with one clip file name (e.g. common_voice_en_123.mp3) per line")
    args = ap.parse_args()

    out = Path(args.out) / ("meta" if args.mode == "meta" else "clips")
    out.mkdir(parents=True, exist_ok=True)
    wanted = None
    if args.mode == "clips":
        wanted = {l.strip() for l in Path(args.list).read_text(encoding="utf-8").splitlines() if l.strip()}
        print(f"looking for {len(wanted)} clips")

    t0, n, got = time.time(), 0, 0
    with tarfile.open(args.archive, "r|gz") as tar:  # stream: one sequential read
        for m in tar:
            n += 1
            if n % 200000 == 0:
                print(f"  {n} members read, {got} extracted ({time.time() - t0:.0f}s)", flush=True)
            if not m.isfile():
                continue
            name = Path(m.name).name
            if args.mode == "meta":
                keep = name.endswith(".tsv") or name.lower() == "readme.md"
            else:
                keep = name in wanted
            if keep:
                m.name = name  # flatten into out/
                tar.extract(m, out, filter="data")
                got += 1
    print(f"done: {n} members read, {got} extracted to {out} ({time.time() - t0:.0f}s)")
    if wanted is not None and got < len(wanted):
        print(f"warning: {len(wanted) - got} listed clips were not in the archive")


if __name__ == "__main__":
    main()
