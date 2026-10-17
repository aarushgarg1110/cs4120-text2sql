"""Unpack the WikiSQL archive into data/wikisql/raw/. Run once after cloning."""
import tarfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "wikisql"
ARCHIVE = DATA_DIR / "data.tar.bz2"
RAW_DIR = DATA_DIR / "raw"
FILES = [f"{split}{suffix}" for split in ("train", "dev", "test") for suffix in (".jsonl", ".tables.jsonl", ".db")]


def main() -> None:
    if all((RAW_DIR / name).exists() for name in FILES):
        print(f"Already unpacked: {RAW_DIR}")
        return
    RAW_DIR.mkdir(exist_ok=True)
    with tarfile.open(ARCHIVE, "r:bz2") as tar:
        for member in tar.getmembers():
            if member.isfile():
                member.name = Path(member.name).name  # drop the archive's top-level data/ folder
                tar.extract(member, RAW_DIR, filter="data")
    print(f"Unpacked {len(FILES)} files into {RAW_DIR}")


if __name__ == "__main__":
    main()
