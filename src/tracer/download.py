"""Download the Elliptic++ dataset and verify it.

    uv run python -m tracer.download         # files this project needs
    uv run python -m tracer.download --all   # also the files we avoid by default

Files come from the authors' public Google Drive folder. The expected sizes and
SHA-256 hashes come from the Git LFS pointers in their GitHub repository, so a
truncated, altered or HTML-error-page download is rejected.
"""

import argparse
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
CHUNK = 1024 * 1024


@dataclass(frozen=True)
class DataFile:
    name: str
    drive_id: str
    size: int
    sha256: str


CORE = [
    DataFile("txs_features.csv", "19q09IFhfkOOBOXvn_dKhWjILJtjCcsjc", 694789588,
             "2db326ec8ddb68f1d810c1834e1ff62e0a8300378f0984a1e3b2ca82a439821b"),
    DataFile("txs_classes.csv", "1DiBxn8TXdbJqoSw58pYUeaqO3oOKhuQO", 2361914,
             "013a11742969071a906878ded0319571df0657f9b7133e5c6cdb36217bf0d240"),
    DataFile("txs_edgelist.csv", "1Q2yG_CIDvfdGP-fKVPSw979EYgQukjz5", 4470584,
             "a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e"),
    # Which wallets fund each transaction, and which wallets it pays.
    DataFile("AddrTx_edgelist.csv", "16eWZTe-dsjEqgsOqFtg78m4fYhcxKlmZ", 21248388,
             "f5f903f752387f66a1bccaeff54e293b2e8470fcddf5eb56b88aa06fd23a8f3b"),
    DataFile("TxAddr_edgelist.csv", "1SYpun0DMDt-h3sbI60G55jNsfwnFTHXg", 36702878,
             "9f5afbdde7bc3d91fb7a4655be55799d6504cd0063ae55a0753a5a41189932b8"),
]

# Not used by default. Wallet features are unsafe for time-based tests, the
# wallet-to-wallet graph has no timestamps (arxiv.org/abs/2604.23494), and wallet
# labels are derived from transaction labels (arxiv.org/abs/2610.24274).
EXTRA = [
    DataFile("wallets_features.csv", "1mhrrobYdnaxYBIVK06EpKB2EwV-ERlce", 606463522,
             "317daca2810c355ddfdb8c0dab34cf11d1aa90567fe975090c7e5a901386eb77"),
    DataFile("wallets_classes.csv", "1ZaACVE4wSIx7r8Z9ze7ExQnJ0wzGrVkp", 30421134,
             "4e5132c99f941666bf1fefd4100a1428d339c9252ec6987909e1adf8eac902f9"),
    DataFile("AddrAddr_edgelist.csv", "1x5JdNWX8fVM3FO8I0wOLDAeh2qaB53uV", 200631481,
             "ffba894458e262a691e5e4d006f5dc1d0e069fabfe828f443fd157bf7f8393f2"),
]


def is_valid(path: Path, expected: DataFile) -> bool:
    """True if the file exists and matches the published size and hash."""
    if not path.is_file() or path.stat().st_size != expected.size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected.sha256


def fetch(file: DataFile, raw_dir: Path = RAW_DIR) -> None:
    """Download one file, unless a valid copy is already there."""
    target = raw_dir / file.name
    if is_valid(target, file):
        print(f"ok        {file.name} (already downloaded)")
        return

    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"fetching  {file.name} ({file.size / 1e6:.0f} MB)", flush=True)

    # Write to a .part file and rename only once verified, so an interrupted
    # download can never be mistaken for a complete one.
    part = target.with_name(target.name + ".part")
    try:
        url = URL.format(id=file.drive_id)
        with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
            while chunk := response.read(CHUNK):
                out.write(chunk)
        if not is_valid(part, file):
            raise ValueError(
                f"{file.name} does not match its published checksum. Google Drive may "
                "be rate limiting, or the file may have changed. Try again later."
            )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    print(f"verified  {file.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the Elliptic++ dataset.")
    parser.add_argument("--all", action="store_true", help="also fetch the wallet files")
    args = parser.parse_args()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            # list() waits for every file and re-raises the first error.
            list(pool.map(fetch, CORE + (EXTRA if args.all else [])))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
