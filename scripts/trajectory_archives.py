"""Reproducible, checksummed public spot panel. No private endpoints."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from scripts.download_binance_archive import parse_archive

SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")


def load_panel(directory, *, holdout=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    periods = list(pd.date_range("2022-01", "2026-10", freq="MS").strftime("%Y-%m"))
    if holdout:
        periods.extend(pd.date_range("2026-11-01", "2026-11-28").strftime("%Y-%m-%d"))

    def read(key):
        symbol, period = key
        kind = "daily" if len(period) == 10 else "monthly"
        name = f"{symbol}-1d-{period}.zip"
        url = f"https://data.binance.vision/data/spot/{kind}/klines/{symbol}/1d/{name}"
        for suffix in (".CHECKSUM", ""):
            file = directory / (name + suffix)
            if not file.exists():
                with urlopen(url + suffix, timeout=45) as response:
                    data = response.read()
                tmp = file.with_suffix(file.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(file)
        data = (directory / name).read_bytes()
        digest = sha256(data).hexdigest()
        if (directory / (name + ".CHECKSUM")).read_text().split() != [digest, name]:
            raise ValueError(f"Checksum mismatch: {name}")
        frame = parse_archive(data, symbol, "1d", period)
        return symbol, frame, dict(url=url, sha256=digest, rows=len(frame))

    with ThreadPoolExecutor(max_workers=10) as pool:
        parts = list(pool.map(read, ((s, d) for s in SYMBOLS for d in periods)))
    markets = {s: pd.concat([f for sym, f, _ in parts if s == sym]).set_index("timestamp")
               for s in SYMBOLS}
    return markets, [manifest for _, _, manifest in parts]
