"""Cache original USDA WASDE vintages."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import zipfile
from .fetch import RAW

BASE = "/sites/default/files/documents/oce-wasde-report-data-"


def files():
    yield "2016-01-to-2020-12.zip"
    for y in range(2021, 2024):
        for m in range(1, 13):
            yield f"{y}-{m:02d}.csv"


def download(file):
    dest = RAW / file
    if dest.exists():
        return
    tmp = dest.with_suffix(".part")
    for host in ["usda.azureedge.us", "www.usda.gov"] * 2:
        url = "https://" + host + BASE + file
        code = subprocess.call(["curl", "-fsSL", "--max-time", "150", url, "-o", str(tmp)])
        if code == 0:
            if file.endswith(".zip"):
                ok = zipfile.is_zipfile(tmp)
            else:
                raw = tmp.read_bytes().lower()
                ok = b"corn" in raw and b"brazil" in raw and len(raw) > 600000
            if ok:
                tmp.replace(dest)
                print(file, flush=True)
                return
    return file


if __name__ == "__main__":
    RAW.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(5) as pool:
        missing = list(filter(None, pool.map(download, files())))
    if missing:
        raise SystemExit(f"Retry missing files: {missing}")
