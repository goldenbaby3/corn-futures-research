"""Public historical data. Run from the repository root with python -m corn.fetch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

RAW = Path("data/raw")
SINA = ("https://stock2.finance.sina.com.cn/futures/api/jsonp.php/"
        "var%20_k=/InnerFuturesNewService.getDailyKLine?symbol=")
TRADE = ("https://comtradeapi.un.org/public/v1/preview/C/M/HS?period={}"
         "&reporterCode=156&flowCode=M&partnerCode=0&partner2Code=0"
         "&cmdCode=1005&customsCode=C00&motCode=0")
ERA = ("https://archive-api.open-meteo.com/v1/archive?latitude={}&longitude={}"
       "&start_date=2016-01-01&end_date=2023-12-31&daily=temperature_2m_mean,"
       "precipitation_sum&models=era5&timezone=Asia%2FShanghai")
SITES = {"changchun": (43.88, 125.32), "harbin": (45.75, 126.65),
         "shenyang": (41.8, 123.43)}


# Keep the same availability mask when replaying the published experiment.
GAPS = {"201908", "201912", "202105", "202303", "202309", "202310", "202311", "202312"}


def sources():
    for ticker in ["C0", "CS0", "M0", "JD0", "Y0"]:
        yield ticker, SINA + ticker
    for year in range(19, 25):
        for month in ["01", "05", "09"]:
            ticker = f"C{year}{month}"
            if "C1905" <= ticker <= "C2405":
                yield ticker, SINA + ticker
    for site, loc in SITES.items():
        yield site, ERA.format(*loc)
    yield "usa", ERA.format(42.03, -93.62).replace("Asia%2FShanghai", "America%2FChicago")
    yield "brazil", ERA.format(-12.55, -55.72).replace("Asia%2FShanghai", "America%2FCuiaba")
    for year in range(2016, 2024):
        for m in range(1, 13):
            period = f"{year}{m:02}"
            yield period, TRADE.format(period)


def get(item):
    name, url = item
    path = RAW / f"{name}.json"
    if path.exists():
        return
    for attempt in range(5):
        if name.isnumeric():
            time.sleep(6)
        try:
            raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "65", url])
            if name[0].isupper():
                raw = raw.split(b"=(", 1)[-1].split(b");")[0]
            obj = json.loads(raw)
            if name.isnumeric():
                if "data" not in obj or obj.get("error"):
                    raise ValueError(str(obj)[:140])
                obj = obj["data"]
            if name in (*SITES, "usa", "brazil") and "daily" not in obj:
                raise ValueError("Missing weather")
            if obj is None:
                raise ValueError("Contract unavailable")
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")
            tmp.replace(path)
            print(name, len(obj), flush=True)
            time.sleep(0.65)
            return
        except (ValueError, subprocess.CalledProcessError) as exc:
            print("Retry", name, exc, flush=True)
            time.sleep(3 * 2**attempt)
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", default=2, type=int, choices=[1, 2, 3])
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        failed = list(filter(None, pool.map(get, (i for i in sources() if not i[0].isnumeric()))))
    failed.extend(filter(None, map(get, (i for i in sources() if i[0].isnumeric() and i[0] not in GAPS))))
    if failed:
        raise SystemExit(f"Missing {failed}. Re-run to resume.")


if __name__ == "__main__":
    main()
