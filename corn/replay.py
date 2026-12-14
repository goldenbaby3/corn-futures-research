"""Run published predictions through a small, dependency-free backtest."""
import argparse
import csv
from pathlib import Path


def replay(model="Attention", target="y", band=6, cost=3):
    path = Path(__file__).resolve().parents[1] / "results" / "predictions.csv"
    trades = hits = eligible = count = 0
    net = peak = 1.
    drawdown = error = 0.
    with path.open(encoding="utf8", newline="") as handle:
        for row in csv.DictReader(handle):
            forecast, realized = float(row[model]), float(row[target])
            count += 1
            error += abs(realized-forecast)
            eligible += int(realized != 0 and forecast != 0)
            hits += int(realized*forecast > 0)
            if abs(forecast)*10000 > band:
                trades += 1
                side = 1 if forecast > 0 else -1
                net *= 1 + side*realized - 2*cost/10000
                peak = max(peak, net)
                drawdown = min(drawdown, net/peak-1)
    return {"n":count, "mae_bp":error*10000/count, "hit":hits/max(eligible,1),
            "trades":trades, "total":net-1, "drawdown":drawdown}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Attention",
                        choices=["Attention","LSTM","LSTM-all","Ridge","momentum"])
    parser.add_argument("--target", default="y", choices=["y","fixed"])
    parser.add_argument("--band", type=float, default=6, help="entry threshold, bp")
    parser.add_argument("--cost", type=float, default=3, help="one-way cost, bp")
    args = parser.parse_args()
    if min(args.band,args.cost) < 0:
        parser.error("Cost and band must be non-negative")
    result = replay(**vars(args))
    print(f"{args.model} | {args.target} | band {args.band:g} bp | one way {args.cost:g} bp")
    print("N {n} | MAE {mae_bp:.2f} bp | Direction {hit:.2%}\n"
          "Trades {trades} | Return {total:.2%} | Max drawdown {drawdown:.2%}".format(**result))
