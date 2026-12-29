"""Check the README against the archived summary tables using only Python 3."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"


def row(table, **keys):
    with (root / (table + ".csv")).open(encoding="utf-8-sig") as f:
        match, = [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in keys.items())]
    return match


def check(name, n, expected, records, field="success"):
    counts = [int(r[field]) for r in records]
    if counts != expected or any(int(r["n"]) != n for r in records):
        raise ValueError((name, counts))
    print(name, " | ".join(f"{x}/{n} ({100*x/n:.1f}%)" for x in counts))


for d, counts in enumerate([[0, 2229, 7268], [0, 1550, 6699]]):
    check(f"Phase I d{d} ABC", 7680, counts,
          [row("main_full", d=d, group=g) for g in "ABC"], "successes")
for mass, counts in [(35, [0, 841, 1254]), (150, [0, 0, 1125]), (350, [0, 0, 58])]:
    check(f"Phase II {mass} g ABC", 1280, counts,
          [row("confirm_curves", x=mass, arm=g) for g in "ABC"])
check("Strict B/M/C", 640, [409, 491, 628],
      [row("strict_rates", mass=35, arm=g) for g in "BMC"])
delay = row("delay_pair", fixed_ms=1000, contrast="C-B")
pair = row("prefix_effects", population="risk", contrast="L-S")
n = int(delay["n"])
wins, losses, eligible = (int(pair[k]) for k in ("better", "worse", "n"))
gain = 100 * ((wins-losses)/eligible - float(pair["sham"]))
if (n, round(n*float(delay["left_rate"])), round(n*float(delay["right_rate"]))) != (640,122,427):
    raise ValueError(delay)
if (wins, losses, eligible, round(gain,2)) != (49,3,611,7.53):
    raise ValueError(pair)
print(f"1 s delay C/B: 122/640 vs 427/640. Takeover gain: {gain:.2f} pp.")
