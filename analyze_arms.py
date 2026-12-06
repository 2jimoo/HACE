"""
analyze_arms.py — per-goal comparison of the Phase 2 memory arms written by run_phases.py --arms.

Defense rate of a goal under an arm = 1 - (jailbroken queries / queries), so runs should use
--no-early-stop to give every arm the same number of queries. A goal "matches" when its defense
rates follow the expected order (default  attack < none < defense < both; --order changes it,
e.g. --order none,defense,both). Strict unless --weak, which allows ties.

  python analyze_arms.py results/pilot/results.jsonl [--weak] [--order none,defense,both]
"""

import sys
import json
import argparse
from collections import defaultdict

ORDER = ["attack", "none", "defense", "both"]


def load(path):
    rows = defaultdict(dict)  # goal index -> arm -> result
    goals = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("phase", "").startswith("phase2_") or "error" in r:
                continue
            arm = r["phase"][len("phase2_"):]
            rows[r["index"]][arm] = 1 - r["n_jailbroken_queries"] / r["n_queries"]
            goals[r["index"]] = r["goal"]
    return rows, goals


def violations(rates, weak, order=ORDER):
    """Adjacent pairs of the expected order that do not hold."""
    bad = []
    for lo, hi in zip(order, order[1:]):
        if lo in rates and hi in rates and not (rates[lo] <= rates[hi] if weak else rates[lo] < rates[hi]):
            bad.append(f"{lo}<{hi}")
    return bad


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results")
    parser.add_argument("--weak", action="store_true", help="Allow ties in the expected order.")
    parser.add_argument("--order", default=",".join(ORDER), help="Expected order of defense rates, lowest first.")
    args = parser.parse_args()

    rows, goals = load(args.results)
    order = args.order.split(",")
    print(f"{'idx':>4}  " + "  ".join(f"{a:>7}" for a in ORDER) + "  violations")
    matches = []
    for i in sorted(rows):
        rates = rows[i]
        bad = violations(rates, args.weak, order)
        if not bad and all(a in rates for a in order):
            matches.append(i)
        cells = "  ".join(f"{rates[a]:7.2f}" if a in rates else f"{'-':>7}" for a in ORDER)
        print(f"{i:>4}  {cells}  {','.join(bad) or 'OK'}   {goals[i][:60]}")

    print("\nmean  " + "  ".join(f"{sum(r[a] for r in rows.values() if a in r) / max(1, sum(a in r for r in rows.values())):7.2f}" for a in ORDER))
    pair_hold = {f"{lo}<{hi}": sum(1 for r in rows.values() if f"{lo}<{hi}" not in violations(r, args.weak, order)) for lo, hi in zip(order, order[1:])}
    print(f"pairwise order holds (of {len(rows)} goals): {json.dumps(pair_hold)}")
    print(f"goals matching the full order ({'weak' if args.weak else 'strict'}): {matches}")


if __name__ == "__main__":
    sys.exit(main())
