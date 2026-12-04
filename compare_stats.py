"""
Paired comparison of the learned agent against the baseline.

Run:   python3 compare_stats.py                                 (charging agent, no traffic)
       python3 compare_stats.py evaluation_charging_traffic.csv
       python3 compare_stats.py evaluation_hold.csv
(after evaluate.py has written the results file)

All dispatchers ran on exactly the same days, so we look at the difference on
each day: (first dispatcher) minus (second). Negative means the first is better.

Delivery time and RED response skip days where either side left requests
unfinished. "day cost" covers every day: it charges 300 ticks per unfinished
request and counts the RED response time twice, so lower is better.
"""

import csv
import math
import sys
from collections import defaultdict

from q_agent import day_cost


def load(path):
    """Returns {(scenario, seed): {dispatcher name: row}}."""
    days = defaultdict(dict)
    with open(path) as f:
        for row in csv.DictReader(f):
            days[(row["scenario"], int(row["seed"]))][row["dispatcher"]] = row
    return days


def row_cost(row):
    return day_cost({
        "total": int(row["total"]),
        "completed": int(row["completed"]),
        "avg_delivery_time": float(row["avg_delivery_time"] or 0),
        "avg_red_response_time": float(row["avg_red_response_time"] or 0),
    })


def summarize(label, differences):
    n = len(differences)
    if n < 2:
        print(f"    {label}: not enough days ({n})")
        return
    mean = sum(differences) / n
    variance = sum((d - mean) ** 2 for d in differences) / (n - 1)
    margin = 1.96 * math.sqrt(variance / n)              # roughly a 95% range
    low, high = mean - margin, mean + margin
    if low > 0:
        verdict = "first is WORSE"
    elif high < 0:
        verdict = "first is BETTER"
    else:
        verdict = "no clear difference"
    print(f"    {label}: {mean:+.2f} (95% range {low:+.2f} to {high:+.2f}) over {n} days -> {verdict}")


def compare_pair(days, scenario, first, second):
    cost, delivery, red = [], [], []
    for (name, seed), pair in days.items():
        if name != scenario or first not in pair or second not in pair:
            continue
        a, b = pair[first], pair[second]
        cost.append(row_cost(a) - row_cost(b))
        if (int(a["completed"]) != int(a["total"]) or int(b["completed"]) != int(b["total"])):
            continue
        delivery.append(float(a["avg_delivery_time"]) - float(b["avg_delivery_time"]))
        red.append(float(a["avg_red_response_time"] or 0) - float(b["avg_red_response_time"] or 0))
    if not cost:
        return
    print(f"  {first} minus {second}")
    summarize("day cost          ", cost)
    summarize("avg delivery time ", delivery)
    summarize("avg RED response  ", red)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "evaluation_charging.csv"
    print(f"Reading {path}")
    days = load(path)

    for scenario in sorted({scenario for scenario, _ in days}):
        names = sorted({name for (s, _), pair in days.items() if s == scenario for name in pair})
        means = {name: sum(row_cost(pair[name]) for (s, _), pair in days.items()
                           if s == scenario and name in pair)
                 / sum(1 for (s, _), pair in days.items() if s == scenario and name in pair)
                 for name in names}
        print(f"\n{scenario}")
        print("  mean day cost: " + ", ".join(f"{name} {value:.2f}" for name, value in means.items()))
        compare_pair(days, scenario, "q_learning", "nearest")
        if "top_up_rule" in names:
            compare_pair(days, scenario, "q_learning", "top_up_rule")
            compare_pair(days, scenario, "top_up_rule", "nearest")


if __name__ == "__main__":
    main()