"""
Compare the learned agent with the baseline on test days.

Run:   python3 evaluate.py                       (charging agent)
       python3 evaluate.py --traffic
       python3 evaluate.py --decision hold
       python3 evaluate.py --scenarios normal emergency_heavy

For every scenario that has a saved table (made by train_q.py), the dispatchers
run on TEST_SEEDS: days the agent never trained on. Here the agent explores
nothing and learns nothing. All dispatchers get exactly the same requests, so
any difference comes from the dispatcher.

    nearest        the baseline (nearest robot, original charging rule)
    top_up_rule    charging decision only: the baseline plus a hand-written
                   rule "top up idle robots below 90%"
    q_learning     the learned agent
"""

import argparse
import csv
import os

from data_generator import SCENARIOS, TEST_SEEDS
from q_agent import QAgent, day_cost
from q_dispatcher import (NearestDispatcher, TopUpDispatcher,
                          QChargingDispatcher, QHoldDispatcher)
from simulation import run_simulation


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fmt(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


def evaluate_scenario(scenario, table_path, decision, traffic=False):
    """Run every dispatcher on every test seed. Returns {name: [result per seed]} and the agent's counters."""
    agent = QAgent(seed=0)
    agent.load(table_path)

    learned_class = QHoldDispatcher if decision == "hold" else QChargingDispatcher
    runs = {"nearest": [], "q_learning": []}
    if decision == "charging":
        runs["top_up_rule"] = []
    counters = {"decisions": 0, "real_choices": 0, "deviations": 0}

    for seed in TEST_SEEDS:
        runs["nearest"].append(
            run_simulation(scenario, seed, NearestDispatcher(), verbose=False, traffic=traffic))
        if decision == "charging":
            runs["top_up_rule"].append(
                run_simulation(scenario, seed, TopUpDispatcher(), verbose=False, traffic=traffic))

        learned = learned_class(agent, explore=False, learn=False)
        runs["q_learning"].append(
            run_simulation(scenario, seed, learned, verbose=False, traffic=traffic))
        for key in counters:
            counters[key] += getattr(learned, key)

    return runs, counters


def compare(base_results, q_results, key):
    """
    Count the days where the agent was better, the same, or worse (lower is better).
    Days where either side left requests unfinished are skipped, because the
    averages only cover finished requests and would not be comparable.
    """
    better = same = worse = skipped = 0
    for base, q in zip(base_results, q_results):
        both_finished = (base["completed"] == base["total"]
                         and q["completed"] == q["total"])
        if not both_finished or base[key] is None or q[key] is None:
            skipped += 1
            continue
        difference = q[key] - base[key]
        if abs(difference) < 1e-9:
            same += 1
        elif difference < 0:
            better += 1
        else:
            worse += 1
    return better, same, worse, skipped


LABELS = {"nearest": "original rule", "top_up_rule": "top-up rule (hand)", "q_learning": "Q-learning"}


def report(scenario, runs, counters, decision):
    print(f"\n=== {scenario}: {len(TEST_SEEDS)} test days ===")
    print(f"{'':22}{'completed':>11}{'avg delivery':>14}{'avg RED resp.':>15}{'day cost':>10}")
    for name, results in runs.items():
        done = f"{sum(r['completed'] for r in results)}/{sum(r['total'] for r in results)}"
        print(f"{LABELS[name]:<22}{done:>11}"
              f"{fmt(mean([r['avg_delivery_time'] for r in results])):>14}"
              f"{fmt(mean([r['avg_red_response_time'] for r in results])):>15}"
              f"{mean([day_cost(r) for r in results]):>10.2f}")

    print()
    for label, key in (("avg delivery time", "avg_delivery_time"),
                       ("avg RED response", "avg_red_response_time")):
        better, same, worse, skipped = compare(runs["nearest"], runs["q_learning"], key)
        print(f"Q-learning vs original rule, {label}: better on {better} days, "
              f"same on {same}, worse on {worse} ({skipped} skipped)")

    if decision == "charging":
        print(f"The agent started {counters['deviations']} top-up trips over {len(TEST_SEEDS)} days.")
    else:
        print(f"The agent could hold a request back in {counters['real_choices']} of "
              f"{counters['decisions']} decisions and held it {counters['deviations']} times.")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the learned agent against the baseline.")
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--decision", default="charging", choices=["charging", "hold"])
    parser.add_argument("--traffic", action="store_true",
                        help="use the traffic tables and the traffic rule")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    suffix = "_traffic" if args.traffic else ""
    out_path = args.out or f"evaluation_{args.decision}{suffix}.csv"
    if args.traffic:
        print("(traffic is ON)")

    csv_rows = []

    for scenario in args.scenarios:
        table_path = f"q_table_{args.decision}_{scenario}{suffix}.json"
        if not os.path.exists(table_path):
            print(f"\n=== {scenario}: skipped (no {table_path}; run train_q.py first) ===")
            continue

        runs, counters = evaluate_scenario(scenario, table_path, args.decision, args.traffic)
        report(scenario, runs, counters, args.decision)

        for name, results in runs.items():
            for seed, result in zip(TEST_SEEDS, results):
                csv_rows.append({
                    "scenario": scenario,
                    "seed": seed,
                    "dispatcher": name,
                    "completed": result["completed"],
                    "total": result["total"],
                    "avg_delivery_time": result["avg_delivery_time"],
                    "avg_red_response_time": result["avg_red_response_time"],
                })

    if csv_rows:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nSaved per-day results to {out_path}")


if __name__ == "__main__":
    main()