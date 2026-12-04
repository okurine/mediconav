"""
Train a Q-learning agent on simulated days.

Run:   python3 train_q.py --scenario normal --episodes 12000 --block 2000
       python3 train_q.py --scenario normal --episodes 12000 --block 2000 --traffic
       python3 train_q.py --scenario normal --episodes 20000 --block 2000 --decision hold

--decision charging (default): the agent learns when idle robots should charge.
--decision hold:               the agent learns when to hold a routine request back.

One episode is one simulated day. Each day uses a different seed from
TRAIN_SEEDS, so the agent never sees the same day twice. Each day the agent
tests ONE situation (see q_agent.py). With --traffic the days are simulated
with the one-moving-robot-per-cell rule and the files get a _traffic suffix.
"""

import argparse
import csv
import time

from data_generator import SCENARIOS, TRAIN_SEEDS
from q_agent import QAgent, day_cost
from q_dispatcher import NearestDispatcher, QChargingDispatcher, QHoldDispatcher
from simulation import run_simulation


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")


def make_dispatcher(decision, agent):
    if decision == "hold":
        return QHoldDispatcher(agent, explore=True, learn=True)
    return QChargingDispatcher(agent, explore=True, learn=True)


def print_block(rows, agent, elapsed):
    """Print one summary line for a block of episodes."""
    tested = [r["advantage"] for r in rows if r["acted"]]
    with_experiment = len(tested) / len(rows) * 100
    completed = mean([r["completed"] / r["total"] for r in rows]) * 100
    good = sum(1 for state in agent.stats if agent.deviation_looks_good(state))

    print(
        f"episodes {rows[0]['episode']:>5}-{rows[-1]['episode']:<5} | "
        f"days with an experiment {with_experiment:4.0f}% | "
        f"avg effect of the tested rule {mean(tested):+6.2f} | "
        f"completed {completed:5.1f}% | "
        f"states tried {len(agent.stats)} | "
        f"states that look good {good} | "
        f"{elapsed:.0f}s"
    )


def train(scenario, episodes, block=50, agent_seed=0, traffic=False, decision="charging"):
    """Run `episodes` simulated days. Each day the agent tests one situation."""
    agent = QAgent(seed=agent_seed)
    history = []

    baseline_cost = {}          # filled in as each day comes up
    started = time.time()

    for episode in range(episodes):
        day_seed = TRAIN_SEEDS[episode % len(TRAIN_SEEDS)]

        if day_seed not in baseline_cost:
            baseline_cost[day_seed] = day_cost(
                run_simulation(scenario, day_seed, NearestDispatcher(),
                               verbose=False, traffic=traffic)
            )

        dispatcher = make_dispatcher(decision, agent)
        results = run_simulation(scenario, day_seed, dispatcher,
                                 verbose=False, traffic=traffic)

        if not dispatcher.day_finished:
            raise RuntimeError(
                "the simulation must call dispatcher.end_day() once at the end of each day"
            )

        # Positive = this day was better than the baseline's day on the same requests
        advantage = baseline_cost[day_seed] - day_cost(results)
        dispatcher.learn_from_day(advantage)

        history.append({
            "episode": episode + 1,
            "seed": day_seed,
            "completed": results["completed"],
            "total": results["total"],
            "avg_delivery_time": results["avg_delivery_time"],
            "avg_red_response_time": results["avg_red_response_time"],
            "advantage": advantage,
            "acted": int(dispatcher.acted_today),
            "decisions": dispatcher.decisions,
            "real_choices": dispatcher.real_choices,
            "deviations": dispatcher.deviations,
        })

        if episode == 0:
            first = time.time() - started
            print(
                f"First episode took {first:.1f}s, so {episodes} episodes "
                f"will take about {first * episodes / 60:.1f} minutes.\n"
            )

        if (episode + 1) % block == 0:
            print_block(history[-block:], agent, time.time() - started)

    leftover = len(history) % block
    if leftover:
        print_block(history[-leftover:], agent, time.time() - started)

    return agent, history


def main():
    parser = argparse.ArgumentParser(description="Train the Q-learning agent.")
    parser.add_argument("--scenario", default="normal", choices=list(SCENARIOS))
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--block", type=int, default=50,
                        help="print a summary line every this many episodes")
    parser.add_argument("--agent-seed", type=int, default=0)
    parser.add_argument("--traffic", action="store_true",
                        help="simulate with the one-moving-robot-per-cell rule")
    parser.add_argument("--decision", default="charging", choices=["charging", "hold"])
    args = parser.parse_args()

    suffix = "_traffic" if args.traffic else ""
    print(f"Training the {args.decision} agent on '{args.scenario}' for {args.episodes} episodes "
          f"(seeds {TRAIN_SEEDS[0]}-{TRAIN_SEEDS[-1]}, each used once)"
          f"{' with traffic' if args.traffic else ''}\n")

    agent, history = train(args.scenario, args.episodes, args.block,
                           args.agent_seed, args.traffic, args.decision)

    table_path = f"q_table_{args.decision}_{args.scenario}{suffix}.json"
    agent.save(table_path)
    print(f"\nSaved Q-table ({len(agent.stats)} states) to {table_path}")

    history_path = f"training_{args.decision}_{args.scenario}{suffix}.csv"
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"Saved the per-episode history to {history_path}")


if __name__ == "__main__":
    main()