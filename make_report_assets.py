"""
Make the tables and figures for the report from the results files.

Run:   python3 make_report_assets.py

Reads (whatever exists):
    evaluation_charging.csv, evaluation_charging_traffic.csv   main result (made by evaluate.py)
    evaluation_hold.csv, evaluation_hold_traffic.csv           supporting result (evaluate.py --decision hold)
    training_charging_<scenario>[_traffic].csv                 training histories (made by train_q.py)

Writes into report_assets/:
    results_tables.md                 every table, ready to paste into the report
    fig1_traffic_effect.png           what traffic does to the baseline
    fig2_charging_results.png         baseline, hand-written rule and Q-learning compared
    fig3_day_cost_difference.png      whole-day score difference with 95% ranges
    fig4_hold_tradeoff.png            the hold experiment: urgent faster, routine slower
    fig5_learning.png                 training: average effect of the tested rule
"""

import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from q_agent import day_cost

OUT = "report_assets"
SCENARIOS = ["normal", "busy", "emergency_heavy"]
NAMES = {"nearest": "Original rule (baseline)", "top_up_rule": "Hand-written top-up rule", "q_learning": "Q-learning"}
COLORS = {"nearest": "#9a9a9a", "top_up_rule": "#e6a23c", "q_learning": "#1f77b4"}


# ---------------------------------------------------------------- loading and statistics

def load(path):
    """{scenario: {seed: {dispatcher: result dict}}}, or None if the file does not exist."""
    if not os.path.exists(path):
        return None
    data = defaultdict(lambda: defaultdict(dict))
    with open(path) as f:
        for row in csv.DictReader(f):
            data[row["scenario"]][int(row["seed"])][row["dispatcher"]] = {
                "completed": int(row["completed"]),
                "total": int(row["total"]),
                "avg_delivery_time": float(row["avg_delivery_time"] or 0),
                "avg_red_response_time": float(row["avg_red_response_time"] or 0),
            }
    return data


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def paired(days, first, second, value, skip_unfinished=False):
    """Mean of (first - second) over days, with a rough 95% range. Returns (mean, low, high)."""
    diffs = []
    for pair in days.values():
        if first not in pair or second not in pair:
            continue
        a, b = pair[first], pair[second]
        if skip_unfinished and (a["completed"] != a["total"] or b["completed"] != b["total"]):
            continue
        diffs.append(value(a) - value(b))
    if len(diffs) < 2:
        return float("nan"), float("nan"), float("nan")
    m = mean(diffs)
    se = math.sqrt(sum((d - m) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs))
    return m, m - 1.96 * se, m + 1.96 * se


def summarize(data):
    out = {}
    for scenario in SCENARIOS:
        if scenario not in data:
            continue
        days = data[scenario]
        names = [n for n in NAMES if any(n in pair for pair in days.values())]
        info = {"names": names}
        for name in names:
            rows = [pair[name] for pair in days.values() if name in pair]
            info[name] = {
                "completed": sum(r["completed"] for r in rows), "total": sum(r["total"] for r in rows),
                "delivery": mean([r["avg_delivery_time"] for r in rows]),
                "red": mean([r["avg_red_response_time"] for r in rows]),
                "cost": mean([day_cost(r) for r in rows]),
            }
        info["vs_nearest"] = {
            "cost": paired(days, "q_learning", "nearest", day_cost),
            "delivery": paired(days, "q_learning", "nearest", lambda r: r["avg_delivery_time"], True),
            "red": paired(days, "q_learning", "nearest", lambda r: r["avg_red_response_time"], True),
        }
        if "top_up_rule" in names:
            info["vs_rule"] = paired(days, "q_learning", "top_up_rule", day_cost)
        out[scenario] = info
    return out


def verdict(low, high):
    if math.isnan(low):
        return "n/a"
    return "first is better" if high < 0 else "first is worse" if low > 0 else "no clear difference"


# ---------------------------------------------------------------- tables

def cell(t):
    return f"{t[0]:+.2f} ({t[1]:+.2f} to {t[2]:+.2f})"


def tables_for(title, summary):
    lines = [f"### {title}", "",
             "| Scenario | Dispatcher | Completed | Avg delivery | Avg RED response | Day cost |",
             "|---|---|---|---|---|---|"]
    for scenario, info in summary.items():
        for name in info["names"]:
            d = info[name]
            lines.append(f"| {scenario} | {NAMES[name]} | {d['completed']}/{d['total']} | "
                         f"{d['delivery']:.1f} | {d['red']:.1f} | {d['cost']:.2f} |")
    lines += ["", "Paired difference, Q-learning minus original rule, over the test days (negative = Q-learning better), 95% range:", "",
              "| Scenario | Day cost | Avg delivery | Avg RED response | Verdict on day cost |",
              "|---|---|---|---|---|"]
    for scenario, info in summary.items():
        v = info["vs_nearest"]
        lines.append(f"| {scenario} | {cell(v['cost'])} | {cell(v['delivery'])} | {cell(v['red'])} | "
                     f"Q-learning {verdict(v['cost'][1], v['cost'][2]).replace('first is ', '')} |")
    if any("vs_rule" in info for info in summary.values()):
        lines += ["", "Q-learning minus the hand-written top-up rule, day cost, 95% range:", "",
                  "| Scenario | Day cost | Verdict |", "|---|---|---|"]
        for scenario, info in summary.items():
            if "vs_rule" in info:
                t = info["vs_rule"]
                lines.append(f"| {scenario} | {cell(t)} | {verdict(t[1], t[2]).replace('first is ', 'Q-learning ')} |")
    return "\n".join(lines) + "\n"


def traffic_table(free, busy):
    lines = ["### Effect of traffic on the original rule", "",
             "| Scenario | Delivery, no traffic | Delivery, traffic | Change | RED response, no traffic | RED response, traffic | Change |",
             "|---|---|---|---|---|---|---|"]
    for scenario in SCENARIOS:
        if scenario in free and scenario in busy:
            a, b = free[scenario]["nearest"], busy[scenario]["nearest"]
            lines.append(f"| {scenario} | {a['delivery']:.1f} | {b['delivery']:.1f} | {100 * (b['delivery'] / a['delivery'] - 1):+.0f}% | "
                         f"{a['red']:.1f} | {b['red']:.1f} | {100 * (b['red'] / a['red'] - 1):+.0f}% |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- figures

def fig_traffic(free, busy):
    scenarios = [s for s in SCENARIOS if s in free and s in busy]
    if not scenarios:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, key, title in ((axes[0], "delivery", "Average delivery time"), (axes[1], "red", "Average RED response time")):
        x = list(range(len(scenarios)))
        ax.bar([i - 0.2 for i in x], [free[s]["nearest"][key] for s in scenarios], 0.4, label="no traffic", color="#9ecae1")
        ax.bar([i + 0.2 for i in x], [busy[s]["nearest"][key] for s in scenarios], 0.4, label="traffic", color="#d6616b")
        ax.set_xticks(x); ax.set_xticklabels(scenarios); ax.set_ylabel("time steps"); ax.set_title(title)
    axes[0].legend()
    fig.suptitle("Traffic slows the original rule")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_traffic_effect.png", dpi=160); plt.close(fig)


def fig_results(summaries):
    """Percent change against the original rule (negative = better), so every scenario is readable."""
    worlds = [(w, s) for w, s in summaries.items() if s]
    if not worlds:
        return
    fig, axes = plt.subplots(len(worlds), 3, figsize=(12, 3.5 * len(worlds)), squeeze=False)
    for row, (world, summary) in enumerate(worlds):
        scenarios = list(summary)
        for col, (key, title) in enumerate((("cost", "Day cost"),
                                            ("delivery", "Average delivery time"),
                                            ("red", "Average RED response time"))):
            ax = axes[row][col]
            names = [n for n in ("top_up_rule", "q_learning") if any(n in summary[s]["names"] for s in scenarios)]
            width = 0.8 / len(names)
            for k, name in enumerate(names):
                values = [100 * (summary[s][name][key] / summary[s]["nearest"][key] - 1) if name in summary[s]["names"] else 0
                          for s in scenarios]
                xs = [i + (k - (len(names) - 1) / 2) * width for i in range(len(scenarios))]
                ax.bar(xs, values, width, label=NAMES[name], color=COLORS[name])
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(range(len(scenarios))); ax.set_xticklabels(scenarios, fontsize=8)
            ax.set_ylabel("% change vs original rule")
            ax.set_title(f"{title} ({world})", fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
    fig.suptitle("Change against the original rule (below 0 = better)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96)); fig.savefig(f"{OUT}/fig2_charging_results.png", dpi=160); plt.close(fig)


def fig_difference(summaries):
    points = []
    for world, summary in summaries.items():
        for scenario, info in summary.items():
            m, lo, hi = info["vs_nearest"]["cost"]
            points.append((f"{scenario}\n({world})\nvs original", m, lo, hi))
            if "vs_rule" in info:
                m, lo, hi = info["vs_rule"]
                points.append((f"{scenario}\n({world})\nvs hand rule", m, lo, hi))
    if not points:
        return
    fig, ax = plt.subplots(figsize=(1.1 * len(points) + 2, 4.5))
    for i, (label, m, lo, hi) in enumerate(points):
        color = "#2ca02c" if hi < 0 else "#d62728" if lo > 0 else "#7f7f7f"
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=color, capsize=5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(points))); ax.set_xticklabels([p[0] for p in points], fontsize=6)
    ax.set_ylabel("day cost: Q-learning minus other\n(below 0 = Q-learning better)")
    ax.set_title("Whole-day score difference, 95% range over the test days")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_day_cost_difference.png", dpi=160); plt.close(fig)


def fig_hold(summaries):
    fig, ax = plt.subplots(figsize=(6, 5))
    markers, colors, found = {"no traffic": "o", "traffic": "s"}, {"normal": "#1f77b4", "busy": "#ff7f0e", "emergency_heavy": "#d62728"}, False
    for world, summary in summaries.items():
        for scenario, info in summary.items():
            n, q = info["nearest"], info["q_learning"]
            ax.scatter(100 * (q["delivery"] / n["delivery"] - 1), 100 * (q["red"] / n["red"] - 1),
                       marker=markers[world], color=colors[scenario], s=70, label=f"{scenario} ({world})")
            found = True
    if not found:
        plt.close(fig); return
    ax.axhline(0, color="black", linewidth=0.8); ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("change in average delivery time (%)\n(right = routine requests slower)")
    ax.set_ylabel("change in RED response time (%)\n(down = urgent requests faster)")
    ax.set_title("Holding robots back: the trade-off")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_hold_tradeoff.png", dpi=160); plt.close(fig)


def fig_learning():
    fig, ax = plt.subplots(figsize=(7, 4))
    found = False
    for scenario in SCENARIOS:
        for world, suffix in (("no traffic", ""), ("traffic", "_traffic")):
            path = f"training_charging_{scenario}{suffix}.csv"
            if not os.path.exists(path):
                continue
            adv = [float(r["advantage"]) for r in csv.DictReader(open(path)) if int(r["acted"])]
            window = max(100, len(adv) // 20)
            if len(adv) < window:
                continue
            smooth = [mean(adv[i - window:i]) for i in range(window, len(adv) + 1)]
            ax.plot(range(window, len(adv) + 1), smooth, label=f"{scenario} ({world})",
                    linestyle="-" if world == "no traffic" else "--")
            found = True
    if not found:
        plt.close(fig); return
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("training days with an experiment")
    ax.set_ylabel("average effect of the tested rule\n(vs baseline day, rolling mean)")
    ax.set_title("Training: average effect of the one battery level tested each day")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_learning.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    os.makedirs(OUT, exist_ok=True)
    charging = {w: load(f"evaluation_charging{s}.csv") for w, s in (("no traffic", ""), ("traffic", "_traffic"))}
    hold = {w: load(f"evaluation_hold{s}.csv") for w, s in (("no traffic", ""), ("traffic", "_traffic"))}
    charging = {w: summarize(d) if d else {} for w, d in charging.items()}
    hold = {w: summarize(d) if d else {} for w, d in hold.items()}

    parts = ["# Results tables (generated by make_report_assets.py)\n"]
    for world, summary in charging.items():
        if summary:
            parts.append(tables_for(f"Main result: learned charging, {world}", summary))
    if charging["no traffic"] and charging["traffic"]:
        parts.append(traffic_table(charging["no traffic"], charging["traffic"]))
    for world, summary in hold.items():
        if summary:
            parts.append(tables_for(f"Supporting result: learned hold policy, {world}", summary))
    with open(f"{OUT}/results_tables.md", "w") as f:
        f.write("\n".join(parts))

    if charging["no traffic"] and charging["traffic"]:
        fig_traffic(charging["no traffic"], charging["traffic"])
    fig_results(charging)
    fig_difference(charging)
    fig_hold(hold)
    fig_learning()

    print(f"Wrote tables and figures to {OUT}/")
    for name in sorted(os.listdir(OUT)):
        print("  ", name)


if __name__ == "__main__":
    main()