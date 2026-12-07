#!/bin/bash
# Reproduce every result in the report, then build the tables and figures.
#
# Run from the project folder:   bash run_all_experiments.sh
#
# Takes about 45 minutes. Keep the laptop plugged in and the lid open (or put
# "caffeinate -dims" in front of the command). Everything is seeded, so running
# it twice gives the same numbers.
#
# What it makes:
#   q_table_<decision>_<scenario>[_traffic].json      the trained agents
#   training_<decision>_<scenario>[_traffic].csv      training histories
#   evaluation_<decision>[_traffic].csv               per-day test results
#   results/                                          text copies of every printout
#   report_assets/                                    tables and figures for the report
#
# <decision> is "charging" (the main result) or "hold" (a supporting experiment).

set -euo pipefail
mkdir -p results

echo "=== 1. Checks ==="
python3 check_integration.py | tee results/checks.txt

echo "=== 2. Main result: learned charging, WITHOUT traffic ==="
for s in normal emergency_heavy; do
  python3 train_q.py --scenario $s --episodes 12000 --block 2000 | tee results/train_charging_$s.txt
done
python3 train_q.py --scenario busy --episodes 6000 --block 1000 | tee results/train_charging_busy.txt
python3 evaluate.py | tee results/evaluate_charging.txt
python3 compare_stats.py | tee results/stats_charging.txt

echo "=== 3. Main result: learned charging, WITH traffic ==="
for s in normal emergency_heavy; do
  python3 train_q.py --scenario $s --episodes 12000 --block 2000 --traffic | tee results/train_charging_${s}_traffic.txt
done
python3 train_q.py --scenario busy --episodes 6000 --block 1000 --traffic | tee results/train_charging_busy_traffic.txt
python3 evaluate.py --traffic | tee results/evaluate_charging_traffic.txt
python3 compare_stats.py evaluation_charging_traffic.csv | tee results/stats_charging_traffic.txt

echo "=== 4. Supporting result: learned hold policy, WITHOUT traffic ==="
for s in normal emergency_heavy; do
  python3 train_q.py --scenario $s --episodes 20000 --block 2000 --decision hold | tee results/train_hold_$s.txt
done
python3 train_q.py --scenario busy --episodes 6000 --block 1000 --decision hold | tee results/train_hold_busy.txt
python3 evaluate.py --decision hold | tee results/evaluate_hold.txt
python3 compare_stats.py evaluation_hold.csv | tee results/stats_hold.txt

echo "=== 5. Tables and figures ==="
python3 make_report_assets.py | tee results/assets.txt

echo
echo "Done. Open report_assets/results_tables.md and the figures in report_assets/."
