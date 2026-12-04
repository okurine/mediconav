"""
Scratch checks for the whole pipeline. Do not commit this file.

Run:   python3 check_integration.py
"""

import time

from simulation import run_simulation
from data_generator import SCENARIOS, TEST_SEEDS
from q_agent import QAgent
from q_dispatcher import (NearestDispatcher, TopUpDispatcher,
                          QChargingDispatcher, QHoldDispatcher)

NEEDED_KEYS = ("completed", "total", "avg_delivery_time", "avg_red_response_time")

# 1. The simulation returns the keys that train_q.py and evaluate.py read
result = run_simulation("normal", 42, NearestDispatcher(), verbose=False)
missing = [key for key in NEEDED_KEYS if key not in result]
assert not missing, f"simulation result is missing keys: {missing}"
print("1. result keys OK:", result)

# 2. The same seed gives the same result (needed for a fair comparison)
again = run_simulation("normal", 42, NearestDispatcher(), verbose=False)
assert result == again, "same seed gave different results; the simulation is not repeatable"
print("2. repeatable OK")

# 3. Untrained agents that never explore behave exactly like the baseline
for scenario in SCENARIOS:
    for seed in (1, 2, 3):
        base = run_simulation(scenario, seed, NearestDispatcher(), verbose=False)
        for make in (lambda: QChargingDispatcher(QAgent(seed=0), explore=False, learn=False),
                     lambda: QHoldDispatcher(QAgent(seed=0), explore=False, learn=False)):
            q = run_simulation(scenario, seed, make(), verbose=False)
            assert base == q, f"{scenario}, seed {seed}: untrained agent differs from baseline\n  {base}\n  {q}"
print("3. untrained charging and hold agents == baseline OK (3 scenarios x 3 seeds)")

# 4. How long one day takes, and how much the agents act while exploring
for scenario in SCENARIOS:
    for name, make in (("charging", lambda: QChargingDispatcher(QAgent(seed=0))),
                       ("hold", lambda: QHoldDispatcher(QAgent(seed=0)))):
        dispatcher = make()
        start = time.time()
        run_simulation(scenario, 42, dispatcher, verbose=False)
        print(f"4. {scenario:<16}{name:<9}{time.time() - start:.2f}s per day, "
              f"acted {dispatcher.deviations} times")

# 5. The hand-written top-up rule improves the baseline on normal days
days = TEST_SEEDS[:20]
avg = lambda rows, key: sum(r[key] for r in rows) / len(rows)
base = [run_simulation("normal", s, NearestDispatcher(), verbose=False) for s in days]
rule = [run_simulation("normal", s, TopUpDispatcher(), verbose=False) for s in days]
assert all(r["completed"] == r["total"] for r in rule)
assert avg(rule, "avg_delivery_time") < avg(base, "avg_delivery_time"), "top-up rule did not help on normal days"
print(f"5. top-up rule OK: normal delivery {avg(base, 'avg_delivery_time'):.1f} -> {avg(rule, 'avg_delivery_time'):.1f}")

# 6. Traffic: repeatable, every request still finishes, and it never speeds the baseline up
for scenario in SCENARIOS:
    a = run_simulation(scenario, 1005, NearestDispatcher(), verbose=False, traffic=True)
    b = run_simulation(scenario, 1005, NearestDispatcher(), verbose=False, traffic=True)
    assert a == b, f"{scenario}: traffic runs are not repeatable"
    free = [run_simulation(scenario, s, NearestDispatcher(), verbose=False) for s in days]
    busy = [run_simulation(scenario, s, NearestDispatcher(), verbose=False, traffic=True) for s in days]
    assert all(r["completed"] == r["total"] for r in busy), f"{scenario}: traffic left requests unfinished"
    assert avg(busy, "avg_delivery_time") >= avg(free, "avg_delivery_time"), \
        f"{scenario}: traffic made deliveries faster, which should not happen"
    print(f"6. {scenario:<16}traffic OK: delivery {avg(free, 'avg_delivery_time'):.1f} -> "
          f"{avg(busy, 'avg_delivery_time'):.1f}, blocked ticks per day {avg(busy, 'blocked_ticks'):.0f}")