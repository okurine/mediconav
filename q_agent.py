"""
Q-learning agent. The same learner is used for two different decisions:

  1. WHEN IDLE ROBOTS CHARGE (the main result)
       state  : the robot's battery level
       action : top the robot up now (go to a charger), or leave it where it is
  2. WHETHER TO HOLD A ROUTINE REQUEST BACK (a supporting experiment)
       state  : urgency, how many robots are eligible, whether others are waiting
       action : hold the request so a robot stays free, or assign it now

In both, the robot is still chosen the same way as the baseline: the nearest
eligible robot.

How it learns
-------------
The baseline (nearest robot, original charging rule) is the yardstick: the
value of "do what the baseline does" is 0 by definition.

During training, each simulated day the agent tests ONE situation (one state).
Whenever that situation comes up, it does the other action instead (tops the
robot up, or holds the request). Everything else follows the baseline, so the
difference between this day and the baseline's day on the same requests is the
effect of that one rule. That difference is the day's ADVANTAGE (positive =
better than the baseline).

Q(state, other action) is the average advantage in that state. This is the
Q-learning update with discount 0 and a learning rate of 1/n (a plain
average). At test time the agent uses the other action only in states where
the average is clearly above zero, so it leaves the baseline only where the
evidence says it helps.
"""

import json
import math
import random

# ---- Decision 1: charging. The state is the robot's battery level.
CHARGE_LEVELS = ["under30", "30-50", "50-70", "70-90", "90+"]


def battery_level(battery):
    return ("under30" if battery < 30 else "30-50" if battery < 50 else
            "50-70" if battery < 70 else "70-90" if battery < 90 else "90+")


# ---- Decision 2: holding a request back (red requests are never held).
HOLD_STATES = [(urgency, robots, backlog)
               for urgency in ("yellow", "green")
               for robots in ("one", "two", "many")
               for backlog in ("none", "some")]


def encode_state(urgency, eligible, queue_behind):
    """
    urgency      : "yellow" or "green"
    eligible     : how many robots could take this request right now
    queue_behind : other requests waiting behind this one
    """
    robots = "one" if eligible == 1 else "two" if eligible == 2 else "many"
    backlog = "none" if queue_behind == 0 else "some"
    return (urgency, robots, backlog)


# ---- How a whole day is scored (lower cost is better)
UNFINISHED_PENALTY = 300.0   # an unfinished request counts as this many ticks
RED_WEIGHT = 2.0             # extra weight on the average RED response time


def day_cost(results):
    """
    One number for how a day went, from the dictionary run_simulation returns.
    Lower is better. Unfinished requests are charged UNFINISHED_PENALTY ticks each.
    """
    total = results["total"]
    unfinished = total - results["completed"]
    delivered_time = results["avg_delivery_time"] * results["completed"]
    per_request = (delivered_time + UNFINISHED_PENALTY * unfinished) / total
    red = results["avg_red_response_time"] or 0.0
    return per_request + RED_WEIGHT * red


class QAgent:
    def __init__(self, seed=0, min_visits=20, confidence=1.64):
        self.rng = random.Random(seed)        # its own dice, so training is repeatable
        self.min_visits = min_visits          # days of evidence needed before it will act in a state
        self.confidence = confidence          # standard errors above zero needed before acting
        self.stats = {}                       # state -> [times tried, average advantage, spread]

    def learn_day(self, tested_states, advantage):
        """
        tested_states : the state tested today, if the agent acted in it (else empty)
        advantage     : baseline's day cost minus today's day cost (positive = better)
        """
        if not tested_states:
            return                            # the agent never acted, so the day matched the baseline

        share = advantage / len(tested_states)
        for state in tested_states:
            n, mean, spread = self.stats.get(state, [0, 0.0, 0.0])
            n += 1
            delta = share - mean
            mean += delta / n                 # the average advantage so far
            spread += delta * (share - mean)  # running sum of squared differences
            self.stats[state] = [n, mean, spread]

    def deviation_looks_good(self, state):
        """True only if acting in this state has been tried enough and clearly beats the baseline."""
        n, mean, spread = self.stats.get(state, [0, 0.0, 0.0])
        if n < max(2, self.min_visits):
            return False
        standard_error = math.sqrt(spread / (n - 1) / n)
        return mean - self.confidence * standard_error > 0

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"|".join(state): values for state, values in self.stats.items()}, f, indent=2)

    def load(self, path):
        with open(path) as f:
            self.stats = {tuple(key.split("|")): values for key, values in json.load(f).items()}