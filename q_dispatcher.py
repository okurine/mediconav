"""
Dispatchers used in the experiments. Every dispatcher has:

    choose_robot(request, robots, queue_behind, now) -> a robot, or None to wait
    end_day()

A dispatcher may also have handle_idle_charging(robots, pending_requests). If it
does, the simulation uses it instead of the default charging rule.

    NearestDispatcher     the baseline: nearest eligible robot, original charging rule
    TopUpDispatcher       baseline plus a hand-written rule: top up idle robots below 90%
    QChargingDispatcher   baseline plus a LEARNED top-up rule (the main result)
    QHoldDispatcher       baseline plus a LEARNED rule for holding routine requests back
"""

import dispatcher as baseline
from pathfinding import path_length, find_path, GRID
from q_agent import encode_state, battery_level, CHARGE_LEVELS, HOLD_STATES

HOLD_LIMIT = 20          # never hold the same request longer than this many ticks
TOP_UP_BELOW = 90.0      # the hand-written rule tops up idle robots below this battery level


def ranked_candidates(request, robots):
    """Robots that can finish this request, nearest first (ties: lower robot ID).
    Same eligibility and ordering as the baseline, so the first one is the baseline's choice."""
    ranked = []
    for robot in robots:
        if not baseline.can_complete_request(robot, request):
            continue
        distance = path_length(tuple(robot.position), tuple(request.pickup))
        ranked.append((distance, robot.robot_id, robot))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return ranked


class NearestDispatcher:
    """The baseline: nearest eligible robot, and the original charging rule."""

    def choose_robot(self, request, robots, queue_behind=0, now=0):
        return baseline.choose_robot(request, robots)

    def end_day(self):
        pass


# ---------------------------------------------------------------- charging

def go_charge_if_possible(robot):
    """Send an idle robot to the nearest charger, if it has the battery to get there."""
    option = baseline.nearest_charger(robot.position)
    if option and robot.battery >= option[1] * robot.battery_per_move + baseline.BATTERY_RESERVE:
        robot.send_to_charger(option[0])
        robot.set_path(find_path(GRID, tuple(robot.position), option[0]))
        return True
    return False


class ChargingDispatcher(NearestDispatcher):
    """
    Picks robots exactly like the baseline. Adds a top-up rule to the charging:
    when nothing is waiting, an idle robot may go to charge. Subclasses decide which.
    """

    def __init__(self):
        self.decisions = 0        # idle robots looked at while nothing was waiting
        self.real_choices = 0     # of those, how many were below 100% battery
        self.deviations = 0       # top-up trips started
        self.acted_today = False
        self.day_finished = False

    def should_top_up(self, robot):
        return False

    def handle_idle_charging(self, robots, pending_requests=None):
        started = baseline.handle_idle_charging(robots, pending_requests)    # the original rule first
        if list(pending_requests or []):
            return started                                                   # only top up when nothing waits
        for robot in robots:
            if robot.status != "available" or robot.assigned_request is not None or robot in started:
                continue
            self.decisions += 1
            if robot.battery < 100.0:
                self.real_choices += 1
            if self.should_top_up(robot) and go_charge_if_possible(robot):
                started.append(robot)
                self.deviations += 1
                self.acted_today = True
        return started

    def end_day(self):
        self.day_finished = True


class TopUpDispatcher(ChargingDispatcher):
    """Hand-written comparison rule: top up when idle and below `threshold` battery."""

    def __init__(self, threshold=TOP_UP_BELOW):
        super().__init__()
        self.threshold = threshold

    def should_top_up(self, robot):
        return robot.battery < self.threshold


class QChargingDispatcher(ChargingDispatcher):
    """Learned top-up rule. The state is the robot's battery level."""

    def __init__(self, agent, explore=True, learn=True):
        super().__init__()
        self.agent = agent
        self.explore = explore        # True while training: one battery level is tested per day
        self.learn = learn            # False when testing
        self.target = (agent.rng.choice(CHARGE_LEVELS),) if explore else None

    def should_top_up(self, robot):
        state = (battery_level(robot.battery),)
        if self.explore:
            return state == self.target                      # today's experiment
        return self.agent.deviation_looks_good(state)        # only where the evidence is clear

    def learn_from_day(self, advantage):
        """Call after the day, with (the baseline's day cost minus this day's cost)."""
        if self.learn:
            self.agent.learn_day([self.target] if self.acted_today else [], advantage)


# ---------------------------------------------------------------- holding requests back

class QHoldDispatcher:
    """
    Learned rule for holding a routine (yellow or green) request back so that a
    robot stays free for a red one. Robots are chosen like the baseline.
    """

    def __init__(self, agent, explore=True, learn=True):
        self.agent = agent
        self.explore = explore        # True while training: one situation is tested per day
        self.learn = learn            # False when testing
        self.target = agent.rng.choice(HOLD_STATES) if explore else None
        self.acted_today = False
        self.hold_ticks = {}          # request id -> ticks it has been held
        self.decisions = 0
        self.real_choices = 0         # decisions where holding was possible
        self.deviations = 0           # decisions where it held the request back
        self.day_finished = False

    def choose_robot(self, request, robots, queue_behind=0, now=0):
        candidates = ranked_candidates(request, robots)      # nearest first
        if not candidates:
            return None

        self.decisions += 1
        nearest = candidates[0][2]

        if request.urgency.value == "red":
            return nearest                                   # an urgent request is never held

        self.real_choices += 1
        state = encode_state(request.urgency.value, len(candidates), queue_behind)

        if self.explore:
            hold = (state == self.target)
        else:
            hold = self.agent.deviation_looks_good(state)

        waited = self.hold_ticks.get(request.request_id, 0)
        if hold and waited < HOLD_LIMIT:
            self.hold_ticks[request.request_id] = waited + 1
            self.deviations += 1
            self.acted_today = True
            return None                                      # keep the robots free for now
        return nearest

    def learn_from_day(self, advantage):
        if self.learn:
            self.agent.learn_day([self.target] if self.acted_today else [], advantage)

    def end_day(self):
        self.day_finished = True