# MediCoNav

AI-based hospital delivery robot dispatch simulation. Six robots deliver medications, supplies and lab samples across a single-floor hospital grid. We compare a rule-based dispatcher with Q-learning agents, on days the agents never trained on.

## Project Motivation

Hospital logistics require timely delivery of medications, medical supplies and laboratory samples, particularly for emergency requests. MediCoNav investigates how AI-based pathfinding, intelligent dispatching and reinforcement learning can improve delivery efficiency, battery utilization and urgent request response times in a multi-robot hospital environment.

## Results at a glance

On 100 unseen test days, the learned charging agent against the original rule-based dispatcher (day cost: lower is better):

| Scenario | Original rule | Q-learning | Change | With traffic |
|---|---|---|---|---|
| normal | 53.99 | **45.97** | -15% | -12% |
| emergency_heavy | 55.68 | **47.80** | -14% | -11% |
| busy | 127.39 | 127.76 | no clear difference | no clear difference |

Urgent (RED) requests get 16 to 23% faster and average delivery time 7 to 9% faster. A hand-written rule ("top up idle robots below 90% battery") gets exactly the same result, so the agent learned the best simple rule; it did not beat it. Choosing *which* robot to send gave nothing to learn: the nearest robot is already best. Full experimental results and statistical comparisons are available in [Results Tables](report_assets/results_tables.md) and [Experimental Outputs](results/).

## How it works

- **Map and routes:** a 15 x 20 grid with walls, beds and lettered task locations. A* finds routes; distances come from a precomputed table.
- **Robots:** battery, charging, task phases and events. One time step = a moving robot moves one cell.
- **Requests:** three task types, three urgency levels (red, yellow, green) and three demand scenarios, generated with fixed random seeds. A priority queue serves red first, then yellow, then green.
- **Dispatching:** every dispatcher picks the nearest eligible robot (enough battery for the whole trip). They differ in *when idle robots charge*.
- **Learning:** one Q-learning agent learns when an idle robot should go to charge, using its battery level as the state. Each training day it tests one battery level against the baseline's day on the same requests, and keeps the levels that clearly help. A second experiment learns when to hold a routine request back for an urgent one.
- **Traffic (optional):** one moving robot per cell; blocked robots wait.

## Repository layout

| File | What it is |
|---|---|
| `environment.py` | Hospital map, legend, grid builder |
| `pathfinding.py` | A* routes and the distance table |
| `robot.py` | Robot state, battery, movement, events |
| `dispatcher.py` | Baseline: nearest eligible robot and the original charging rule |
| `delivery_requests.py` | Request class, urgency, priority queue, arrival schedule |
| `data_generator.py` | Scenarios, seeded request generation, train and test seeds |
| `simulation.py` | Runs one simulated day and returns the metrics; optional traffic |
| `q_agent.py` | The Q-learning agent and the day-cost score |
| `q_dispatcher.py` | The dispatchers: baseline, hand-written top-up rule, learned charging, learned hold |
| `train_q.py` | Trains an agent on simulated days |
| `evaluate.py` | Compares dispatchers on unseen test days |
| `compare_stats.py` | Paired statistics with 95% ranges |
| `make_report_assets.py` | Builds the report tables and figures |
| `check_integration.py` | Checks that the pieces fit together |
| `run_all_experiments.sh` | Reproduces every result |
| `report_assets/` | Experimental figures and result tables |
| `results/` | Training, evaluation and integration test outputs |
| `requirements.txt` | Python package dependencies |

## Map legend

| Symbol | Meaning |
|---|---|
| `X` | wall |
| `i` `w` `e` | ICU, ward and emergency beds |
| `I` `W` `E` | ICU, ward and emergency patient delivery locations |
| `P` | pharmacy (medication pickup) |
| `M` | medical supply pickup |
| `L` | lab dropoff |
| `N` | nurses station |
| `C` | robot charging station |

Coordinates are (row, column), rows 0 to 14 and columns 0 to 19.

## Scenarios

| Scenario | Requests | Mean gap | Red / yellow / green |
|---|---|---|---|
| normal | 20 | 10 steps | 15% / 35% / 50% |
| busy | 40 | 3 steps | 15% / 35% / 50% |
| emergency_heavy | 20 | 10 steps | 60% / 30% / 10% |

Task types: medication (pickup `P`, delivered to `E`, `I`, `W` or `N`), medical supplies (pickup `M`, same destinations), lab sample (pickup `E`, `I` or `W`, delivered to `L`).

## Metrics

- **Completed:** requests delivered out of requests generated.
- **Average delivery time:** arrival to delivery, for finished requests.
- **Average RED response time:** arrival to pickup, for red requests.
- **Day cost:** one score per day (lower is better): the average delivery time with 300 steps charged per unfinished request, plus twice the average RED response time.

## Setup and run

```bash
git clone https://github.com/okurine/mediconav.git
cd mediconav
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python3 environment.py        # print the labelled hospital map
python3 dispatcher.py         # the baseline dispatcher's own tests
python3 check_integration.py  # check that all the pieces fit together (about a minute)
```

Run everything and build the report tables and figures (about 45 minutes; keep the laptop plugged in and awake):

```bash
bash run_all_experiments.sh
```

Or one piece at a time:

```bash
python3 train_q.py --scenario normal --episodes 12000 --block 2000      # train the charging agent
python3 evaluate.py --scenarios normal                                  # original rule, hand-written rule, Q-learning
python3 compare_stats.py                                                # paired statistics

python3 train_q.py --scenario normal --episodes 12000 --block 2000 --traffic    # with traffic
python3 evaluate.py --scenarios normal --traffic
python3 compare_stats.py evaluation_charging_traffic.csv

python3 train_q.py --scenario normal --episodes 20000 --block 2000 --decision hold   # the hold experiment
python3 evaluate.py --scenarios normal --decision hold
```

Training and testing are seeded: training days use seeds 2000 to 21999 (each used once) and test days use seeds 1000 to 1099, so results are the same every run. Generated files (`q_table_*.json`, `training_*.csv`, `evaluation_*.csv`) are not committed.

## Key findings

- **A deadlock** between the charging rule and the dispatch loop left requests stuck on busy days. Fixing it raised busy-day completion from 91% to 100%.
- **Choosing which robot:** 20,000 training days found no situation where a robot other than the nearest helps.
- **Charging timing** is where time was lost. Topping up idle robots when nothing is waiting improves the combined score by 11 to 15%, and the learned agent finds this on its own.
- **Traffic** slows everything by 14 to 23%; the learned policy still helps by about the same amount.

## Limitations

- The learned policy matches a hand-written rule and does not beat it; the battery levels were chosen by us.
- Busy days show no gain, because robots are rarely idle.
- The estimator is closer to a Monte Carlo average than to textbook one-step Q-learning (discount 0, one experiment per day).
- The day-cost weights, demand numbers and battery settings are assumptions, not hospital data.
- The traffic rule is simple: robots wait rather than re-route, and parked robots do not block.

## AI Assistance

We used an AI assistant (Claude, by Anthropic) to add the optional traffic rule to the simulation, to debug a deadlock in the charging logic, to test and improve the agent against the baseline while our team designed the project, ran every experiment and checked the results.

## Contributors and Individual Contributions

| Team Member | Technical Contributions |
|---|---|
| Rishita Chawla | Robot implementation, battery management, charging mechanisms, baseline dispatcher and testing. |
| Pratap Yogesh Patil | Simulation controller, event logging, performance metrics, A* integration and Q-learning dispatcher integration. |
| Ella Xu | Hospital environment, grid representation, A* pathfinding, distance computation and reachability validation. |
| Thejaswini Srinivasan Manjula | Synthetic request generation, Q-learning agent, training, evaluation and charging optimization. |

## Project Management

The project was managed using GitHub Issues, pull requests and a GitHub Projects board to track individual responsibilities and development progress.

[GitHub Project Board](https://github.com/users/okurine/projects/3/views/1)

