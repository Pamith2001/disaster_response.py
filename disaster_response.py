import csv
import math
import os
import random
from collections import deque

SEED = 7          # fixed seed so the demo gives the same result every time
STEPS = 12        # number of simulated time steps (1 step = 1 hour)

# ---------------------------------------------------------------------------
# Dataset - loaded from CSV files in the "data" folder (kept separate from code)
#   data/locations.csv : affected areas
#       slope = landslide susceptibility (0..1), rainfall in mm, water_level in m
#   data/resources.csv : rescue resources available to the authority
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
LOCATIONS_FILE = os.path.join(DATA_DIR, "locations.csv")
RESOURCES_FILE = os.path.join(DATA_DIR, "resources.csv")


def load_locations(path=LOCATIONS_FILE):
    """Read the affected areas from the CSV file."""
    locations = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hazard = row["hazard"].strip().lower()
            if hazard not in ("flood", "landslide"):
                raise ValueError(f"{path}: hazard for {row['name']} must be 'flood' or 'landslide'")
            locations.append({
                "name": row["name"].strip(),
                "hazard": hazard,
                "population": int(row["population"]),
                "slope": float(row["slope"]),
                "rainfall": float(row["rainfall"]),
                "water_level": float(row["water_level"]),
            })
    return locations


def load_resources(path=RESOURCES_FILE):
    """Read the available rescue resources from the CSV file."""
    resources = {"rescue_teams": 0, "boats": 0, "ambulances": 0}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["resource"].strip()
            if name not in resources:
                raise ValueError(f"{path}: unknown resource '{name}' "
                                 "(use rescue_teams, boats or ambulances)")
            resources[name] = int(row["units"])
    return resources


# Filled from the CSV files when the program starts (see main())
LOCATIONS = []
RESOURCES = {}

# How much one unit of each resource can do in one time step
TEAM_RESCUE_RATE = 6      # people rescued per rescue team per step
BOAT_RESCUE_RATE = 8      # people rescued per boat per step
AMBULANCE_RATE = 4        # injured people treated per ambulance per step

# Flood model
RAIN_RUNOFF_LIMIT = 100   # rainfall (mm) the ground can absorb; more than this raises the water
DRAIN_RATE = 0.25         # 25% of the flood water drains away every hour


# ---------------------------------------------------------------------------
# Environment (the simulated disaster)
# ---------------------------------------------------------------------------
class Environment:
    def __init__(self):
        self.rng = random.Random(SEED)
        self.locs = {}
        for d in LOCATIONS:
            loc = dict(d)
            loc.update(trapped=0, injured=0, rescued=0, treated=0)
            self.locs[d["name"]] = loc

    def update(self, step, assignments):
        """Advance the simulation by one step."""
        for loc in self.locs.values():
            # 1. Rescue work done by resources dispatched in the previous step
            a = assignments.get(loc["name"], {})
            capacity = a.get("rescue_teams", 0) * TEAM_RESCUE_RATE + a.get("boats", 0) * BOAT_RESCUE_RATE
            saved = min(loc["trapped"], capacity)
            loc["trapped"] -= saved
            loc["rescued"] += saved
            treated = min(loc["injured"], a.get("ambulances", 0) * AMBULANCE_RATE)
            loc["injured"] -= treated
            loc["treated"] += treated

            # 2. Weather: the storm builds for the first half, then eases off
            trend = 35 if step <= STEPS // 2 else -45
            loc["rainfall"] = max(0.0, loc["rainfall"] + trend + self.rng.uniform(-25, 25))
            if loc["hazard"] == "flood":
                # heavy rain raises the water, and a part of it drains away every hour
                inflow = max(0.0, loc["rainfall"] - RAIN_RUNOFF_LIMIT) / 200
                drained = DRAIN_RATE * loc["water_level"]
                loc["water_level"] = max(0.0, loc["water_level"] + inflow - drained)
                danger = loc["water_level"] >= 1.5
            else:
                danger = loc["rainfall"] * loc["slope"] >= 110

            # 3. New casualties while the area is in danger
            if danger:
                loc["trapped"] += self.rng.randint(5, 20)
                loc["injured"] += self.rng.randint(1, 6)

    def sensor_readings(self):
        """What the sensors report (a copy, so agents cannot change the world directly)."""
        return [dict(loc) for loc in self.locs.values()]


# ---------------------------------------------------------------------------
# Messaging infrastructure
# ---------------------------------------------------------------------------
class Message:
    def __init__(self, sender, receiver, performative, content, info=""):
        self.sender = sender
        self.receiver = receiver
        self.performative = performative
        self.content = content
        self.info = info

    def __str__(self):
        return f"[{self.sender} -> {self.receiver}] {self.performative}: {self.info}"


class MessageBus:
    def __init__(self, verbose=True):
        self.agents = {}
        self.queue = deque()
        self.count = 0
        self.verbose = verbose

    def register(self, agent):
        self.agents[agent.name] = agent
        agent.bus = self

    def send(self, msg):
        self.queue.append(msg)
        self.count += 1
        if self.verbose:
            print("   MSG", msg)

    def run(self):
        """Deliver messages until no agent has anything more to say."""
        while self.queue:
            msg = self.queue.popleft()
            self.agents[msg.receiver].handle(msg)


class Agent:
    def __init__(self, name):
        self.name = name
        self.bus = None

    def send(self, receiver, performative, content, info=""):
        self.bus.send(Message(self.name, receiver, performative, content, info))

    def handle(self, msg):
        pass


# ---------------------------------------------------------------------------
# Agent 1: Monitoring Agent - detects emergencies (rule-based perception)
# ---------------------------------------------------------------------------
class MonitoringAgent(Agent):
    def __init__(self, env):
        super().__init__("MonitoringAgent")
        self.env = env
        self.alerted = set()

    @staticmethod
    def is_emergency(r):
        # Early-warning rules (a little below the real danger level)
        if r["trapped"] > 0 or r["injured"] > 0:
            return True
        if r["hazard"] == "flood":
            return r["water_level"] >= 1.2 or r["rainfall"] >= 180
        return r["rainfall"] * r["slope"] >= 90

    def step(self):
        for r in self.env.sensor_readings():
            if self.is_emergency(r):
                self.alerted.add(r["name"])
                self.send("AnalysisAgent", "INFORM", {"type": "ALERT", "reading": r},
                          f"ALERT {r['name']} ({r['hazard']}) rain={r['rainfall']:.0f}mm "
                          f"level={r['water_level']:.1f}m trapped={r['trapped']} injured={r['injured']}")
            elif r["name"] in self.alerted:
                self.alerted.discard(r["name"])
                self.send("AnalysisAgent", "INFORM", {"type": "ALL_CLEAR", "name": r["name"]},
                          f"ALL_CLEAR {r['name']}")
        self.send("AnalysisAgent", "INFORM", {"type": "SCAN_COMPLETE"}, "scan complete")


# ---------------------------------------------------------------------------
# Agent 2: Analysis Agent - risk reasoning, prioritisation, need prediction
# ---------------------------------------------------------------------------
def risk_score(r):
    """Weighted risk score 0..100 = hazard (35%) + human impact (45%) + exposure (20%)."""
    rain = min(r["rainfall"] / 250, 1)
    if r["hazard"] == "flood":
        hazard = 0.6 * min(r["water_level"] / 3, 1) + 0.4 * rain
    else:
        hazard = 0.5 * r["slope"] + 0.5 * rain
    impact = 0.7 * min(r["trapped"] / 40, 1) + 0.3 * min(r["injured"] / 15, 1)
    exposure = min(r["population"] / 30000, 1)
    return round(100 * (0.35 * hazard + 0.45 * impact + 0.20 * exposure), 1)


def severity(score):
    if score >= 60:
        return "CRITICAL"
    if score >= 45:
        return "HIGH"
    if score >= 30:
        return "MEDIUM"
    return "LOW"


def estimate_needs(r, score):
    """Predict how many units of each resource the location needs."""
    needs = {"rescue_teams": 0, "boats": 0, "ambulances": 0}
    if r["hazard"] == "flood":
        needs["boats"] = math.ceil(r["trapped"] / BOAT_RESCUE_RATE)
    else:
        needs["rescue_teams"] = math.ceil(r["trapped"] / TEAM_RESCUE_RATE)
    needs["ambulances"] = math.ceil(r["injured"] / AMBULANCE_RATE)
    # Pre-position one rescue team where risk is high but no casualties yet
    if score >= 45 and sum(needs.values()) == 0:
        needs["rescue_teams"] = 1
    return needs


class AnalysisAgent(Agent):
    NEGOTIATION_GAP = 15   # minimum score difference to agree to move resources

    def __init__(self):
        super().__init__("AnalysisAgent")
        self.active = {}
        self.scores = {}

    def handle(self, msg):
        c = msg.content
        if c["type"] == "ALERT":
            self.active[c["reading"]["name"]] = c["reading"]
        elif c["type"] == "ALL_CLEAR":
            self.active.pop(c["name"], None)
        elif c["type"] == "SCAN_COMPLETE":
            self.send_priorities()
        elif c["type"] == "REALLOCATE":
            self.decide_reallocation(c)

    def send_priorities(self):
        plan = []
        for r in self.active.values():
            s = risk_score(r)
            plan.append({"name": r["name"], "score": s, "severity": severity(s),
                         "needs": estimate_needs(r, s)})
        plan.sort(key=lambda p: -p["score"])
        self.scores = {p["name"]: p["score"] for p in plan}

        if plan:
            print("   Priority ranking (AnalysisAgent):")
            for i, p in enumerate(plan, 1):
                n = p["needs"]
                print(f"     {i}. {p['name']:<10} score={p['score']:>5}  {p['severity']:<8} "
                      f"needs: teams={n['rescue_teams']} boats={n['boats']} amb={n['ambulances']}")
        self.send("ResourceAgent", "INFORM", {"type": "PRIORITY_LIST", "plan": plan},
                  f"priority list with {len(plan)} location(s)")

    def decide_reallocation(self, c):
        gap = self.scores.get(c["to"], 0) - self.scores.get(c["from"], 0)
        if gap >= self.NEGOTIATION_GAP:
            self.send("ResourceAgent", "ACCEPT_PROPOSAL", c,
                      f"move {c['amount']} {c['resource']} {c['from']}->{c['to']} (score gap {gap:.1f})")
        else:
            self.send("ResourceAgent", "REJECT_PROPOSAL", c,
                      f"keep {c['resource']} at {c['from']} (score gap only {gap:.1f})")


# ---------------------------------------------------------------------------
# Agent 3: Resource Agent - allocation decisions and negotiation
# ---------------------------------------------------------------------------
class ResourceAgent(Agent):
    def __init__(self):
        super().__init__("ResourceAgent")
        self.pool = dict(RESOURCES)
        self.assigned = {}      # location -> {resource: units}
        self.plan = {}

    def handle(self, msg):
        c = msg.content
        if msg.performative == "INFORM" and c["type"] == "PRIORITY_LIST":
            self.allocate(c["plan"])
        elif msg.performative == "ACCEPT_PROPOSAL":
            self.move(c)

    def allocate(self, plan):
        self.plan = {p["name"]: p for p in plan}

        # 1. Release resources that are no longer needed
        for name in list(self.assigned):
            needs = self.plan.get(name, {}).get("needs", {})
            for res, units in self.assigned[name].items():
                extra = units - needs.get(res, 0)
                if extra > 0:
                    self.assigned[name][res] -= extra
                    self.pool[res] += extra
                    print(f"   ResourceAgent: released {extra} {res} from {name}")
            self.assigned[name] = {r: u for r, u in self.assigned[name].items() if u > 0}
            if not self.assigned[name]:
                del self.assigned[name]

        # 2. Allocate in priority order (greedy, highest risk first)
        proposed = set()        # donors already asked this round
        for p in plan:
            a = self.assigned.setdefault(p["name"], {})
            for res, need in p["needs"].items():
                short = need - a.get(res, 0)
                give = min(short, self.pool[res])
                if give > 0:
                    a[res] = a.get(res, 0) + give
                    self.pool[res] -= give
                    short -= give
                    print(f"   ResourceAgent: dispatched {give} {res} to {p['name']}")
                # 3. Shortage at a CRITICAL location -> negotiate a reallocation
                if short > 0 and p["severity"] == "CRITICAL":
                    donor = self.find_donor(res, p["name"], proposed)
                    if donor:
                        proposed.add((donor, res))
                        amount = min(short, self.assigned[donor][res])
                        self.send("AnalysisAgent", "PROPOSE",
                                  {"type": "REALLOCATE", "resource": res, "amount": amount,
                                   "from": donor, "to": p["name"]},
                                  f"take {amount} {res} from {donor} for {p['name']}?")
                    else:
                        print(f"   ResourceAgent: SHORTAGE of {short} {res} at {p['name']} (no donor)")
            if not a:
                del self.assigned[p["name"]]

    def find_donor(self, res, target, proposed):
        """Lowest-priority non-critical location that holds this resource."""
        candidates = [n for n, a in self.assigned.items()
                      if n != target and a.get(res, 0) > 0 and (n, res) not in proposed
                      and self.plan.get(n, {}).get("severity") != "CRITICAL"]
        if not candidates:
            return None
        return min(candidates, key=lambda n: self.plan[n]["score"])

    def move(self, c):
        src = self.assigned.get(c["from"], {})
        amount = min(c["amount"], src.get(c["resource"], 0))
        if amount <= 0:
            return
        src[c["resource"]] -= amount
        if src[c["resource"]] == 0:
            del src[c["resource"]]
        if not src:
            self.assigned.pop(c["from"], None)
        dst = self.assigned.setdefault(c["to"], {})
        dst[c["resource"]] = dst.get(c["resource"], 0) + amount
        print(f"   ResourceAgent: REALLOCATED {amount} {c['resource']} {c['from']} -> {c['to']}")

    def report(self):
        print("   Current deployment:")
        if not self.assigned:
            print("     (none)")
        for name, a in self.assigned.items():
            print(f"     {name:<10} {a}")
        print(f"   Free in depot: {self.pool}")


# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------
def main():
    global LOCATIONS, RESOURCES
    try:
        LOCATIONS = load_locations()
        RESOURCES = load_resources()
    except (OSError, KeyError, ValueError) as err:
        print(f"Could not read the CSV data files: {err}")
        return

    env = Environment()
    bus = MessageBus(verbose=True)
    monitor = MonitoringAgent(env)
    analysis = AnalysisAgent()
    resource = ResourceAgent()
    for agent in (monitor, analysis, resource):
        bus.register(agent)

    print("=" * 78)
    print(" INTELLIGENT DISASTER RESPONSE AND EMERGENCY COORDINATION SYSTEM")
    print(" Agents: MonitoringAgent, AnalysisAgent, ResourceAgent")
    print(f" Resources: {RESOURCES}")
    print("=" * 78)

    for step in range(1, STEPS + 1):
        print(f"\n--------------------------- TIME STEP {step} (hour {step}) ---------------------------")
        env.update(step, resource.assigned)   # world changes, deployed teams do their work
        monitor.step()                        # agent 1 perceives and sends alerts
        bus.run()                             # agents 2 and 3 react through messages
        resource.report()

    print("\n" + "=" * 78)
    print(" FINAL SUMMARY")
    print("=" * 78)
    print(f" {'Location':<10} {'Hazard':<10} {'Rescued':>8} {'Treated':>8} {'Still trapped':>14} {'Still injured':>14}")
    tot_r = tot_t = 0
    for loc in env.locs.values():
        print(f" {loc['name']:<10} {loc['hazard']:<10} {loc['rescued']:>8} {loc['treated']:>8} "
              f"{loc['trapped']:>14} {loc['injured']:>14}")
        tot_r += loc["rescued"]
        tot_t += loc["treated"]
    print(f"\n Total people rescued: {tot_r}   Total injured treated: {tot_t}")
    print(f" Total messages exchanged between agents: {bus.count}")


if __name__ == "__main__":
    main()
