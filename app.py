import contextlib
import copy
import io
import os

import pandas as pd
import streamlit as st

import disaster_response as dr

st.set_page_config(page_title="Disaster Response System", layout="wide")

DEFAULTS = {"seed": 7, "steps": 12, "gap": 15}


def csv_version():
    """Changes whenever a CSV file is edited, so the app reloads the data."""
    return tuple(os.path.getmtime(f) for f in (dr.LOCATIONS_FILE, dr.RESOURCES_FILE))


# Load the dataset from the CSV files in the "data" folder
try:
    locations_data = dr.load_locations()
    resources_data = dr.load_resources()
except (OSError, KeyError, ValueError) as err:
    st.error(f"Could not read the CSV data files: {err}")
    st.stop()


# ---------------------------------------------------------------------------
# Run the multi-agent simulation and record what happens in every hour
# ---------------------------------------------------------------------------
@st.cache_data
def run_simulation(seed, steps, teams, boats, ambulances, gap, data_version):
    # settings used by the agents in disaster_response.py
    dr.LOCATIONS = dr.load_locations()
    dr.SEED = seed
    dr.STEPS = steps
    dr.RESOURCES = {"rescue_teams": teams, "boats": boats, "ambulances": ambulances}
    dr.AnalysisAgent.NEGOTIATION_GAP = gap

    env = dr.Environment()
    bus = dr.MessageBus(verbose=True)
    monitor = dr.MonitoringAgent(env)
    analysis = dr.AnalysisAgent()
    resource = dr.ResourceAgent()
    for agent in (monitor, analysis, resource):
        bus.register(agent)

    # record every message the agents send to each other
    messages = []
    hour = {"now": 0}
    bus_send = bus.send

    def recording_send(msg):
        messages.append({"Hour": hour["now"], "From": msg.sender, "To": msg.receiver,
                         "Performative": msg.performative, "Message": msg.info})
        bus_send(msg)

    bus.send = recording_send

    history = []
    for step in range(1, steps + 1):
        hour["now"] = step
        console = io.StringIO()
        with contextlib.redirect_stdout(console):
            env.update(step, resource.assigned)
            readings = env.sensor_readings()
            monitor.step()
            bus.run()
            resource.report()
        history.append({
            "step": step,
            "readings": readings,
            "alerted": sorted(monitor.alerted),
            "plan": sorted(copy.deepcopy(list(resource.plan.values())), key=lambda p: -p["score"]),
            "assigned": copy.deepcopy(resource.assigned),
            "pool": dict(resource.pool),
            "console": console.getvalue(),
        })

    return history, messages, env.sensor_readings(), bus.count


def severity_colour(value):
    colours = {"CRITICAL": "#f4b6b6", "HIGH": "#fbd5a5", "MEDIUM": "#fff2a8", "LOW": "#cfe8c4"}
    return f"background-color: {colours.get(value, '')}"


# ---------------------------------------------------------------------------
# Sidebar - simulation settings
# ---------------------------------------------------------------------------
st.sidebar.header("Simulation settings")
seed = st.sidebar.number_input("Random seed", 0, 9999, DEFAULTS["seed"],
                               help="The same seed always gives the same disaster.")
steps = st.sidebar.slider("Hours to simulate", 4, 24, DEFAULTS["steps"])
st.sidebar.subheader("Rescue resources")
st.sidebar.caption("Starting values come from data/resources.csv")
teams = st.sidebar.slider("Rescue teams", 0, max(15, resources_data["rescue_teams"]), resources_data["rescue_teams"])
boats = st.sidebar.slider("Boats", 0, max(15, resources_data["boats"]), resources_data["boats"])
ambulances = st.sidebar.slider("Ambulances", 0, max(15, resources_data["ambulances"]), resources_data["ambulances"])
st.sidebar.subheader("Negotiation")
gap = st.sidebar.slider("Minimum score gap to move resources", 0, 40, DEFAULTS["gap"],
                        help="The Analysis Agent accepts a reallocation only if the "
                             "critical location's risk score is at least this much higher.")

history, messages, final, msg_count = run_simulation(seed, steps, teams, boats, ambulances, gap, csv_version())
msg_df = pd.DataFrame(messages)

# ---------------------------------------------------------------------------
# Header and overall results
# ---------------------------------------------------------------------------
st.title("Intelligent Disaster Response and Emergency Coordination System")
st.write("A multi-agent system with three cooperating agents: the **Monitoring Agent** detects "
         "emergencies, the **Analysis Agent** prioritises affected locations, and the "
         "**Resource Agent** allocates rescue resources and negotiates reallocation.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("People rescued", sum(l["rescued"] for l in final))
c2.metric("Injured treated", sum(l["treated"] for l in final))
c3.metric("Still trapped", sum(l["trapped"] for l in final))
c4.metric("Still injured", sum(l["injured"] for l in final))
c5.metric("Agent messages", msg_count)

tab_hour, tab_results, tab_data, tab_about = st.tabs(["Hour by hour", "Final results", "Dataset (CSV)", "How it works"])

# ---------------------------------------------------------------------------
# Tab 1 - hour by hour view
# ---------------------------------------------------------------------------
with tab_hour:
    h = st.slider("Select hour", 1, steps, min(7, steps))
    rec = history[h - 1]

    st.subheader("1. Sensor readings (Monitoring Agent)")
    st.dataframe(pd.DataFrame([{
        "District": r["name"],
        "Hazard": r["hazard"],
        "Rainfall (mm)": round(r["rainfall"]),
        "Water level (m)": round(r["water_level"], 1),
        "Trapped": r["trapped"],
        "Injured": r["injured"],
        "Alert": "YES" if r["name"] in rec["alerted"] else "no",
    } for r in rec["readings"]]), hide_index=True, width="stretch")

    st.subheader("2. Priority ranking (Analysis Agent)")
    if rec["plan"]:
        plan_df = pd.DataFrame([{
            "Rank": i,
            "District": p["name"],
            "Risk score": p["score"],
            "Severity": p["severity"],
            "Boats needed": p["needs"]["boats"],
            "Teams needed": p["needs"]["rescue_teams"],
            "Ambulances needed": p["needs"]["ambulances"],
        } for i, p in enumerate(rec["plan"], 1)])
        st.dataframe(plan_df.style.map(severity_colour, subset=["Severity"]).format({"Risk score": "{:.1f}"}),
                     hide_index=True, width="stretch")
    else:
        st.info("No emergencies detected in this hour.")

    st.subheader("3. Messages between agents")
    hour_msgs = msg_df[msg_df["Hour"] == h].drop(columns="Hour") if not msg_df.empty else msg_df
    a, b, c = st.columns(3)
    a.metric("Proposals sent", int((hour_msgs["Performative"] == "PROPOSE").sum()) if len(hour_msgs) else 0)
    b.metric("Accepted", int((hour_msgs["Performative"] == "ACCEPT_PROPOSAL").sum()) if len(hour_msgs) else 0)
    c.metric("Rejected", int((hour_msgs["Performative"] == "REJECT_PROPOSAL").sum()) if len(hour_msgs) else 0)
    st.dataframe(hour_msgs, hide_index=True, width="stretch")

    st.subheader("4. Resource deployment (Resource Agent)")
    left, right = st.columns([3, 1])
    with left:
        if rec["assigned"]:
            st.dataframe(pd.DataFrame([{
                "District": name,
                "Rescue teams": a.get("rescue_teams", 0),
                "Boats": a.get("boats", 0),
                "Ambulances": a.get("ambulances", 0),
            } for name, a in rec["assigned"].items()]), hide_index=True, width="stretch")
        else:
            st.info("No resources deployed.")
    with right:
        st.write("**Free in depot**")
        st.write(f"Rescue teams: {rec['pool']['rescue_teams']}")
        st.write(f"Boats: {rec['pool']['boats']}")
        st.write(f"Ambulances: {rec['pool']['ambulances']}")

    with st.expander("Console output for this hour"):
        st.code(rec["console"], language="text")

# ---------------------------------------------------------------------------
# Tab 2 - final results
# ---------------------------------------------------------------------------
with tab_results:
    st.subheader(f"Final summary after {steps} hours")
    summary = pd.DataFrame([{
        "Location": l["name"], "Hazard": l["hazard"], "Rescued": l["rescued"],
        "Treated": l["treated"], "Still trapped": l["trapped"], "Still injured": l["injured"],
    } for l in final])
    total = summary[["Rescued", "Treated", "Still trapped", "Still injured"]].sum()
    summary.loc[len(summary)] = ["Total", "", *total.tolist()]
    st.dataframe(summary, hide_index=True, width="stretch")

    trapped = pd.DataFrame([{r["name"]: r["trapped"] for r in rec["readings"]} for rec in history],
                           index=pd.Index(range(1, steps + 1), name="Hour"))
    left, right = st.columns(2)
    with left:
        st.write("**People waiting for rescue (trapped) each hour**")
        st.line_chart(trapped)
    with right:
        st.write("**People rescued by location**")
        st.bar_chart(summary.iloc[:-1].set_index("Location")["Rescued"])

    st.subheader("Negotiation between agents")
    if not msg_df.empty:
        counts = msg_df["Performative"].value_counts()
        n1, n2, n3 = st.columns(3)
        n1.metric("Reallocation proposals", int(counts.get("PROPOSE", 0)))
        n2.metric("Accepted", int(counts.get("ACCEPT_PROPOSAL", 0)))
        n3.metric("Rejected", int(counts.get("REJECT_PROPOSAL", 0)))
        st.dataframe(msg_df[msg_df["Performative"].isin(["PROPOSE", "ACCEPT_PROPOSAL", "REJECT_PROPOSAL"])],
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Tab 3 - the CSV dataset
# ---------------------------------------------------------------------------
with tab_data:
    st.write("The system's data is stored in CSV files in the **data** folder, separate from the "
             "Python code. Edit the files in Excel or a text editor and refresh this page to use the new data.")
    st.subheader("Affected locations (data/locations.csv)")
    st.dataframe(pd.DataFrame(locations_data), hide_index=True, width="stretch")
    st.subheader("Rescue resources (data/resources.csv)")
    st.dataframe(pd.DataFrame([{"resource": k, "units": v} for k, v in resources_data.items()]),
                 hide_index=True, width="content")

# ---------------------------------------------------------------------------
# Tab 4 - explanation
# ---------------------------------------------------------------------------
with tab_about:
    here = os.path.dirname(os.path.abspath(__file__))
    arch = os.path.join(here, "figures", "fig1_architecture.png")
    if os.path.exists(arch):
        st.image(arch, caption="System architecture", width=700)

    st.markdown("""
### The three agents

| Agent | What it does |
|---|---|
| **Monitoring Agent** | Reads the simulated sensors (rainfall, water level, trapped and injured people) and sends an ALERT when an area crosses the early-warning rules. |
| **Analysis Agent** | Calculates a risk score for each alerted area, ranks the areas, sets the severity level and predicts the resources each one needs. It also accepts or rejects reallocation proposals. |
| **Resource Agent** | Sends rescue teams, boats and ambulances to the highest-risk areas first. When a CRITICAL area is short, it proposes taking resources from a lower-priority area. |

### Risk score

**Risk = 100 × (0.35 × Hazard + 0.45 × Human impact + 0.20 × Exposure)**

| Score | 60 and above | 45 – 59 | 30 – 44 | below 30 |
|---|---|---|---|---|
| Severity | CRITICAL | HIGH | MEDIUM | LOW |

### Negotiation

The Analysis Agent accepts a reallocation only when the critical area's score is higher than the
donor area's score by at least the gap set in the sidebar (default 15). Otherwise it rejects it,
so resources are not moved back and forth for small differences.
""")
