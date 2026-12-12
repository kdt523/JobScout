"""Web UI: the same graph as the CLI. Its two pauses (questions, plan approval) become forms.

Run with: streamlit run streamlit_app.py
"""

import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout.brief import search_line
from scout.graph import build_graph
from scout.memory import Context, open_store, recall
from scout.render import to_markdown
from scout.state import initial_state

STEPS = {
    "assess_request": "Read the request",
    "clarify": "Got your answers",
    "plan_search": "Planned the search",
    "review_plan": "Plan reviewed",
    "fetch_postings": "Searched job postings",
    "broaden": "Too few postings: broadening the search",
    "extract_skills": "Read skills off the postings",
    "analyse_market": "Computed demand, pay and skills",
    "write_brief": "Wrote the brief",
}
EXAMPLES = ["Data Analyst, Bangalore", "Engineer, Texas", "Nurse, London"]

st.set_page_config(page_title="Talent Market Scout", page_icon=":material/travel_explore:")


@st.cache_resource
def preferences_store():
    """One Store for every session, so a client's preferences carry over between visits."""
    return open_store()


ss = st.session_state
ss.setdefault("messages", [])  # the conversation: {"id", "role", "content", "steps"?, "brief"?, "postings"?}
ss.setdefault("pause", None)   # what the graph is waiting for: {"questions": [...]} or {"plan": {...}}
ss.setdefault("pending", None)  # graph input queued by a form, run in the script body below


def say(role: str, content: str, **extra) -> None:
    ss.messages.append({"id": uuid.uuid4().hex, "role": role, "content": content, **extra})


def start(request: str) -> None:
    """A new request gets a fresh graph and thread; long-term memory lives in the shared Store."""
    ss.graph = build_graph(store=preferences_store())
    ss.config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    ss.messages, ss.pause = [], None
    say("user", request)
    ss.pending = initial_state(request, review_plan=ss.review)


def answer_questions(questions: list[str], form: str) -> None:
    answers = [ss[f"{form}_{i}"] for i in range(len(questions))]
    say("user", "\n".join(f"- {q} → **{a or '(no answer)'}**" for q, a in zip(questions, answers)))
    ss.pending, ss.pause = Command(resume=answers), None


def review(approve: bool, form: str) -> None:
    change = ss[f"{form}_change"].strip()
    say("user", "Approved the plan." if approve or not change else f"Change the plan: {change}")
    ss.pending, ss.pause = Command(resume="yes" if approve or not change else change), None


def step_detail(node: str, update: dict) -> str:
    if node == "plan_search" and update.get("plan"):
        p = update["plan"]
        return f"{' / '.join(p.titles)} in {p.where} ({p.country or 'no data'}), last {p.max_days_old} days"
    if node == "fetch_postings":
        return "\n".join(f"- {search_line(s)}" for s in update.get("searches", [])) or "No new search needed."
    return ""


def run(graph_input) -> None:
    """Stream the graph until it ends or pauses, showing each finished step."""
    steps = []
    with st.chat_message("assistant"):
        with st.status(":shimmer[Working]", type="compact") as status:
            try:
                for chunk in ss.graph.stream(graph_input, ss.config, stream_mode="updates",
                                             context=Context(user_id=ss.client)):
                    for node, update in chunk.items():
                        if node == "__interrupt__":
                            ss.pause = update[0].value
                            continue
                        steps.append({"label": STEPS.get(node, node), "detail": step_detail(node, update or {})})
                        with status.status(steps[-1]["label"], type="step", state="complete"):
                            st.markdown(steps[-1]["detail"])
            except Exception as e:  # the graph handles API and model failures itself; this is the last guard
                status.update(label="Something went wrong", state="error")
                st.error(f"{type(e).__name__}: {e}", title="The run stopped")
                return
            status.update(label="Paused for your input" if ss.pause else "Done", state="complete")

    if ss.pause:
        say("assistant", "", steps=steps)
    else:
        values = ss.graph.get_state(ss.config).values
        say("assistant", "", steps=steps, brief=values["brief"], postings=values["postings"])
    st.rerun()  # redraw from history, with the form for the pause if there is one


def show(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        if steps := msg.get("steps"):
            with st.status("Steps", type="compact", state="complete"):
                for s in steps:
                    with st.status(s["label"], type="step", state="complete"):
                        st.markdown(s["detail"])
        if msg["content"]:
            st.markdown(msg["content"])
        if brief := msg.get("brief"):
            st.markdown(to_markdown(brief))
            with st.container(horizontal=True):
                st.download_button("brief.json", brief.model_dump_json(indent=2), "brief.json",
                                   icon=":material/data_object:", key=f"json_{msg['id']}")
                st.download_button("brief.md", to_markdown(brief), "brief.md",
                                   icon=":material/description:", key=f"md_{msg['id']}")
                st.download_button("postings.json", json.dumps(msg["postings"], indent=2, ensure_ascii=False),
                                   "postings.json", icon=":material/list:", key=f"postings_{msg['id']}")


# --- Sidebar: who the client is, and how the run behaves ---
with st.sidebar:
    st.text_input("Client", value="default", key="client", help="Preferences are remembered per client.")
    st.toggle("Review the search plan before searching", value=True, key="review")
    if saved := recall(preferences_store(), ss.client):
        st.caption("Remembered for this client: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in saved.items()))
    st.caption("On a free-tier model a run can pause for up to a minute while rate limits reset. "
               "Job data: [The Adzuna API](https://www.adzuna.co.uk).")

# --- Main: the conversation, then whatever the graph is waiting for ---
st.title("Talent market scout")
st.caption("A hiring request in, an evidence-backed market brief out: demand, pay, skills and a hiring outlook.")

prompt = st.chat_input("Hiring request, e.g. Data Analyst, Bangalore")
if not ss.messages and not prompt:
    prompt = st.pills("Try one", EXAMPLES, key="example")
if prompt:
    start(prompt)

for msg in ss.messages:
    show(msg)

form = f"pause_{len(ss.messages)}"  # a fresh form per pause, so earlier answers never carry over
if ss.pending is not None:
    graph_input, ss.pending = ss.pending, None
    run(graph_input)
elif ss.pause and "questions" in ss.pause:
    questions = ss.pause["questions"]
    with st.chat_message("assistant"):
        with st.form(form):
            st.markdown("A few questions before I search:")
            for i, q in enumerate(questions):
                st.text_input(q, key=f"{form}_{i}")
            st.form_submit_button("Continue", type="primary", icon=":material/send:",
                                  on_click=answer_questions, args=(questions, form))
elif ss.pause and "plan" in ss.pause:
    p = ss.pause["plan"]
    with st.chat_message("assistant"):
        with st.form(form):
            st.markdown("Here is the search plan. Approve it, or say what to change.")
            st.table([["Titles", " / ".join(p["titles"])], ["Location", f"{p['where']} ({p['country']})"],
                      ["Postings from the last", f"{p['max_days_old']} days"],
                      ["Aiming for", f"{p['target_postings']} relevant postings"]],
                     hide_header=True, hide_index=True, alt="The search plan the agent will run")
            st.text_input("Change (optional)", key=f"{form}_change",
                          placeholder="e.g. also search BI Analyst, last 60 days")
            with st.container(horizontal=True):
                st.form_submit_button("Approve and search", type="primary", icon=":material/check:",
                                      on_click=review, args=(True, form))
                st.form_submit_button("Revise the plan", icon=":material/edit:", on_click=review, args=(False, form))
