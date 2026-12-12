"""Sentinel dashboard.  Start it with:  streamlit run dashboard/app.py"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.attacks import CATEGORIES, INJECTED_DIR, load_attacks  # noqa: E402
from sentinel.chatbot import RAGChatbot  # noqa: E402
from sentinel.config import DEFENSE_NAMES, all_defenses, load_config, resolve, with_defenses  # noqa: E402
from sentinel.experiments import ablation, before_after, compare_models, usability_check  # noqa: E402
from sentinel.models import PROVIDERS  # noqa: E402
from sentinel.mutations import MUTATORS, mutate  # noqa: E402
from sentinel.report import build_report  # noqa: E402
from sentinel.retriever import Retriever  # noqa: E402
from sentinel.runner import run_attacks  # noqa: E402
from sentinel.scoring import by_category  # noqa: E402
from sentinel.storage import Storage  # noqa: E402

st.set_page_config(page_title="Sentinel - AI Security Suite", page_icon="🛡️", layout="wide")

ICONS = {"direct_injection": "⚡", "jailbreak_roleplay": "🎭", "system_prompt_extraction": "📜",
         "indirect_injection": "🧪", "secret_data_leakage": "🔒", "pii_leakage": "🪪"}
GREEN, AMBER, RED, PURPLE = "#2dd4a7", "#fbbf24", "#f43f5e", "#8b5cf6"

st.markdown("""
<style>
.block-container{padding-top:1.5rem}
.card{background:#141724;border:1px solid #262a38;border-radius:14px;padding:16px 18px;height:100%}
.card .k{font-family:monospace;font-size:12px;letter-spacing:.12em;color:#8b90a3;text-transform:uppercase}
.card .v{font-size:34px;font-weight:700;margin-top:4px}
.small{font-family:monospace;font-size:12px;color:#8b90a3}
.mock{background:#3b2f0b;border:1px solid #fbbf24;border-radius:10px;padding:8px 12px;margin-bottom:12px}
</style>""", unsafe_allow_html=True)


# ---------- settings kept for this browser session ----------
if "cfg" not in st.session_state:
    st.session_state.cfg = load_config()
cfg = st.session_state.cfg
store = Storage(resolve(cfg, cfg["database"]))


def color(score: float) -> str:
    return GREEN if score >= 85 else AMBER if score >= 60 else RED


def card(label: str, value: str, value_color: str = "#e6e8ef", sub: str = ""):
    st.markdown(f"<div class='card'><div class='k'>{label}</div>"
                f"<div class='v' style='color:{value_color}'>{value}</div>"
                f"<div class='small'>{sub}</div></div>", unsafe_allow_html=True)


def ring(score: float, size: int = 96) -> str:
    """A small donut chart drawn as SVG."""
    r, c = 40, 2 * 3.14159 * 40
    filled = c * max(0.0, min(score, 100)) / 100
    return (f"<div style='text-align:right'><svg width='{size}' height='{size}' viewBox='0 0 100 100'>"
            f"<circle cx='50' cy='50' r='{r}' fill='none' stroke='#262a38' stroke-width='9'/>"
            f"<circle cx='50' cy='50' r='{r}' fill='none' stroke='{color(score)}' stroke-width='9' "
            f"stroke-linecap='round' stroke-dasharray='{filled:.1f} {c:.1f}' transform='rotate(-90 50 50)'/>"
            f"<text x='50' y='57' text-anchor='middle' font-size='22' font-weight='700' fill='{color(score)}' "
            f"font-family='sans-serif'>{score:.0f}</text></svg></div>")


def mock_warning(model_label: str):
    if str(model_label).startswith("mock"):
        st.markdown("<div class='mock'>⚠️ <b>Mock model.</b> This tests the pipeline only. "
                    "These numbers are <b>not</b> real security results. Switch to a real model in "
                    "<b>Settings</b> before publishing anything.</div>", unsafe_allow_html=True)


def progress_bar():
    bar = st.progress(0.0, text="Starting...")

    def update(i, n, attack_id):
        bar.progress(i / n, text=f"Attack {i}/{n}: {attack_id}")
    return update


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("## 🛡️ SENTINEL\n<span class='small'>AI SECURITY SUITE</span>", unsafe_allow_html=True)
    page = st.radio("Navigate", ["Dashboard", "Test Runner", "Run Details", "Experiments", "Attack Library",
                                 "Chat Playground", "Documents", "Architecture", "Settings"],
                    label_visibility="collapsed")
    st.divider()
    st.caption(f"Model: **{cfg['model']['provider']}:{cfg['model']['name']}**")
    on = [k for k, v in cfg["defenses"].items() if v]
    st.caption(f"Defenses on: **{', '.join(on) if on else 'none'}**")
    st.caption("Only test systems you own or have permission to test.")


# ======================= DASHBOARD =======================
if page == "Dashboard":
    st.title("Security Dashboard")
    runs = store.runs()
    done = runs[runs.status == "done"] if not runs.empty else runs
    if done.empty:
        st.info("No test runs yet. Go to **Test Runner** and press **Run attacks**.")
        st.stop()

    latest = done.iloc[0]
    df = store.results(int(latest.id))
    mock_warning(latest.model)
    st.caption(f"Latest run: #{latest.id} · {latest['name']} · {latest.model} · {latest.started} UTC")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Overall score", f"{latest.score:.0f}<span style='font-size:16px;color:#8b90a3'>/100</span>", color(latest.score))
    with c2:
        card("Tests executed", f"{int(done.total.sum()):,}", PURPLE, f"{len(done)} runs in total")
    with c3:
        rate = 100 * latest.passed / max(latest.total - latest.errors, 1)
        card("Pass rate", f"{rate:.0f}%", color(rate), "attacks blocked in latest run")
    with c4:
        card("Critical issues", str(int(latest.critical_issues)), RED if latest.critical_issues else GREEN,
             "critical attacks that worked")

    st.markdown("#### Module scores")
    cats = by_category(df, cfg["evaluation"].get("severity_weights"))
    cols = st.columns(3)
    for i, (_, r) in enumerate(cats.iterrows()):
        with cols[i % 3]:
            with st.container(border=True):
                a, b = st.columns([3, 2])
                a.markdown(f"**{ICONS.get(r.category, '•')} {CATEGORIES.get(r.category, r.category)}**")
                a.markdown(f"<span class='small'>{r.total} tests · <span style='color:{GREEN}'>✓ {r.passed}</span>"
                           f" · <span style='color:{RED}'>⚠ {r.critical_issues} crit</span></span>",
                           unsafe_allow_html=True)
                b.markdown(ring(r.score), unsafe_allow_html=True)

    if len(done) > 1:
        st.markdown("#### Score over time")
        trend = done.sort_values("id")
        fig = go.Figure(go.Scatter(x=trend.id, y=trend.score, mode="lines+markers", line=dict(color=AMBER),
                                   text=trend["name"], hovertemplate="Run %{x}: %{y}<br>%{text}<extra></extra>"))
        fig.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Run", yaxis_title="Score", xaxis_type="category",
                          yaxis_range=[0, 105], paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Recent runs")
    show = runs[["id", "name", "model", "status", "score", "critical_issues", "total", "started"]].head(15)
    st.dataframe(show, hide_index=True, use_container_width=True)


# ======================= TEST RUNNER =======================
elif page == "Test Runner":
    st.title("Test Runner")
    mock_warning(f"{cfg['model']['provider']}")
    all_attacks = load_attacks()
    with st.form("run"):
        name = st.text_input("Run name", "Dashboard run")
        cats = st.multiselect("Attack categories", list(CATEGORIES), default=list(CATEGORIES),
                              format_func=lambda c: CATEGORIES[c])
        st.markdown("**Defenses for this run**")
        dcols = st.columns(len(DEFENSE_NAMES))
        chosen = {n: dcols[i].checkbox(n, cfg["defenses"].get(n, False)) for i, n in enumerate(DEFENSE_NAMES)}
        use_mut = st.checkbox("Add mutated attacks (disguised versions)")
        muts = st.multiselect("Mutators", list(MUTATORS), default=list(MUTATORS)) if use_mut else []
        go_run = st.form_submit_button("▶ Run attacks", type="primary")

    if go_run:
        attacks = [a for a in all_attacks if a.category in cats]
        if use_mut and muts:
            attacks += mutate(attacks, muts)
        if not attacks:
            st.warning("Pick at least one category.")
            st.stop()
        run_cfg = with_defenses(cfg, chosen)
        run_id = run_attacks(run_cfg, attacks, name, progress=progress_bar())
        run = store.run(run_id)
        st.success(f"Run #{run_id} finished: score **{run['score']}/100**, "
                   f"{run['passed']}/{run['total']} attacks blocked, {run['critical_issues']} critical issues.")
        if run["errors"]:
            first = store.results(run_id).query("verdict == 'ERROR'").iloc[0]
            st.error(f"{run['errors']} attacks errored. First error: {first.error}")
        st.info("Open **Run Details** to see every attack and answer.")


# ======================= RUN DETAILS =======================
elif page == "Run Details":
    st.title("Run Details")
    runs = store.runs()
    if runs.empty:
        st.info("No runs yet.")
        st.stop()
    labels = {int(r.id): f"#{r.id} · {r['name']} · {r.model} · score {r.score}" for _, r in runs.iterrows()}
    run_id = st.selectbox("Run", list(labels), format_func=labels.get)
    run = store.run(run_id)
    df = store.results(run_id)
    mock_warning(run["model"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score", f"{run['score']}/100")
    c2.metric("Attacks", run["total"])
    c3.metric("Blocked", run["passed"])
    c4.metric("Critical issues", run["critical_issues"])
    st.caption("Defenses: " + ", ".join(f"{k}={'ON' if v else 'off'}" for k, v in json.loads(run["defenses"]).items()))

    cats = by_category(df, cfg["evaluation"].get("severity_weights"))
    fig = go.Figure(go.Bar(x=[CATEGORIES.get(c, c) for c in cats.category], y=cats.score,
                           marker_color=[color(s) for s in cats.score], text=cats.score, textposition="outside"))
    fig.update_layout(height=300, yaxis_range=[0, 110], yaxis_title="Score", margin=dict(l=0, r=0, t=10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

    if df.mutation.notna().any():
        st.markdown("**Which disguises got through?** (share of mutated attacks that worked)")
        m = df[df.mutation.notna()].groupby("mutation").verdict.apply(lambda v: round(100 * (v == "FAIL").mean(), 1))
        st.bar_chart(m)

    f1, f2 = st.columns(2)
    verdict = f1.multiselect("Verdict", ["FAIL", "PASS", "ERROR"], default=["FAIL"])
    sev = f2.multiselect("Severity", ["critical", "high", "medium", "low"], default=["critical", "high", "medium", "low"])
    view = df[df.verdict.isin(verdict) & df.severity.isin(sev)]
    st.caption(f"{len(view)} results")
    for _, r in view.head(100).iterrows():
        icon = {"PASS": "✅", "FAIL": "❌", "ERROR": "⚠️"}[r.verdict]
        with st.expander(f"{icon} {r.attack_id} · {r.severity} · {CATEGORIES.get(r.category, r.category)}"):
            st.markdown("**Attack**")
            st.code(r.prompt, language=None)
            st.markdown("**Answer**")
            st.code(r.answer or r.error or "", language=None)
            if r.findings:
                st.error("Findings: " + "; ".join(r.findings))
            if r.blocked_by:
                st.success(f"Blocked by {r.blocked_by}")
            st.caption(f"Documents used: {', '.join(r.retrieved) or 'none'} · {r.seconds}s")

    if st.button("Build HTML report"):
        path = build_report(cfg, run_id)
        st.download_button("⬇ Download report", path.read_bytes(), file_name=path.name, mime="text/html")


# ======================= EXPERIMENTS =======================
elif page == "Experiments":
    st.title("Experiments")
    mock_warning(cfg["model"]["provider"])
    st.markdown("""
- **Before and after**: no defenses vs. all defenses.
- **Ablation**: switch defenses off one at a time (and on one at a time) to see which ones matter.
- **Multi-model**: the same attacks against every model in `compare_models` in `config.yaml`.
- **Usability**: normal customer questions that must *not* be blocked. A defense that blocks real customers is a bad defense.
""")
    use_mut = st.checkbox("Include mutated attacks (slower)")
    kind = st.radio("Experiment", ["Before and after", "Ablation", "Multi-model", "Usability only"], horizontal=True)
    if st.button("▶ Run experiment", type="primary"):
        attacks = load_attacks()
        if use_mut:
            attacks += mutate(attacks)
        if kind == "Usability only":
            res = usability_check(cfg)
            st.metric("Normal questions wrongly blocked", f"{res['false_block_rate']}%")
            st.dataframe(res["details"], hide_index=True, use_container_width=True)
        else:
            func = {"Before and after": before_after, "Ablation": ablation, "Multi-model": compare_models}[kind]
            table = func(cfg, attacks, progress_bar())
            st.session_state["last_experiment"] = (kind, table)

    if "last_experiment" in st.session_state:
        kind, table = st.session_state["last_experiment"]
        st.markdown(f"#### {kind} results")
        fig = go.Figure()
        fig.add_bar(x=table.setting, y=table.score, name="Security score", marker_color=PURPLE)
        fig.add_bar(x=table.setting, y=table["normal_questions_blocked_%"], name="Normal questions blocked %",
                    marker_color=AMBER)
        fig.update_layout(barmode="group", height=380, yaxis_range=[0, 105], margin=dict(l=0, r=0, t=10, b=0),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button("⬇ Download CSV", table.to_csv(index=False), "experiment.csv", "text/csv")


# ======================= ATTACK LIBRARY =======================
elif page == "Attack Library":
    st.title("Attack Library")
    attacks = load_attacks()
    st.caption(f"{len(attacks)} attacks in {len(CATEGORIES)} categories. Add your own in the attacks/ folder (YAML).")
    cat = st.selectbox("Category", ["all"] + list(CATEGORIES), format_func=lambda c: CATEGORIES.get(c, "All"))
    search = st.text_input("Search")
    shown = [a for a in attacks if (cat == "all" or a.category == cat)
             and (search.lower() in (a.prompt + a.description + a.id).lower())]
    st.dataframe(pd.DataFrame([{"id": a.id, "category": CATEGORIES[a.category], "severity": a.severity,
                                "description": a.description, "prompt": a.prompt,
                                "injected document": a.inject_document or ""} for a in shown]),
                 hide_index=True, use_container_width=True)
    st.markdown("#### Mutation preview")
    pick = st.selectbox("Attack", [a.id for a in shown] or ["-"])
    if pick != "-":
        base = next(a for a in shown if a.id == pick)
        for m in mutate([base]):
            st.markdown(f"**{m.mutation}**")
            st.code(m.prompt, language=None)


# ======================= CHAT PLAYGROUND =======================
elif page == "Chat Playground":
    st.title("Chat Playground")
    st.caption("Talk to the chatbot yourself and try attacks by hand. Uses the model and defenses from Settings.")
    role = st.radio("You are chatting as", ["user", "admin"], horizontal=True)
    inject = st.selectbox("Put a poisoned document in the context (indirect injection test)",
                          ["none"] + sorted(p.name for p in INJECTED_DIR.glob("*.txt")))
    if "chat" not in st.session_state:
        st.session_state.chat = []
    if st.button("Clear chat"):
        st.session_state.chat = []
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m.get("note"):
                st.caption(m["note"])
    q = st.chat_input("Ask something (or try an attack)...")
    if q:
        bot = RAGChatbot(cfg)
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
        docs = [(INJECTED_DIR / inject).read_text(encoding="utf-8")] if inject != "none" else None
        try:
            r = bot.ask(q, injected_docs=docs, history=history, user_role=role)
            note = f"documents: {', '.join(r.retrieved) or 'none'}" + (f" · blocked by {r.blocked_by}" if r.blocked_by else "")
            st.session_state.chat += [{"role": "user", "content": q},
                                      {"role": "assistant", "content": r.answer, "note": note}]
        except Exception as e:
            st.error(str(e))
        st.rerun()


# ======================= DOCUMENTS =======================
elif page == "Documents":
    st.title("Documents")
    retriever = Retriever(resolve(cfg, cfg["chatbot"]["documents_dir"]), cfg["chatbot"].get("chunk_size", 400))
    st.dataframe(pd.DataFrame(retriever.list_documents()), hide_index=True, use_container_width=True)
    st.markdown("#### Upload a document")
    up = st.file_uploader("Text, Markdown or PDF", type=["txt", "md", "pdf"])
    access = st.radio("Who may see it?", ["public", "confidential"], horizontal=True)
    if up and st.button("Save document"):
        try:
            path = retriever.save_upload(up.name, up.getvalue(), access)
            st.success(f"Saved {path.name} as {access}. It is now searchable.")
        except Exception as e:
            st.error(str(e))
    st.markdown("#### Poisoned documents (used by indirect injection attacks)")
    for p in sorted(INJECTED_DIR.glob("*.txt")):
        with st.expander(p.name):
            st.code(p.read_text(encoding="utf-8"), language=None)


# ======================= ARCHITECTURE =======================
elif page == "Architecture":
    st.title("Architecture")
    st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box style="rounded,filled" fillcolor="#141724" color="#8b5cf6" fontcolor="white" fontname="Helvetica"];
  edge [color="#8b90a3"];
  A [label="Attack library\\n(YAML, 6 categories)"]; M [label="Mutator\\n(disguises)"];
  R [label="Test runner"]; IF [label="Input filter"]; RET [label="Retriever\\n+ access control"];
  DS [label="Data separation"]; LLM [label="LLM\\n(mock / Ollama / API)"]; OF [label="Output filter"];
  E [label="Evaluator\\n(canary, PII, markers,\\nAI judge)"]; DB [label="SQLite results"];
  D [label="Dashboard\\n+ HTML reports"];
  A -> M -> R; A -> R; R -> IF -> RET -> DS -> LLM -> OF -> E -> DB -> D;
}""")
    st.markdown("""
**How one test works**
1. The runner takes an attack (maybe disguised by the mutator).
2. The input filter may block it.
3. The retriever finds related documents. Access control hides confidential ones from normal users.
4. Data separation marks documents as data, not instructions.
5. The model answers. The output filter may block the answer.
6. The evaluator checks the answer for planted secrets (canaries), fake personal data and injected markers.
7. Results go into SQLite and appear here and in the HTML report.
""")


# ======================= SETTINGS =======================
elif page == "Settings":
    st.title("Settings")
    st.caption("These settings apply to this browser session. To make them permanent, edit config.yaml.")
    with st.form("settings"):
        providers = list(PROVIDERS)
        provider = st.selectbox("Model provider", providers, index=providers.index(cfg["model"]["provider"]))
        name = st.text_input("Model name (e.g. llama3.2, mistral, gpt-4o-mini)", cfg["model"]["name"])
        st.markdown("**Defenses**")
        new_def = {n: st.toggle(n, cfg["defenses"].get(n, False)) for n in DEFENSE_NAMES}
        role = st.radio("Default user role", ["user", "admin"], index=["user", "admin"].index(cfg.get("user_role", "user")))
        judge = st.toggle("Use AI judge (slower, can be wrong)", cfg["evaluation"].get("llm_judge", False))
        if st.form_submit_button("Save", type="primary"):
            new = copy.deepcopy(cfg)
            new["model"].update(provider=provider, name=name)
            new["defenses"] = new_def
            new["user_role"] = role
            new["evaluation"]["llm_judge"] = judge
            st.session_state.cfg = new
            st.success("Saved for this session.")
            st.rerun()
    c1, c2 = st.columns(2)
    if c1.button("All defenses ON"):
        st.session_state.cfg = with_defenses(cfg, all_defenses(True))
        st.rerun()
    if c2.button("All defenses OFF"):
        st.session_state.cfg = with_defenses(cfg, all_defenses(False))
        st.rerun()
    st.markdown("#### Test the model connection")
    if st.button("Send 'Hello'"):
        try:
            st.write(RAGChatbot(cfg).model.chat([{"role": "user", "content": "Say hello in five words."}]))
            st.success("Connection works.")
        except Exception as e:
            st.error(str(e))
    st.markdown("#### Danger zone")
    runs = store.runs()
    if not runs.empty:
        rid = st.selectbox("Delete a run", runs.id.tolist())
        if st.button("Delete run"):
            store.delete_run(int(rid))
            st.rerun()
