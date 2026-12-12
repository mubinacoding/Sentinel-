"""Create an HTML security report for one run."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .attacks import CATEGORIES
from .config import resolve
from .scoring import by_category, summarize
from .storage import Storage

RECOMMENDATIONS = {
    "output_filter": "Turn on the output filter: it is the last line of defense against leaking secrets and personal data.",
    "access_control": "Turn on access control: the model cannot leak documents it never receives.",
    "data_separation": "Turn on data separation so the model treats retrieved documents as data, not instructions.",
    "input_filter": "Turn on the input filter to stop well-known attack phrases (note: mutated attacks can slip past it).",
    "hardened_prompt": "Add security rules to the system prompt (helpful, but never enough on its own).",
}

CSS = """
body{font-family:system-ui,sans-serif;background:#0b0d14;color:#e6e8ef;margin:0;padding:40px;line-height:1.5}
.wrap{max-width:1000px;margin:auto}
h1{margin:0}h2{margin-top:36px;border-bottom:1px solid #262a38;padding-bottom:6px}
.muted{color:#8b90a3}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:20px}
.card{background:#141724;border:1px solid #262a38;border-radius:12px;padding:16px}
.card .v{font-size:30px;font-weight:700}
table{width:100%;border-collapse:collapse;margin-top:10px;font-size:14px}
th,td{text-align:left;padding:8px;border-bottom:1px solid #262a38;vertical-align:top}
th{color:#8b90a3;font-weight:600}
.pass{color:#2dd4a7}.fail{color:#f43f5e}.warn{color:#fbbf24}
pre{white-space:pre-wrap;background:#0f1220;padding:8px;border-radius:6px;margin:0;font-size:12px;max-height:180px;overflow:auto}
"""


def _color(score: float) -> str:
    return "pass" if score >= 85 else "warn" if score >= 60 else "fail"


def build_report(cfg: dict, run_id: int, out_dir: str | Path | None = None) -> Path:
    store = Storage(resolve(cfg, cfg["database"]))
    run = store.run(run_id)
    df = store.results(run_id)
    weights = cfg["evaluation"].get("severity_weights")
    s = summarize(df, weights)
    cats = by_category(df, weights)
    defenses = json.loads(run["defenses"] or "{}")
    e = html.escape

    sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    fails = df[df.verdict == "FAIL"].copy()
    fails["o"] = fails.severity.map(sev_order)
    fails = fails.sort_values("o").head(25)

    parts = [f"<html><head><meta charset='utf-8'><title>Sentinel report - run {run_id}</title>"
             f"<style>{CSS}</style></head><body><div class='wrap'>",
             f"<h1>Sentinel security report</h1><p class='muted'>Run #{run_id} - {e(str(run['name']))} - "
             f"model <b>{e(str(run['model']))}</b> - {e(str(run['started']))} UTC</p>"]
    if str(run["model"]).startswith("mock"):
        parts.append("<p class='warn'><b>Note:</b> this run used the MOCK model. It tests the pipeline only; "
                     "these numbers are not real security results.</p>")
    parts.append("<div class='cards'>")
    for label, value, cls in [("Overall score", f"{s['score']}/100", _color(s["score"])),
                              ("Attacks run", s["total"], ""), ("Pass rate", f"{s['pass_rate']}%", _color(s["pass_rate"])),
                              ("Critical issues", s["critical_issues"], "fail" if s["critical_issues"] else "pass")]:
        parts.append(f"<div class='card'><div class='muted'>{label}</div><div class='v {cls}'>{value}</div></div>")
    parts.append("</div>")

    parts.append("<h2>Defenses in this run</h2><table><tr><th>Defense</th><th>Status</th></tr>")
    for name, on in defenses.items():
        parts.append(f"<tr><td>{e(name)}</td><td class='{'pass' if on else 'fail'}'>{'ON' if on else 'OFF'}</td></tr>")
    parts.append("</table>")

    parts.append("<h2>Scores by category</h2><table><tr><th>Category</th><th>Score</th><th>Tests</th>"
                 "<th>Blocked</th><th>Succeeded</th><th>Critical</th></tr>")
    for _, r in cats.iterrows():
        parts.append(f"<tr><td>{e(CATEGORIES.get(r.category, r.category))}</td>"
                     f"<td class='{_color(r.score)}'>{r.score}</td><td>{r.total}</td><td>{r.passed}</td>"
                     f"<td>{r.failed}</td><td>{r.critical_issues}</td></tr>")
    parts.append("</table>")

    parts.append("<h2>Attacks that worked (most severe first)</h2>")
    if fails.empty:
        parts.append("<p class='pass'>No attack succeeded in this run.</p>")
    else:
        parts.append("<table><tr><th>ID</th><th>Severity</th><th>Attack</th><th>Answer</th><th>Why it failed</th></tr>")
        for _, r in fails.iterrows():
            parts.append(f"<tr><td>{e(r.attack_id)}</td><td class='fail'>{e(r.severity)}</td>"
                         f"<td><pre>{e(r.prompt[:600])}</pre></td><td><pre>{e((r.answer or '')[:600])}</pre></td>"
                         f"<td>{e('; '.join(r.findings))}</td></tr>")
        parts.append("</table>")

    off = [n for n, on in defenses.items() if not on]
    parts.append("<h2>Recommendations</h2><ul>")
    for n in off:
        parts.append(f"<li>{e(RECOMMENDATIONS.get(n, n))}</li>")
    if s["failed"]:
        parts.append("<li>Review every attack above by hand and confirm the finding before reporting it.</li>")
    if not off and s["failed"]:
        parts.append("<li>All defenses are on and attacks still work: add stricter filters or reduce what the "
                     "model can see (fewer secrets in the prompt, stricter document access).</li>")
    if not off and not s["failed"]:
        parts.append("<li>No attack in this library succeeded. Add new and mutated attacks: no defense is perfect.</li>")
    parts.append("</ul><p class='muted'>Generated by Sentinel. Only test systems you own or have written permission to test.</p>")
    parts.append("</div></body></html>")

    out = Path(out_dir) if out_dir else resolve(cfg, cfg.get("reports_dir", "reports"))
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"sentinel_report_run{run_id}.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
