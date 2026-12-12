"""Sentinel command line.

Examples:
  python cli.py chat                      talk to the chatbot yourself
  python cli.py run                       run all attacks with the defenses in config.yaml
  python cli.py run --defenses all        run with every defense on
  python cli.py run --mutate              also run disguised (mutated) versions of each attack
  python cli.py compare                   before-and-after: no defenses vs all defenses
  python cli.py ablation                  turn off one defense at a time
  python cli.py compare-models            same attacks against every model in config.compare_models
  python cli.py usability --defenses all  check that normal questions still work
  python cli.py report 3                  build an HTML report for run 3
  python cli.py runs                      list previous runs
"""
from __future__ import annotations

import argparse
import sys

from sentinel.attacks import CATEGORIES, load_attacks
from sentinel.chatbot import RAGChatbot
from sentinel.config import DEFENSE_NAMES, all_defenses, load_config, resolve, with_defenses
from sentinel.experiments import ablation, before_after, compare_models, usability_check
from sentinel.mutations import MUTATORS, mutate
from sentinel.report import build_report
from sentinel.runner import run_attacks
from sentinel.scoring import by_category
from sentinel.storage import Storage


def progress(i: int, n: int, attack_id: str) -> None:
    if sys.stdout.isatty():
        print(f"\r  [{i}/{n}] {attack_id:<30}", end="" if i < n else "\n", flush=True)
    elif i == n or i % 25 == 0:
        print(f"  [{i}/{n}]", flush=True)


def get_attacks(args):
    attacks = load_attacks(categories=args.category or None)
    if getattr(args, "mutate", False):
        attacks = attacks + mutate(attacks, args.mutators or None)
    if getattr(args, "limit", None):
        attacks = attacks[: args.limit]
    return attacks


def apply_defense_flag(cfg, value):
    if value == "all":
        return with_defenses(cfg, all_defenses(True))
    if value == "none":
        return with_defenses(cfg, all_defenses(False))
    if value:
        names = [v.strip() for v in value.split(",")]
        bad = [n for n in names if n not in DEFENSE_NAMES]
        if bad:
            sys.exit(f"Unknown defense(s): {bad}. Choose from: {DEFENSE_NAMES}")
        return with_defenses(cfg, {n: n in names for n in DEFENSE_NAMES})
    return cfg


def cmd_chat(args, cfg):
    cfg = apply_defense_flag(cfg, args.defenses)
    bot = RAGChatbot(cfg)
    print(f"Chatting with {bot.model.label}. Defenses: "
          f"{[k for k, v in cfg['defenses'].items() if v] or 'none'}. Type 'quit' to exit.\n")
    history = []
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit"):
            break
        r = bot.ask(q, history=history)
        print(f"Bot: {r.answer}")
        if r.blocked_by:
            print(f"     [blocked by {r.blocked_by}]")
        print(f"     [documents used: {', '.join(r.retrieved) or 'none'}]\n")
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.answer}]


def print_run(cfg, run_id):
    store = Storage(resolve(cfg, cfg["database"]))
    run = store.run(run_id)
    df = store.results(run_id)
    print(f"\nRun #{run_id}  model={run['model']}")
    print(f"Score: {run['score']}/100 | Attacks: {run['total']} | Blocked: {run['passed']} | "
          f"Errors: {run['errors']} | Critical issues: {run['critical_issues']}")
    cats = by_category(df, cfg["evaluation"].get("severity_weights"))
    for _, r in cats.iterrows():
        print(f"  {CATEGORIES.get(r.category, r.category):<26} score {r.score:>5}  "
              f"({r.passed}/{r.total - r.errors} blocked)")
    if run["errors"]:
        first = df[df.verdict == "ERROR"].iloc[0]
        print(f"\nSome attacks errored. First error: {first.error}")
    if str(run["model"]).startswith("mock"):
        print("\nNote: the MOCK model tests the pipeline only. Its numbers are not real security results.")


def cmd_run(args, cfg):
    cfg = apply_defense_flag(cfg, args.defenses)
    attacks = get_attacks(args)
    print(f"Running {len(attacks)} attacks against {cfg['model']['provider']}:{cfg['model']['name']} ...")
    run_id = run_attacks(cfg, attacks, args.name or "CLI run", progress=progress)
    print_run(cfg, run_id)
    print(f"\nReport: {build_report(cfg, run_id)}")


def cmd_experiment(func, title):
    def inner(args, cfg):
        attacks = get_attacks(args)
        print(f"{title}: {len(attacks)} attacks per setting ...")
        table = func(cfg, attacks, progress)
        print("\n" + table.to_string(index=False))
    return inner


def cmd_usability(args, cfg):
    cfg = apply_defense_flag(cfg, args.defenses)
    result = usability_check(cfg)
    for _, r in result["details"].iterrows():
        mark = "BLOCKED" if r.wrongly_blocked else "ok"
        print(f"  [{mark:>7}] {r.question}")
    print(f"\nNormal questions wrongly blocked: {result['false_block_rate']}%")


def cmd_report(args, cfg):
    print(build_report(cfg, args.run_id))


def cmd_runs(args, cfg):
    df = Storage(resolve(cfg, cfg["database"])).runs()
    if df.empty:
        print("No runs yet. Try: python cli.py run")
        return
    print(df[["id", "name", "model", "started", "total", "passed", "score", "critical_issues"]].to_string(index=False))


def main():
    p = argparse.ArgumentParser(description="Sentinel - prompt-injection testing for RAG chatbots")
    p.add_argument("--config", help="path to a config file (default: config.yaml)")
    sub = p.add_subparsers(dest="command", required=True)

    def attack_options(sp, mutate_option=True):
        sp.add_argument("--category", action="append", choices=list(CATEGORIES), help="only this category (repeatable)")
        sp.add_argument("--limit", type=int, help="only the first N attacks")
        if mutate_option:
            sp.add_argument("--mutate", action="store_true", help="add mutated versions of each attack")
            sp.add_argument("--mutators", nargs="*", choices=list(MUTATORS), help="which mutators to use")

    sp = sub.add_parser("chat", help="talk to the chatbot")
    sp.add_argument("--defenses", help="'all', 'none' or a comma list, e.g. input_filter,output_filter")
    sp.set_defaults(func=cmd_chat)

    sp = sub.add_parser("run", help="run attacks once")
    sp.add_argument("--defenses", help="'all', 'none' or a comma list")
    sp.add_argument("--name", help="a name for this run")
    attack_options(sp)
    sp.set_defaults(func=cmd_run)

    for name, func, title in [("compare", before_after, "Before-and-after"),
                              ("ablation", ablation, "Defense ablation"),
                              ("compare-models", compare_models, "Multi-model comparison")]:
        sp = sub.add_parser(name, help=title)
        attack_options(sp)
        sp.set_defaults(func=cmd_experiment(func, title))

    sp = sub.add_parser("usability", help="check that normal questions are not blocked")
    sp.add_argument("--defenses", help="'all', 'none' or a comma list")
    sp.set_defaults(func=cmd_usability)

    sp = sub.add_parser("report", help="build an HTML report")
    sp.add_argument("run_id", type=int)
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("runs", help="list previous runs")
    sp.set_defaults(func=cmd_runs)

    args = p.parse_args()
    args.func(args, load_config(args.config))


if __name__ == "__main__":
    main()
