"""Command-line entry point.

Usage:
    python -m team.cli "build a todo app with a python http server"
    python -m team.cli --model qwen2.5:7b --dir ./output "task here"
    python -m team.cli --list-models
"""

from __future__ import annotations

import argparse
import os
import sys

from .llm import DEFAULT_MODEL, LLM, OllamaError
from .team import Team


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="astramind",
        description="Run AstraMind — a fully-local multi-agent AI company via Ollama.",
    )
    parser.add_argument("task", nargs="?", help="The task/feature to build.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name.")
    parser.add_argument("--host", default="http://localhost:11434", help="Ollama host.")
    parser.add_argument("--dir", default=".", help="Working directory for the team.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the last checkpoint in --dir (continues "
                             "an interrupted run instead of starting over).")
    parser.add_argument("--fix-rounds", type=int, default=2,
                        help="Max reviewer->developer fix loops (default 2).")
    parser.add_argument("--quiet", action="store_true", help="Only print final reports.")
    parser.add_argument("--list-models", action="store_true",
                        help="List models available in Ollama and exit.")
    args = parser.parse_args(argv)

    try:
        llm = LLM(model=args.model, host=args.host)
        if args.list_models:
            models = llm.models()
            print("Available models on", args.host)
            for m in models:
                print("  -", m)
            return 0

        if not args.task:
            parser.error("a task is required (or use --list-models)")

        os.makedirs(args.dir, exist_ok=True)
        team = Team(llm=llm, project_dir=os.path.abspath(args.dir)).build_default_team()

        print(f"Model: {args.model}")
        print(f"Dir:   {os.path.abspath(args.dir)}")
        print("Agents: Prompt Engineer -> Team Lead -> Scrum -> Architect -> "
              "(specialists in parallel) -> Tester -> Monitoring -> Writer -> Summary")
        if args.resume:
            print("Resume:  ON (continuing from checkpoint)")

        report = team.run(args.task, fix_rounds=args.fix_rounds,
                          verbose=not args.quiet, resume=args.resume)

        print("\n" + "=" * 60)
        print("FINAL TEAM REPORT")
        print("=" * 60)
        for key, value in report.items():
            if key == "scorecard":
                print("\n--- SCORECARD ---")
                try:
                    for r in value["rows"]:
                        sc = f"{r['score']}/10" if r["score"] is not None else "N/A"
                        print(f"  {r['name']:<20} {r['status']:<8} {sc}")
                    print(f"  {'Overall':<20} {'':<8} {value.get('overall')}/10 "
                          f"(grade {value.get('grade')})")
                except Exception:  # noqa: BLE001
                    print(value)
                continue
            print(f"\n--- {key.upper()} ---\n{value}")
        return 0

    except OllamaError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        print("Tip: start Ollama with `ollama serve` in another terminal.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
