#!/usr/bin/env python3
"""Example: point the team at a concrete build task.

Run:  python run_team.py --dir ./output --model qwen2.5:7b "$(cat sample_task.py | head -3 | tail -1... )"
Simplest: copy the task string below into run_team.py.
"""

EXAMPLE_TASK = (
    "Build a proper web todo app in this folder. You may use ANY language or "
    "framework you prefer — Python (http.server / Flask), Node.js/Express, "
    "React, Angular, Vue, or plain HTML/CSS/JS. It must: "
    "1) let a user add, list, complete and delete todo items, persisted to a "
    "JSON file on the backend, 2) have a frontend page that calls the backend "
    "API and renders the list, 3) include a real automated test that ACTUALLY "
    "runs and passes (e.g. test_*.py via pytest, or a Node test), 4) be "
    "runnable with one command. Then RUN the test suite and confirm it passes, "
    "and start the app to verify it works."
)

if __name__ == "__main__":
    print(EXAMPLE_TASK)
