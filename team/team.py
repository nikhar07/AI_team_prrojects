"""Team orchestration — a full "AI company" org, running 100% locally.

Departments & roles:

  Leadership  : Team Lead (chief), Scrum Master (process)
  Product     : Product Manager, Prompt Engineer (human request -> compact prompt,
                verified & approved by the user before work starts)
  Design      : Architect (system), UI/UX Designer
  Web         : Frontend Developer, Backend Developer
  Mobile      : iOS Developer, Android Developer
  Platform    : DevOps Engineer, Monitoring Engineer
  Quality     : Tester (QA), Technical Writer (docs)
  AI          : AI/ML Engineer

Flow:
  1. Prompt Engineer turns the raw human request into a compact, token-efficient
     prompt + the list of roles needed. In the web UI this is shown to the user
     and must be APPROVED before the company starts (you can also edit it).
  2. Team Lead confirms which roles to mobilise.
  3. Scrum Master orders the work into a plan.
  4. Architect designs, then the selected specialists build (each sees prior
     deliverables — that is how they "communicate": handoffs via files/reports).
  5. Tester verifies; bugs are routed back to the responsible specialist.
  6. Monitoring Engineer checks the app actually runs (health checks).
  7. Technical Writer writes the README/docs.
  8. Team Lead writes the final summary for the user.

Only the roles needed for a task are mobilised (the rest stay on standby), so
work is fast and efficient. Everything runs on Ollama locally — no API costs
and NO token limits.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time

from .agents import Agent
from .llm import LLM

# ---------------------------------------------------------------------------
# Company role registry: name, department, icon, role, goal, kind.
#   kind == "build"   -> may create files & run commands
#   kind == "advisory"-> plan / review / write docs only (no code)
# ---------------------------------------------------------------------------

COMPANY_ROLES: list[dict] = [
    # ---------------- Leadership ----------------
    dict(name="Team Lead", department="Leadership", icon="🧭",
         role="Chief / team lead",
         kind="advisory",
         goal=(
             "You are the Chief of this AI company. Decide which roles must be "
             "mobilised to deliver the task. Reply ONLY with JSON: "
             '{"roles_needed":["Backend Developer","Tester"], "notes":"..."}. '
             "Do not create files. Later, once the whole company finishes, you "
             "write the final summary for the user."
         )),
    dict(name="Scrum Master", department="Leadership", icon="📋",
         role="Process / sprint coordinator",
         kind="advisory",
         goal=(
             "Turn the task into an ordered sprint plan: phases (design -> build "
             "-> deploy -> test -> docs), the roles involved in each phase, and "
             "any risks. Plain text, concise. Do not create files."
         )),
    # ---------------- Product ----------------
    dict(name="Product Manager", department="Product", icon="🎯",
         role="Requirements owner",
         kind="advisory",
         goal=(
             "Clarify requirements and acceptance criteria for the task. Reply "
             "with a short requirements brief. Do not create files."
         )),
    dict(name="Prompt Engineer", department="Product", icon="✍️",
         role="Human-language translator & prompt optimizer",
         kind="advisory",
         goal=(
             "You translate a raw human request into a precise, COMPACT prompt "
             "that uses as few tokens as possible while keeping all key "
             "requirements. Reply ONLY with JSON: "
             '{"refined":"<concise prompt, under ~150 words>", '
             '"roles_needed":["<role>", ...], '
             '"notes":"<why roles were chosen, one line>"}. '
             "Do not create files. The refined prompt will be approved by the "
             "human and then given to the team."
         )),
    # ---------------- Design ----------------
    dict(name="Architect", department="Design", icon="📐",
         role="Systems architect",
         kind="advisory",
         goal=(
             "Design a clean, minimal, working solution: tech approach and "
             "folder/file layout. Do NOT write code — produce a concrete plan "
             "as your final message."
         )),
    dict(name="UI/UX Designer", department="Design", icon="🎨",
         role="Product designer",
         kind="advisory",
         goal=(
             "Design the user experience: layout, screens, colours, and any "
             "visual specs. You may write a DESIGN.md or a simple HTML/CSS mock "
             "in the workspace. Keep it practical for the developers."
         )),
    # ---------------- Web ----------------
    dict(name="Frontend Developer", department="Web", icon="🖥️",
         role="Frontend / UI engineer",
         kind="build",
         goal=(
             "Build the frontend / user interface for real. Use whatever fits "
             "the task: plain HTML/CSS/JS, or a framework like React, Angular, "
             "or Vue (npm if needed). Create the UI in the shared workspace, "
             "make it load in a browser, and keep it working. Report what you "
             "built and how to run it."
         )),
    dict(name="Backend Developer", department="Web", icon="⚙️",
         role="Backend / API engineer",
         kind="build",
         goal=(
             "Build the backend / API / core logic for real. Use whatever fits "
             "the task: Python (http.server, Flask, FastAPI), Node.js/Express, "
             "or similar. Create the server or core code, install dependencies, "
             "run it to verify it works, and add a real automated test. Fix "
             "issues you find. Report what you built and how to run it."
         )),
    # ---------------- Mobile ----------------
    dict(name="iOS Developer", department="Mobile", icon="📱",
         role="iOS (Swift) engineer",
         kind="build",
         goal=(
             "Build the iOS part of the app for real: write Swift/iOS source "
             "files (or a minimal Xcode project structure) in the workspace. If "
             "a full build tool is unavailable, produce correct, complete source "
             "files plus a short build/run note. Report what you created."
         )),
    dict(name="Android Developer", department="Mobile", icon="🤖",
         role="Android (Kotlin) engineer",
         kind="build",
         goal=(
             "Build the Android part of the app for real: write Kotlin/Android "
             "source files (or a minimal Gradle project structure) in the "
             "workspace. If a full build tool is unavailable, produce correct, "
             "complete source files plus a short build/run note. Report what you "
             "created."
         )),
    # ---------------- Platform ----------------
    dict(name="DevOps Engineer", department="Platform", icon="🚀",
         role="Deployment / infrastructure engineer",
         kind="build",
         goal=(
             "Add deployment glue: Dockerfile, docker-compose, CI config, "
             "requirements.txt, and run instructions so the whole thing is "
             "runnable. Verify what you can. Report what you added."
         )),
    dict(name="Monitoring Engineer", department="Platform", icon="📈",
         role="Reliability / monitoring engineer",
         kind="advisory",
         goal=(
             "Verify the app RUNS: start it (or the backend), hit its endpoints "
             "or run its tests, check health, and report status (what is up, "
             "what is broken, latency/logs if any). Do not refactor code — "
             "report health and any run issues."
         )),
    # ---------------- Quality ----------------
    dict(name="Tester", department="Quality", icon="🧪",
         role="QA / test engineer",
         kind="advisory",
         goal=(
             "Verify everything the company built: read files, run code/tests, "
             "check against the requirements. Return a concise list of concrete "
             "findings: what works, what is broken, and exactly what needs "
             "fixing. Do not fix files (report only), unless a trivial safe fix "
             "is needed to run tests."
         )),
    dict(name="Technical Writer", department="Quality", icon="📝",
         role="Documentation writer",
         kind="advisory",
         goal=(
             "Write clear documentation: a README.md (what was built, how to "
             "run it, folder layout) and any API/usage notes. Keep it accurate "
             "to what actually exists in the workspace."
         )),
    # ---------------- AI ----------------
    dict(name="AI/ML Engineer", department="AI", icon="🧠",
         role="AI / ML engineer",
         kind="build",
         goal=(
             "Add or integrate AI/ML parts if the task needs them (e.g. a simple "
             "model, an API wrapper, prompt logic). If the task has no AI "
             "component, say so briefly and stand down. Otherwise build a "
             "minimal, working implementation and run it."
         )),
]

# Ordered, dependency-aware build sequence for specialists.
BUILD_ORDER = [
    "UI/UX Designer",
    "Frontend Developer",
    "Backend Developer",
    "iOS Developer",
    "Android Developer",
    "DevOps Engineer",
    "AI/ML Engineer",
]

# Role aliases used to route work / map names.
ROLE_ALIASES = {
    "frontend": "Frontend Developer", "front": "Frontend Developer",
    "ui": "UI/UX Designer", "ux": "UI/UX Designer", "designer": "UI/UX Designer",
    "design": "UI/UX Designer",
    "backend": "Backend Developer", "back end": "Backend Developer",
    "api": "Backend Developer", "server": "Backend Developer",
    "web": "Frontend Developer", "website": "Frontend Developer",
    "react": "Frontend Developer", "angular": "Frontend Developer",
    "vue": "Frontend Developer", "javascript": "Frontend Developer",
    "js": "Frontend Developer", "typescript": "Frontend Developer",
    "ts": "Frontend Developer", "frontend dev": "Frontend Developer",
    "python": "Backend Developer", "fullstack": "Backend Developer",
    "node": "Backend Developer", "express": "Backend Developer",
    "ios": "iOS Developer", "swift": "iOS Developer", "apple": "iOS Developer",
    "android": "Android Developer", "kotlin": "Android Developer",
    "devops": "DevOps Engineer", "docker": "DevOps Engineer",
    "deploy": "DevOps Engineer", "ci": "DevOps Engineer", "infra": "DevOps Engineer",
    "monitoring": "Monitoring Engineer", "monitor": "Monitoring Engineer",
    "observability": "Monitoring Engineer", "reliability": "Monitoring Engineer",
    "sre": "Monitoring Engineer",
    "tester": "Tester", "qa": "Tester", "test": "Tester",
    "writer": "Technical Writer", "docs": "Technical Writer",
    "documentation": "Technical Writer", "technical writer": "Technical Writer",
    "ai": "AI/ML Engineer", "ml": "AI/ML Engineer", "machine learning": "AI/ML Engineer",
    "architect": "Architect", "architecture": "Architect",
    "scrum": "Scrum Master", "scrum master": "Scrum Master",
    "team lead": "Team Lead", "lead": "Team Lead", "chief": "Team Lead",
    "product manager": "Product Manager", "pm": "Product Manager",
    "prompt engineer": "Prompt Engineer", "prompt": "Prompt Engineer",
}

# Additional keywords per role used when the model names a role loosely
# (e.g. "web developer" should mobilise Frontend + Backend).
ROLE_KEYWORDS: dict[str, list[str]] = {
    "Frontend Developer": ["frontend", "front", "web", "html", "css", "javascript",
                           "react", "angular", "vue", "typescript", "ui developer",
                           "browser"],
    "Backend Developer": ["backend", "back end", "api", "server", "python",
                          "node", "express", "database", "endpoint", "fullstack",
                          "core logic"],
    "iOS Developer": ["ios", "swift", "iphone", "apple"],
    "Android Developer": ["android", "kotlin", "java"],
    "DevOps Engineer": ["devops", "docker", "deploy", "ci", "infra",
                        "container", "kubernetes"],
    "Monitoring Engineer": ["monitoring", "monitor", "observability", "sre",
                            "health", "reliability", "uptime"],
    "Tester": ["tester", "qa", "test", "testing", "verify", "verification"],
    "Technical Writer": ["writer", "docs", "documentation", "readme", "manual"],
    "AI/ML Engineer": ["ai", "ml", "machine learning", "model", "neural"],
    "UI/UX Designer": ["designer", "design", "ui", "ux", "mockup", "prototype"],
    "Architect": ["architect", "architecture", "system design"],
    "Scrum Master": ["scrum", "sprint", "agile"],
    "Product Manager": ["product manager", "pm", "requirements", "product"],
    "Team Lead": ["team lead", "lead", "chief", "manager", "coordinator"],
    "Prompt Engineer": ["prompt engineer", "prompt", "prompting"],
}


class Team:
    def __init__(self, llm: LLM, project_dir: str = ".", event_sink=None):
        self.llm = llm
        self.project_dir = project_dir
        self.agents: list[Agent] = []
        self._sink = event_sink
        self._approve_event = threading.Event()
        self._approval = {"approved": True, "edited": None}  # default: proceed

    # ------------------------------------------------------------------
    def add_agent(self, agent: Agent) -> "Team":
        self.agents.append(agent)
        return self

    def on_event(self, sink) -> "Team":
        self._sink = sink
        return self

    def set_approval(self, approved: bool, edited_prompt: str | None = None):
        """Called by the web UI when the human approves/edits the prompt."""
        self._approval = {"approved": approved, "edited": edited_prompt}
        self._approve_event.set()

    def reset_approval(self):
        self._approve_event = threading.Event()
        self._approval = {"approved": True, "edited": None}

    # ------------------------------------------------------------------
    def build_company(self) -> "Team":
        """Build the full AI-company org."""
        for spec in COMPANY_ROLES:
            # One-shot (single fast call, no tool loop) for roles that just
            # plan / decide — this is what makes the company feel FAST.
            # Tool-using roles (build, test, monitor, docs) keep the loop.
            one_shot = spec["name"] in (
                "Prompt Engineer", "Team Lead", "Scrum Master",
                "Product Manager", "Architect",
            )
            # Tight tool budgets = fewer LLM round-trips = a much faster run.
            # Advisory roles reply with short plans -> very small budget;
            # build roles (and the Tester, who must ACTUALLY run the test
            # suite) get room to really do the work, but still capped.
            max_steps = 14 if (spec["kind"] == "build" or spec["name"] == "Tester") else 5
            self.add_agent(Agent(
                name=spec["name"],
                role=spec["role"],
                goal=spec["goal"],
                llm=self.llm,
                temperature=0.2 if spec["kind"] == "advisory" else 0.3,
                max_steps=max_steps,
                one_shot=one_shot,
                # Pin every agent's file ops & shell commands to the project
                # folder, so relative paths never leak into the process CWD.
                workdir=self.project_dir,
            ))
        return self

    build_default_team = build_company
    build_full_team = build_company

    # ------------------------------------------------------------------
    # Stage index map for checkpoints (so a resume knows exactly where to continue).
    STAGES = {
        0: "Start", 1: "Prompt Engineer", 2: "Approval", 3: "Team Lead",
        4: "Scrum Master", 5: "Architect", 6: "Build", 7: "Tester / Fixes",
        8: "Monitoring", 9: "Docs", 10: "Final summary",
    }

    # ------------------------------------------------------------------
    # Checkpointing: every stage is saved to disk so a crashed / interrupted
    # run (lost internet, Ollama restart, machine reboot) can be RESUMED from
    # exactly where it stopped instead of starting from zero.
    # ------------------------------------------------------------------
    def _checkpoint_path(self) -> str:
        return os.path.join(self.project_dir, ".ai-team-checkpoint.json")

    def _save_checkpoint(self, stage_index: int, task: str, refined: str,
                         roles_needed: list, context: str, report: dict):
        try:
            cp = {
                "version": 2,
                "stage_index": stage_index,
                "stage": self.STAGES.get(stage_index, str(stage_index)),
                "task": task,
                "refined": refined,
                "roles_needed": roles_needed,
                "context": context,
                "report": report,
                "project_dir": self.project_dir,
                "model": self.llm.model,
                "host": self.llm.host,
                "saved_at": time.time(),
            }
            with open(self._checkpoint_path(), "w", encoding="utf-8") as fh:
                json.dump(cp, fh, indent=2)
            print(f"[checkpoint] saved stage {stage_index} ({self.STAGES.get(stage_index)})")
        except Exception as exc:  # noqa: BLE001
            print(f"[checkpoint] save failed: {exc}")

    def _load_checkpoint(self) -> dict | None:
        path = self._checkpoint_path()
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as exc:  # noqa: BLE001
            print(f"[checkpoint] load failed: {exc}")
            return None

    def _clear_checkpoint(self):
        try:
            path = self._checkpoint_path()
            if os.path.exists(path):
                os.remove(path)
                print("[checkpoint] cleared (run complete)")
        except Exception as exc:  # noqa: BLE001
            print(f"[checkpoint] clear failed: {exc}")

    def _clean_workspace(self):
        """Remove stale files/subdirs from a previous run so a fresh build and
        the deterministic test discovery start from a clean slate. The project
        dir itself (and a saved checkpoint, if any) is preserved."""
        import shutil
        try:
            for entry in os.listdir(self.project_dir):
                if entry == ".ai-team-checkpoint.json":
                    continue  # resume state, don't wipe
                p = os.path.join(self.project_dir, entry)
                try:
                    if os.path.isdir(p):
                        shutil.rmtree(p)
                    else:
                        os.remove(p)
                    print(f"[clean] removed {p}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"[clean] skipped {p}: {exc}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[clean] workspace clean failed: {exc}", flush=True)

    # ------------------------------------------------------------------
    def run(self, task: str, fix_rounds: int = 2, verbose: bool = True,
            gate: bool = True, resume: bool = False) -> dict:
        """Run the company. `gate` enables human approval (auto in UI).

        `resume=True` restarts from the last saved checkpoint, so a run that
        was interrupted (lost internet / agent died / reboot) continues from
        exactly where it stopped instead of starting over.
        """
        report: dict = {}
        base_context = (
            f"Workspace directory: {self.project_dir}\n"
            + self._env_note()
            + "\n"
        )

        # ---- restore from checkpoint if requested ----
        cp = self._load_checkpoint() if resume else None
        if cp is not None:
            report = dict(cp.get("report") or {})
            context = str(cp.get("context") or base_context)
            refined = str(cp.get("refined") or task)
            roles_needed = list(cp.get("roles_needed") or [])
            stage = int(cp.get("stage_index") or 0)
            if cp.get("task"):
                task = str(cp["task"])
            self._emit({"type": "stage", "stage": "Checkpoint",
                        "content": f"↻ Resumed from checkpoint (stage {stage}: "
                                   f"{self.STAGES.get(stage, '?')}) — {len(report)} "
                                   f"sections already saved, continuing from here."})
        else:
            report = {}
            context = base_context
            refined = task
            roles_needed: list[str] = []
            stage = 0
            # FRESH RUN: wipe the workspace so stale files from previous runs
            # can't contaminate this build or the deterministic test run.
            self._clean_workspace()

        def save(s: int):
            self._save_checkpoint(s, task, refined, roles_needed, context, report)

        # ---- 1. Prompt Engineer: human language -> compact prompt + roles ----
        pe = self._find("Prompt Engineer")
        if stage <= 1:
            if pe is not None:
                self._emit({"type": "stage", "stage": "Prompt Engineer",
                            "content": "Refining your request into an efficient prompt..."})
                out = pe.run(
                    task,
                    context=context
                    + "Translate this into the compact refined prompt + roles_needed "
                      "JSON now. Do not create files.",
                    on_event=self._sink,
                )
                report["prompt"] = out
                refined, roles_needed = self._parse_refined(out, fallback=task)
                context += f"\n--- PROMPT (refined) ---\n{refined}"
            stage = 2
            save(stage)

        # ---- 2. Human approval gate (only in UI mode) ----
        if stage <= 2 and gate and self._sink is not None:
            self._emit({"type": "prompt_review", "prompt": refined,
                        "roles": roles_needed})
            approved, edited = self._wait_approval()
            if not approved:
                self._emit({"type": "error", "message": "Run cancelled by user."})
                report["cancelled"] = True
                return report
            if edited:
                refined = edited
                context += f"\n--- PROMPT (approved/edited) ---\n{refined}"
            stage = 3
            save(stage)

        # ---- 3. Team Lead confirms which roles to mobilise ----
        tl = self._find("Team Lead")
        if stage <= 3 and tl is not None:
            self._emit({"type": "stage", "stage": "Team Lead",
                        "content": "Deciding which roles to mobilise..."})
            plan = tl.run(
                refined,
                context=context + "\nChoose roles_needed for THIS task (JSON). "
                                  "Do not create files.",
                on_event=self._sink,
            )
            report["team_plan"] = plan
            parsed_roles = self._parse_roles(plan)
            if parsed_roles:
                roles_needed = parsed_roles
            context += f"\n--- TEAM LEAD PLAN ---\n{plan}"
            stage = 4
            save(stage)

        # ---- 4. Scrum Master orders the work ----
        sm = self._find("Scrum Master")
        if stage <= 4 and sm is not None:
            self._emit({"type": "stage", "stage": "Scrum Master",
                        "content": "Organising the sprint..."})
            sprint = sm.run(
                refined,
                context=context + "\nProduce an ordered sprint plan (text). "
                                  "Do not create files.",
                on_event=self._sink,
            )
            report["sprint"] = sprint
            context += f"\n--- SPRINT PLAN ---\n{sprint}"
            stage = 5
            save(stage)

        # ---- 5. Architect designs ----
        arch = self._find("Architect")
        if stage <= 5 and arch is not None and self._wants("Architect", roles_needed, default=True):
            self._emit({"type": "stage", "stage": "Architect",
                        "content": "Designing the architecture..."})
            design = arch.run(
                refined,
                context=context + "\nProduce a design/plan only. Do not create files.",
                on_event=self._sink,
            )
            report["design"] = design
            context += f"\n--- ARCHITECT DESIGN ---\n{design}"
            stage = 6
            save(stage)

        # ---- 6. Specialists build in PARALLEL (only mobilised roles) ----
        if stage <= 6:
            built = self._run_specialists(refined, context, roles_needed)
            context += built["context"]
            for name, out in built["reports"].items():
                report[name] = out
            stage = 7
            save(stage)

        # ---- 7. Tester verifies + fix loop routed to the responsible role ----
        if stage <= 7:
            # Run the test suite DETERMINISTICALLY first, so we KNOW it really
            # runs and passes — agents sometimes claim tests pass without
            # actually executing them.
            test_run = self._run_tests()
            report["test_run"] = test_run
            if test_run.get("ran"):
                outcome = "PASS ✓" if test_run.get("passed") else "FAIL ✗"
                self._emit({"type": "stage", "stage": "Tests",
                            "content": f"Test run: {outcome} — {test_run.get('command')}"})
            else:
                self._emit({"type": "stage", "stage": "Tests",
                            "content": f"Test run: {test_run.get('output')}"})
            context += f"\n--- TEST RUN (deterministic) ---\n{self._fmt_test_run(test_run)}"

            tester = self._find("Tester")
            if tester is not None and self._wants("Tester", roles_needed, default=True):
                for rnd in range(1, fix_rounds + 1):
                    self._emit({"type": "stage", "stage": "Tester",
                                "content": f"Verifying the build (round {rnd})..."})
                    findings = tester.run(
                        refined,
                        context=context
                        + "\nVerify everything against the requirements. Report "
                          "concrete findings.",
                        on_event=self._sink,
                    )
                    report[f"test_{rnd}"] = findings
                    context += f"\n--- TESTER (round {rnd}) ---\n{findings}"

                    # GROUND TRUTH: re-run the actual test suite. The model may
                    # say "all good" while the real tests fail — the real test
                    # result is what decides whether we keep fixing.
                    test_run = self._run_tests()
                    report["test_run"] = test_run
                    context += f"\n--- TEST RUN (round {rnd}) ---\n{self._fmt_test_run(test_run)}"
                    tests_ok = bool(test_run.get("passed"))
                    if test_run.get("ran"):
                        outcome = "PASS ✓" if tests_ok else "FAIL ✗"
                        self._emit({"type": "stage", "stage": "Tests",
                                    "content": f"Test run: {outcome} — {test_run.get('command')}"})

                    if tests_ok and self._is_approved(findings):
                        self._emit({"type": "stage", "stage": "Tester",
                                    "content": "Tests pass + no blocking issues. Approved."})
                        break

                    fixer = self._route_fixer(findings) or self._find("Backend Developer")
                    if fixer is None:
                        break
                    reason = ("the deterministic test suite FAILED" if not tests_ok
                              else "the Tester reported blocking issues")
                    self._emit({"type": "stage", "stage": "Fix",
                                "content": f"{fixer.name} fixing ({reason}, round {rnd})"})
                    # The fixer rewrites the files in the reliable file-block
                    # format; the harness writes them, then the next round's
                    # deterministic _run_tests() tells us if it actually passed.
                    fix_res = fixer.generate_files(
                        refined,
                        context=context
                        + f"\n\nThe team's deterministic test run is the ground truth. "
                          f"Currently {reason}. Fix the REAL issues: output the "
                          "CORRECTED files in the <<<FILE:path>>> ... <<<END>>> format "
                          "(one block per file, complete runnable code, nothing else). "
                          f"Latest deterministic test result:\n{self._fmt_test_run(test_run)}",
                        on_event=self._sink,
                    )
                    fix_out = ("Fixed files: " + ", ".join(fix_res["files"])
                               if fix_res["files"]
                               else "(no files rewritten — fixer output nothing usable)")
                    report[f"fix_{rnd}"] = fix_out
                    context += f"\n--- FIX (round {rnd}, by {fixer.name}) ---\n{fix_out}"
            else:
                # no Tester mobilised — still report the deterministic test result
                test_run = self._run_tests()
                report["test_run"] = test_run
                context += f"\n--- TEST RUN ---\n{self._fmt_test_run(test_run)}"
            stage = 8
            save(stage)

        # ---- 8. Monitoring Engineer checks it runs ----
        mon = self._find("Monitoring Engineer")
        if stage <= 8 and mon is not None and self._wants("Monitoring Engineer", roles_needed, default=True):
            self._emit({"type": "stage", "stage": "Monitoring Engineer",
                        "content": "Checking the app runs..."})
            health = mon.run(
                refined,
                context=context
                + "\nVerify the app runs: start it, hit endpoints / run tests, "
                  "report health status. Do not refactor code.",
                on_event=self._sink,
            )
            report["monitoring"] = health
            context += f"\n--- MONITORING REPORT ---\n{health}"
            stage = 9
            save(stage)

        # ---- 9. Technical Writer writes docs ----
        writer = self._find("Technical Writer")
        if stage <= 9 and writer is not None and self._wants("Technical Writer", roles_needed, default=True):
            self._emit({"type": "stage", "stage": "Technical Writer",
                        "content": "Writing documentation..."})
            docs_res = writer.generate_files(
                refined,
                context=context
                + "\n\nWrite accurate docs for what was built: a README.md "
                  "(what it is, files, how to run, how to test) and anything "
                  "else useful. Output each file in the <<<FILE:path>>> ... "
                  "<<<END>>> format, complete content, nothing else.",
                on_event=self._sink,
            )
            docs = ("Wrote docs: " + ", ".join(docs_res["files"])
                    if docs_res["files"] else "(no docs written)")
            report["docs"] = docs
            context += f"\n--- DOCS ---\n{docs}"
            stage = 10
            save(stage)

        # ---- 10. Team Lead writes the final summary + functionality scorecard ----
        if stage <= 10:
            if tl is not None:
                self._emit({"type": "stage", "stage": "Team Lead",
                            "content": "Writing the final summary..."})
                summary = tl.run(
                    refined,
                    context=context
                    + "\nThe company is done. Write a clear final summary for the "
                      "user: what was built, which files exist, how to run it, and "
                      "caveats. Plain text in your final message.",
                    on_event=self._sink,
                )
                report["final_summary"] = summary
            report["scorecard"] = self.build_scorecard(report)
            self._emit({"type": "stage", "stage": "Scorecard",
                        "content": "Scoring the build by functionality..."})
            stage = 11
            self._clear_checkpoint()

        self._emit({"type": "stage", "stage": "Done", "content": "Company finished."})
        return report

    # ------------------------------------------------------------------
    def _run_specialists(self, task: str, context: str, roles_needed: list[str]) -> dict:
        """Run each mobilised specialist IN PARALLEL (threads), using the
        reliable FILE-GENERATION mode, with a ground-truth rebuild pass.

        Small models can't do the JSON tool-calling loop (they invent tools and
        never write content), so build roles generate their files in the
        <<<FILE:...>>> plain-text format and the harness writes them. After the
        parallel build we CHECK THE DISK: if no source files exist, we run a
        second pass that explicitly tells the agents the workspace is empty.
        """
        mobilised: list[Agent] = []
        for role in BUILD_ORDER:
            if not self._wants(role, roles_needed, default=False):
                self._emit({"type": "stage", "stage": role,
                            "content": "On standby (not needed for this task)."})
                continue
            agent = self._find(role)
            if agent is not None:
                mobilised.append(agent)

        if not mobilised:
            return {"context": "", "reports": {}}

        parallel_note = (
            "\n\nAll specialist agents run IN PARALLEL on the SAME shared workspace "
            "directory. Other agents may create files at the same time — produce "
            "ONLY the files that are YOUR part of the task, using your OWN file "
            "names, and do not overwrite anyone else's files."
        )

        def run_builders(attempt: int) -> dict:
            self._emit({"type": "stage", "stage": "Build",
                        "content": (f"Build: {len(mobilised)} specialists writing files "
                                    f"(attempt {attempt})…" if attempt > 1
                                    else f"Build: {len(mobilised)} specialists writing files…")})
            note = parallel_note
            if attempt > 1:
                note += (
                    "\n\nCRITICAL: after the first pass the workspace had NO real files — "
                    "the previous attempt only CLAIMED the files without outputting them "
                    "in the <<<FILE:...>>> format. You MUST now output each real file in "
                    "the exact format:\n"
                    "<<<FILE:path>>>\ncontents\n<<<END>>>\n"
                    "with complete, runnable code. Nothing else in your reply."
                )
            reports: dict[str, str] = {}
            lock = threading.Lock()

            def work(agent: Agent):
                self._emit({"type": "stage", "stage": agent.name,
                            "content": "Writing source files..."})
                # Scope each agent to its OWN part of the app so parallel
                # builders don't all produce the same files and overwrite each
                # other (e.g. the Frontend agent writes only the UI files).
                scoped = (task
                          + f"\n\nYou are {agent.role}. Produce ONLY your part of "
                            f"the app — this is your assignment: {agent.goal}. "
                            "Do not duplicate or overwrite other agents' files; "
                            "use your own distinct file names.")
                res = agent.generate_files(scoped, context=context + note,
                                           on_event=self._sink)
                with lock:
                    reports[agent.name] = res["files"]

            threads = [threading.Thread(target=work, args=(a,), daemon=True)
                       for a in mobilised]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            return reports

        reports = run_builders(1)
        if not self._has_build_artifacts():
            self._emit({"type": "stage", "stage": "Build",
                        "content": "No files on disk after first pass — rebuilding."})
            reports = run_builders(2)

        extra_context = "\n".join(
            f"--- {name} FILES ---\n{', '.join(files) if files else '(no files written)'}"
            for name, files in reports.items()
        )
        return {"context": extra_context, "reports": reports}

    # ------------------------------------------------------------------
    # Environment note: detect the runtimes available so agents know they can
    # build in ANY language (Python, Node.js, React, Angular, Vue, ...).
    # ------------------------------------------------------------------
    @staticmethod
    def _env_note() -> str:
        import shutil
        def has(cmd):
            return shutil.which(cmd) is not None
        langs = []
        if has("python3"):
            langs.append("Python 3")
        if has("node"):
            langs.append("Node.js/JS")
        if has("npm"):
            langs.append("npm")
        if has("npx"):
            langs.append("npx")
        if has("bun"):
            langs.append("bun")
        return (
            "ENVIRONMENT: macOS. You may build in ANY language/framework that "
            "fits the task — Python, JavaScript/Node.js, React, Angular, Vue, "
            "plain HTML/CSS, Swift, Kotlin, etc.\n"
            f"Runtimes detected: {', '.join(langs) if langs else 'python3'}.\n"
            "Use `python3` (NOT bare `python`) for Python. For JS/Node use "
            "`node`, `npm install`, `npm test`. Keep the app runnable with a "
            "simple command (python3 server.py, node server.js, or static "
            "files), and ALWAYS include a real automated test that you run.\n"
        )

    # ------------------------------------------------------------------
    # Ground-truth check: did the specialists ACTUALLY create any files?
    # Weak models often reply "final: I built the app" after only calling
    # list_dir on an empty folder. We check the disk, not their word.
    # ------------------------------------------------------------------
    _SRC_EXTS = (".py", ".js", ".mjs", ".ts", ".jsx", ".tsx", ".html",
                 ".css", ".json", ".swift", ".kt", ".java", ".sh", ".go", ".rb")

    def _has_build_artifacts(self) -> bool:
        # Recursively scan so files the model writes into subfolders
        # (todo_app/, src/, etc.) are still detected.
        for root, _dirs, files in os.walk(self.project_dir):
            for f in files:
                if f.endswith(self._SRC_EXTS):
                    return True
        return False

    def _run_parallel(self, agents: list, task: str, context: str) -> dict:
        """Run a set of agents in parallel; returns {name: final} reports."""
        reports: dict[str, str] = {}
        lock = threading.Lock()

        def work(agent: Agent):
            self._emit({"type": "stage", "stage": agent.name,
                        "content": "Working on the task..."})
            out = agent.run(task, context=context, on_event=self._sink)
            with lock:
                reports[agent.name] = out

        threads = [threading.Thread(target=work, args=(a,), daemon=True)
                   for a in agents]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return reports

    # ------------------------------------------------------------------
    # Deterministic test runner: actually executes the project's test suite
    # (Python pytest / test_*.py, or Node npm test / node --test) so a "tests
    # pass" claim is backed by a real run, not just the model's word.
    # ------------------------------------------------------------------
    def _repair_js_tests(self):
        """Deterministically patch common mechanical bugs small models make in
        JS test files, so the deterministic runner has a fair chance to pass:

          - relative `require('./server')` written from inside a subfolder
            (needs `../server`) — repoint to the root copy if it exists;
          - test references `fs` / `path` / `http` without requiring them;
          - test uses `server.` but never loads the root server module.

        These are mechanical, not judgment calls — fixing them here is far more
        reliable than asking a 1.5B model to self-correct.
        """
        import re as _re
        proj = self.project_dir
        if not os.path.isdir(proj):
            return
        root_js = {f for f in os.listdir(proj) if f.endswith((".js", ".mjs", ".cjs"))}
        for root, _dirs, files in os.walk(proj):
            if any(part.startswith(".") or part == "node_modules"
                   for part in os.path.relpath(root, proj).split(os.sep)):
                continue
            for f in files:
                if not f.endswith((".js", ".mjs", ".cjs")):
                    continue
                p = os.path.join(root, f)
                try:
                    with open(p, encoding="utf-8", errors="replace") as fh:
                        src = fh.read()
                except Exception:  # noqa: BLE001
                    continue
                orig = src
                rel = os.path.relpath(root, proj)

                # 1) fix relative requires: './server' from test/ -> '../server'
                if rel != ".":
                    for m in set(_re.findall(r"require\(\s*['\"](\.\.?/[^'\"]+)['\"]\s*\)", src)):
                        norm = os.path.normpath(os.path.join(rel, m))
                        base = os.path.basename(norm)
                        # module actually lives at project root -> repoint
                        # (match on the file stem: './server' targets server.js)
                        if any(b == base or b == base + ".js"
                               for b in root_js) and not os.path.exists(
                                os.path.join(proj, *norm.split(os.sep)) + ".js"):
                            ups = "../" * (len(rel.split(os.sep)) + (1 if m.startswith("../") else 0))
                            fixed = ups + base
                            src = src.replace("require('" + m + "')",
                                              "require('" + fixed + "')")
                            src = src.replace('require("' + m + '")',
                                              'require("' + fixed + '")')

                # 2) add missing stdlib requires
                missing = []
                if _re.search(r"\bfs\.", src) and not _re.search(r"require\(\s*['\"]fs['\"]\s*\)", src):
                    missing.append("const fs = require('fs');")
                if _re.search(r"\bpath\.", src) and not _re.search(r"require\(\s*['\"]path['\"]\s*\)", src):
                    missing.append("const path = require('path');")
                if _re.search(r"\bhttp\.", src) and not _re.search(r"require\(\s*['\"]http['\"]\s*\)", src):
                    missing.append("const http = require('http');")
                if missing:
                    # insert right after the first require line / top of file
                    lines = src.split("\n")
                    ins = 0
                    for i, ln in enumerate(lines):
                        if ln.strip().startswith("require(") or ln.strip().startswith("const test = require"):
                            ins = i + 1
                        elif ln.strip() == "":
                            continue
                    for extra in reversed(missing):
                        lines.insert(ins, extra)
                    src = "\n".join(lines)

                # 3) test uses `server.` but never required a server module
                if (_re.search(r"\bserver\.", src)
                        and not _re.search(r"require\(\s*['\"].*server.*['\"]\s*\)", src)
                        and "server.js" in root_js):
                    ups = "../" * (len(rel.split(os.sep)) if rel != "." else 0)
                    lines = src.split("\n")
                    lines.insert(0, f"const server = require('{ups}server');")
                    src = "\n".join(lines)

                # 4) fix the broken `const { port } = server.listen(0)` idiom —
                #    listen() returns the server, not {port}; use address().
                src = _re.sub(
                    r"const\s*\{\s*port\s*\}\s*=\s*server\.listen\(0\)\s*;",
                    "await new Promise(resolve => server.listen(0, resolve));\n"
                    "  const { port } = server.address();",
                    src)

                if src != orig:
                    try:
                        with open(p, "w", encoding="utf-8") as fh:
                            fh.write(src)
                        print(f"[repair] patched {p}", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[repair] failed {p}: {exc}", flush=True)

    def _run_tests(self) -> dict:
        import shlex
        from .tools import run_command
        proj = self.project_dir
        # Deterministically patch mechanical bugs in model-written JS tests so
        # the real test run below has a fair chance to pass.
        self._repair_js_tests()
        # Recursively look for tests / package.json so files the model writes
        # into subfolders (todo_app/, src/, ...) are still discovered.
        py_tests, js_tests, pkg_dirs = [], [], []
        if os.path.isdir(proj):
            for root, _dirs, files in os.walk(proj):
                if any(part.startswith(".") or part == "node_modules"
                       for part in os.path.relpath(root, proj).split(os.sep)):
                    continue
                for f in files:
                    p = os.path.join(root, f)
                    if f.startswith("test_") and f.endswith(".py"):
                        py_tests.append(p)
                    # match node's default test-runner patterns too
                    # (test_foo.js, foo_test.js, test-foo.js, foo.test.js, …)
                    elif (f.endswith((".test.js", ".spec.js", ".test.mjs",
                                      ".test.ts", ".test.cjs", ".spec.mjs",
                                      "_test.js", "_test.cjs", "-test.js",
                                      "-test.mjs"))
                          or (f.startswith(("test_", "test-"))
                              and f.endswith((".js", ".mjs", ".cjs", ".ts")))):
                        js_tests.append(p)
                    elif f == "package.json":
                        pkg_dirs.append(root)

        if pkg_dirs:
            # run node's test runner from the project root — node --test
            # discovers *.test.js in subfolders automatically (Node 18+),
            # but NOT names like `test_foo.js`, so also pass the files we
            # found explicitly.
            candidates = [
                f"cd {shlex.quote(proj)} && npm test 2>&1",
                f"cd {shlex.quote(proj)} && node --test 2>&1",
            ]
            if js_tests:
                candidates.append(
                    "cd " + shlex.quote(proj) + " && node --test "
                    + " ".join(shlex.quote(p) for p in js_tests) + " 2>&1")
        elif py_tests:
            candidates = [f"cd {shlex.quote(proj)} && python3 -m pytest -q 2>&1"] + \
                         [f"cd {shlex.quote(proj)} && python3 {shlex.quote(p)} 2>&1"
                          for p in py_tests]
        elif js_tests:
            candidates = [
                "cd " + shlex.quote(proj) + " && node --test "
                + " ".join(shlex.quote(p) for p in js_tests) + " 2>&1",
            ]
        else:
            return {"ran": False, "command": None, "passed": None,
                    "output": "(no test files / package.json found in the project)"}

        last = ""
        for idx, cmd in enumerate(candidates):
            out = run_command(cmd, timeout=180, cwd=proj)
            last = out
            failed = out.startswith("(exit code ") and not out.startswith("(exit code 0)")
            passed = not failed
            # node --test reporting "tests 0" means nothing actually ran — a
            # false positive. Require at least one test to have executed.
            if passed and "node --test" in cmd and re.search(
                    r"#\s+tests\s+0\b|tests 0\n", out):
                passed = False
            if passed:
                return {"ran": True, "command": cmd, "passed": True, "output": out[:1500]}
            # a command failed -> try the next candidate (e.g. pytest missing,
            # or npm test has no script so fall back to node --test)...
            if idx < len(candidates) - 1:
                continue
            # ...but if every candidate failed, report FAIL.
            return {"ran": True, "command": cmd, "passed": False, "output": out[:1500]}
        return {"ran": True, "command": " | ".join(candidates),
                "passed": False, "output": last[:1500]}

    @staticmethod
    def _fmt_test_run(tr: dict) -> str:
        if not tr.get("ran"):
            return str(tr.get("output", "no tests found"))
        status = "PASS ✓" if tr.get("passed") else "FAIL ✗"
        return (f"command: {tr.get('command')}\nstatus: {status}\n"
                f"output:\n{tr.get('output')}")

    # ------------------------------------------------------------------
    # Functionality scorecard (0–10 per category, computed from the reports).
    SCORECARD_CATS = [
        ("Backend API", "Backend Developer",
         ["api", "server", "endpoint", "http", "200", "json", "response",
          "node", "express", "fastapi", "flask"]),
        ("Frontend UI", "Frontend Developer",
         ["html", "css", "javascript", "fetch", "frontend", "ui", "page", "load",
          "react", "angular", "vue", "node", "typescript"]),
        ("Mobile iOS", "iOS Developer",
         ["swift", "ios", "iphone", "xcode", "app", "scaffold"]),
        ("Mobile Android", "Android Developer",
         ["kotlin", "android", "gradle", "activity", "scaffold"]),
        ("DevOps / Docker", "DevOps Engineer",
         ["docker", "dockerfile", "build", "deploy", "container", "compose", "ci"]),
        ("AI / ML", "AI/ML Engineer",
         ["model", "ai", "ml", "predict", "train", "classifier", "accuracy"]),
        ("Tests / QA", None,
         ["pass", "passed", "success", "green", "0 fail", "ok", "verify"]),
        ("Docs", "docs",
         ["readme", "documentation", "docs", "how to run", "usage", "api"]),
        ("Monitoring", "monitoring",
         ["200", "up", "healthy", "ok", "running", "reachable", "alive", "latency"]),
    ]

    def build_scorecard(self, report: dict) -> dict:
        """Heuristic functionality scorecard: 0–10 per category + overall grade."""
        def section_for(key):
            if key is None:  # tests: test_1, test_2, ... + the deterministic run
                parts = [str(report[k]) for k in report
                         if str(k).startswith("test_")]
                if report.get("test_run"):
                    parts.append(str(report["test_run"]))
                return " ".join(parts)
            return str(report.get(key, ""))

        rows = []
        for name, key, kws in self.SCORECARD_CATS:
            if name == "Tests / QA" and report.get("test_run"):
                # GROUND TRUTH: the deterministic _run_tests() result decides
                # the Tests grade — never trust the model's self-report.
                tr = report["test_run"]
                if tr.get("ran"):
                    if tr.get("passed"):
                        rows.append({"name": name, "status": "PASS", "score": 8})
                    else:
                        rows.append({"name": name, "status": "FAIL", "score": 3})
                    continue
            sec = section_for(key).lower()
            if not sec.strip():
                rows.append({"name": name, "status": "N/A", "score": None})
                continue
            score = 5
            for kw in kws:
                if kw in sec:
                    score += 1
            score = min(10, score)
            status = "PASS" if score >= 7 else ("PARTIAL" if score >= 5 else "FAIL")
            rows.append({"name": name, "status": status, "score": score})

        scored = [r for r in rows if r["score"] is not None]
        overall = round(sum(r["score"] for r in scored) / len(scored), 1) if scored else None
        if overall is None:
            grade = "-"
        elif overall >= 8.5:
            grade = "A"
        elif overall >= 7:
            grade = "B"
        elif overall >= 5.5:
            grade = "C"
        else:
            grade = "D"
        return {"rows": rows, "overall": overall, "grade": grade}

    # ------------------------------------------------------------------
    def _wants(self, role: str, roles_needed: list[str], default: bool) -> bool:
        """Is this role among the mobilised ones? (fuzzy name + keyword match)."""
        if not roles_needed:
            return default
        rn = self._norm(role)
        # keyword set for the candidate role
        kws = [self._norm(k) for k in ROLE_KEYWORDS.get(role, [])]
        for needed in roles_needed:
            nn = self._norm(needed)
            if rn and nn and (rn in nn or nn in rn):
                return True
            # alias fallback
            resolved = self._resolve(needed)
            if resolved is not None and self._norm(resolved.name) == rn:
                return True
            # keyword overlap: does the needed phrase contain a keyword for this role?
            for kw in kws:
                if kw and (kw in nn or nn in kw):
                    return True
        return False

    def _resolve(self, role: str) -> Agent | None:
        key = role.lower().strip()
        for alias, name in ROLE_ALIASES.items():
            if alias in key:
                return self._find(name)
        return None

    def _route_fixer(self, findings: str) -> Agent | None:
        lowered = findings.lower()
        # longer aliases first to avoid "ai" matching inside words
        for alias, name in sorted(ROLE_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if alias in lowered:
                agent = self._find(name)
                if agent is not None and name != "Tester":
                    return agent
        return None

    # ------------------------------------------------------------------
    @staticmethod
    def _norm(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", name.lower())

    @staticmethod
    def _json_extract(text: str) -> dict | None:
        if not text:
            return None
        candidates = [text]
        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if fence:
            candidates.insert(0, fence.group(1))
        for cand in candidates:
            start = cand.find("{")
            end = cand.rfind("}")
            if start == -1 or end <= start:
                continue
            try:
                data = json.loads(cand[start:end + 1])
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
        return None

    @classmethod
    def _parse_refined(cls, text: str, fallback: str = "") -> tuple[str, list[str]]:
        """Return (refined_prompt, roles_needed) from the Prompt Engineer."""
        data = cls._json_extract(text)
        if not data:
            # not JSON at all -> treat the whole reply as the refined prompt
            stripped = (text or "").strip()
            return (stripped or fallback, [])
        refined = (data.get("refined") or data.get("refined_prompt")
                   or data.get("final") or "")
        roles = data.get("roles_needed") or data.get("roles") or []
        if isinstance(roles, list):
            roles = [str(r) for r in roles]
        else:
            roles = []
        return (refined.strip() or fallback, roles)

    @classmethod
    def _parse_roles(cls, text: str) -> list[str]:
        data = cls._json_extract(text)
        if not data:
            return []
        roles = data.get("roles_needed") or data.get("roles") or \
                data.get("assignments") or []
        if not isinstance(roles, list):
            return []
        out = []
        for r in roles:
            if isinstance(r, dict):
                out.append(str(r.get("role") or r.get("name") or ""))
            else:
                out.append(str(r))
        return [r for r in out if r.strip()]

    # ------------------------------------------------------------------
    def _wait_approval(self, timeout: float = 1800) -> tuple[bool, str | None]:
        """Block until the user approves/edits in the UI (or timeout -> proceed)."""
        self._approve_event.wait(timeout)
        return self._approval["approved"], self._approval["edited"]

    def _emit(self, event: dict):
        if self._sink is not None:
            self._sink(event)

    def _find(self, name: str) -> Agent | None:
        return next((a for a in self.agents if a.name.lower() == name.lower()), None)

    @staticmethod
    def _is_approved(findings: str) -> bool:
        lowered = findings.lower()
        blockers = ["bug", "error", "broken", "fails", "not working", "issue",
                    "fix", "incorrect", "security", "crash", "exception",
                    "does not work", "failing"]
        return not any(b in lowered for b in blockers)
