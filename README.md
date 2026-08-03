# AstraMind 🧠👥 — a local AI company

A **free, fully-local AI company** that runs on your machine (no cloud, no API
keys, **no token limits** — everything is generated locally by Ollama). It can
build apps in **any language** — Python, JavaScript/Node.js, React, Angular,
Vue, HTML/CSS, Swift, Kotlin — whatever fits your task.

It's organised into **8 departments / 15 roles**. A **Prompt Engineer** first
translates your human-language request into a compact, token-efficient prompt
and shows it to **you for approval before the company starts**. Then the company
mobilises only the roles your task needs and builds real files on your machine.

## 📦 Get / reuse this project

Source: **https://github.com/nikhar07/AI_team_prrojects**

```bash
git clone https://github.com/nikhar07/AI_team_prrojects.git
cd AI_team_prrojects
bash setup.sh            # verifies Ollama + pulls the fast model (qwen2.5:1.5b)
python webui.py          # open http://127.0.0.1:8765 in your browser
```

Everything below describes how AstraMind works.

| Department | Role | Job |
|---|---|---|
| **Leadership** | 🧭 **Team Lead** | Chooses which roles to mobilise; writes the final summary |
| **Leadership** | 📋 **Scrum Master** | Turns the task into an ordered sprint plan |
| **Product** | 🎯 **Product Manager** | Requirements & acceptance criteria |
| **Product** | ✍️ **Prompt Engineer** | Translates human language → compact prompt; **asks you to approve before starting** |
| **Design** | 📐 **Architect** | System design & file layout |
| **Design** | 🎨 **UI/UX Designer** | User experience & visual specs |
| **Web** | 🖥️ **Frontend Developer** | Builds the UI / web frontend |
| **Web** | ⚙️ **Backend Developer** | Builds the API / server / core logic |
| **Mobile** | 📱 **iOS Developer** | Builds the iOS (Swift) app |
| **Mobile** | 🤖 **Android Developer** | Builds the Android (Kotlin) app |
| **Platform** | 🚀 **DevOps Engineer** | Docker, CI, requirements, run instructions |
| **Platform** | 📈 **Monitoring Engineer** | Verifies the app runs (health checks) |
| **Quality** | 🧪 **Tester** | Runs & verifies everything; bugs routed back for fixing |
| **Quality** | 📝 **Technical Writer** | Writes README / docs |
| **AI** | 🧠 **AI/ML Engineer** | Adds AI/ML parts when the task needs them |

## How it works

```
  You type a task
        │
        ▼
  ✍️ Prompt Engineer ──► compact prompt + roles  ──►  YOU APPROVE (or edit)
        │
        ▼
  🧭 Team Lead chooses roles ► 📋 Scrum Master sprint ► 📐 Architect design
        │
        ▼
  Build specialists work IN PARALLEL in the shared workspace (only the needed roles)
  (Web / Mobile / Platform / AI), inspecting each other's files as they appear
        │
        ▼
  🧪 Tester verifies ► bugs routed back to the responsible role ► re-tested
  📈 Monitoring checks it runs ► 📝 Technical Writer writes docs
        │
        ▼
  🧭 Team Lead writes the final summary + 📊 a functionality SCORECARD
```

Everything runs through **Ollama** (`http://localhost:11434`), so your data never
leaves the machine and there are **no token limits or API costs**.

## Requirements

- macOS / Linux / Windows (built on macOS)
- **16 GB RAM recommended**
- [Ollama](https://ollama.com) installed and serving
- Python 3.10+ (the tools auto-use the **newest** `python` they can find, e.g. 3.14)

## Setup (one time)

```bash
# 1. Install Ollama  https://ollama.com/download
# 2. Start it and pull a model
ollama serve
ollama pull qwen2.5:1.5b     # FAST — recommended for everyday use
ollama pull qwen2.5:7b       # SMARTER but ~25× slower on Intel Macs
```

**Speed guide for a 16 GB Intel Mac:**

| Model | Speed | Use it when… |
|---|---|---|
| `qwen2.5:1.5b` | ⚡ Fast (~21 tok/s) | Quick demos & everyday tasks |
| `qwen2.5:7b` | 🐢 ~0.7 tok/s | You need smarter output and can wait |

The web UI **auto-sorts models with the fast one selected**, so you can switch
instantly between "fast" and "smart".

## Usage

### 🖥️ 1. Web UI (recommended)

```bash
python webui.py                 # opens http://127.0.0.1:8765
```

Open `http://127.0.0.1:8765`:

- Type a task and click **▶ Start team** — the Prompt Engineer refines it and
  pops up an **approval box** (Approve / Edit / Cancel) before anyone starts.
  The team builds in **any language/framework** you ask for (Python, Node.js,
  React, Angular, Vue, HTML/CSS, Swift, Kotlin, …).
- The **📊 Functionality Scorecard** (0–10 per category + grade) appears in its
  **own section** on the main page as soon as a run finishes (and is remembered
  across refreshes). It reflects what was actually built and the **real test
  run** — tests are executed deterministically (`pytest` / `node --test` /
  `npm test`), not just claimed.
- Click **📱 Open app demo** to open the **real app** the team built in a new
  full-screen window: it serves your output folder over HTTP and shows the
  actual product in a browser — a pure app preview, nothing else.
- **↻ Resume**: if a run is interrupted (lost internet / agent died / reboot),
  a **checkpoint** is saved after every stage. The UI shows a *"Checkpoint
  found"* bar — click **↻ Resume run** to continue from exactly where it
  stopped.
- **Live progress** feed shows every agent's tool calls and reports in real time.
- Company cards show each role's status (working / done / standby).
- Pick your **model** from the dropdown (small = fast, big = smart).

### 🖥️ 2. Command line

```bash
python run_team.py --dir ./output "Build a web todo app in Node.js with a test that passes"
python run_team.py --model qwen2.5:1.5b --dir ./myapp "your task here"
python run_team.py --list-models
python run_team.py --resume --dir ./output   # continue an interrupted run
python run_team.py --fix-rounds 3 ...     # more review/fix loops
```

## Project layout

```
local-ai-team/
├── webui.py             # web UI: prompt, 📱 app demo, checkpoint/resume, live SSE, approval gate, scorecard
├── run_team.py          # command-line launcher (--resume resumes from checkpoint)
├── setup.sh             # one-time setup
├── sample_task.py       # an example task string
└── team/
    ├── llm.py           # Ollama client (stdlib only, fast 1.5b default, parallel generation)
    ├── tools.py         # tools: read/write files, run commands (auto latest-python3)
    ├── agents.py        # Agent class: one-shot vs tool-loop; forces real tool use before finishing
    ├── team.py          # company orchestration (15 roles, parallel build, approval gate, checkpoints, scorecard)
    └── cli.py           # command-line interface
```

**Zero third-party Python dependencies** — only the standard library, talking to
Ollama over HTTP.

## Speed notes

- Advisory roles (Prompt Engineer, Team Lead, Scrum Master, Product Manager,
  Architect) answer in **one fast call** — no slow tool loops.
- **Specialists build IN PARALLEL** (threads), and Ollama is set to run up to
  4 generations concurrently (`num_parallel`) — so multi-core CPUs are actually
  used instead of agents queuing one-after-another.
- Tight step budgets mean fewer LLM round-trips per agent.
- Build/test/docs roles output their files in a simple `<<<FILE:path>>> … <<<END>>>`
  text format and the harness writes them deterministically — this is reliable
  even on small local models (no fragile multi-step tool calling, no invented
  tools, no "I built it" claims without files on disk).
- Tests are executed for real (`pytest` / `node --test` / `npm test`) and the
  result — not the model's word — decides whether a fix round is needed.
- Build roles are told to use `python3` (this machine has no bare `python`), and
  `run_command` auto-fixes `python`/`pip` → the newest interpreter's absolute
  path (`python3`/`pip3`).

## Checkpoints & resume

- After every stage a checkpoint is written to `.ai-team-checkpoint.json` in the
  output directory.
- If the run crashes (lost internet, Ollama restart, agent died, reboot), the
  checkpoint stays — start the run again with `--resume` (CLI) or click
  **↻ Resume run** in the UI and it continues from the last saved stage.
- When a run finishes successfully the checkpoint is automatically cleared.

## Scorecard

At the end of every run the team produces a **📊 Functionality Scorecard**: each
category (Backend API, Frontend UI, Mobile iOS/Android, DevOps, AI/ML, Tests,
Docs, Monitoring) is scored 0–10 with PASS/PARTIAL/FAIL, plus an overall grade
(A–D). Categories for roles that weren't mobilised show **N/A** so the score
reflects only what was actually built. The web UI renders it as animated bars.

## 📱 App demo (see the real app you built)

The **"📱 Open app demo"** button opens a new full-screen window showing the
**actual app** the team produced — not a simulation:

- Your output folder is served over HTTP (a tiny preview server) and the real
  app loads in an iframe, so you can click around and use it.
- If the build has an `index.html` it shows the web app; otherwise it lists the
  files the team created (for CLI / native / library builds).
- The side panel shows the **🧪 Verification** checks the QA agents performed and
  the **📊 Functionality Scorecard** for that build.
- Direct URL: `http://127.0.0.1:8765/demo?dir=./output`
- The preview server also powers a *"Open full screen ↗"* button to pop the app
  out into its own tab.

## Safety notes

- Agents run real commands on your machine. Use it only for tasks you trust and
  review what they change.
- Keep the working directory (`--dir`) scoped to a dedicated folder.
- Results vary with model size — small models make more mistakes. Review their
  work before treating it as final.

## Customising the company

Edit `team/team.py` — `COMPANY_ROLES` defines every role, `BUILD_ORDER` the build
sequence, `ROLE_ALIASES`/`ROLE_KEYWORDS` how work is routed. Add a role there and
it automatically appears in the web UI's department cards.
