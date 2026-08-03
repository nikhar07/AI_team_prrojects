"""Local web UI for AstraMind — a fully-local AI company (Python stdlib only).

Run:
    python webui.py [--port 8765] [--model qwen2.5:7b] [--dir ./output]

Then open http://localhost:8765 in your browser. You get:
  - a prompt box to give the team a task,
  - a live progress feed (SSE) showing each agent's tool calls & reports,
  - a final summary of what the team built.

Endpoints:
  GET  /                 -> the single-page UI
  POST /api/run          -> start a task {task, dir, model} -> {run_id}
  GET  /api/stream?id=.. -> Server-Sent Events of live progress
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from team.llm import LLM  # noqa: E402
from team.team import Team  # noqa: E402

RUNS: dict[str, queue.Queue] = {}  # run_id -> event queue
RUN_TEAMS: dict[str, "Team"] = {}  # run_id -> Team (for approval gate)
LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# App preview — serves the REAL app the agents built, so you can open it in a
# new screen and actually use/demo it (this is the "app demo", not a sim).
# ---------------------------------------------------------------------------
PREVIEW_SERVERS: dict[str, dict] = {}   # abs dir -> {proc, info}
PREVIEW_LOCK = threading.Lock()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_preview(dirpath: str) -> dict:
    """Start an HTTP server serving the built app in `dirpath` (if not already
    running). Returns {url, port, has_index, files, backend, log}."""
    ab = os.path.abspath(dirpath)
    with PREVIEW_LOCK:
        existing = PREVIEW_SERVERS.get(ab)
        if existing and existing["proc"].poll() is None:
            return dict(existing["info"])

    os.makedirs(ab, exist_ok=True)
    port = _free_port()
    logf = open(os.path.join(ab, ".preview.log"), "ab")
    proc = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port),
         "--bind", "127.0.0.1", "--directory", ab],
        stdout=logf, stderr=subprocess.STDOUT,
    )
    # give it a moment, then confirm it's actually up
    time.sleep(0.6)
    if proc.poll() is not None:
        return {"error": "preview server failed to start", "url": None}

    has_index = os.path.exists(os.path.join(ab, "index.html"))
    # best-effort: detect a backend entry so the app can work end-to-end
    backend = None
    for f in ("server.py", "app.py", "main.py", "backend.py"):
        if os.path.exists(os.path.join(ab, f)):
            backend = {"file": f, "note": "backend entry detected (server.py)"}
            break

    try:
        files = sorted(os.listdir(ab))[:40]
    except OSError:
        files = []

    info = {
        "url": f"http://127.0.0.1:{port}/",
        "port": port,
        "dir": ab,
        "has_index": has_index,
        "files": files,
        "backend": backend,
        "log": os.path.join(ab, ".preview.log"),
    }
    with PREVIEW_LOCK:
        PREVIEW_SERVERS[ab] = {"proc": proc, "info": info}
    return dict(info)


def stop_preview(dirpath: str):
    ab = os.path.abspath(dirpath)
    with PREVIEW_LOCK:
        entry = PREVIEW_SERVERS.pop(ab, None)
    if entry:
        try:
            entry["proc"].terminate()
        except Exception:  # noqa: BLE001
            pass


def start_team_run(task: str, workdir: str, model: str, host: str,
                   resume: bool = False) -> str:
    """Run the company in a background thread, pushing events into a queue.

    `resume=True` continues from the checkpoint saved in workdir, so an
    interrupted run (lost internet / agent died) can pick up where it stopped.
    """
    run_id = uuid.uuid4().hex[:12]
    q: queue.Queue = queue.Queue()
    RUNS[run_id] = q

    def worker():
        def sink(event: dict):
            print("SINK:", event.get("type"), event.get("agent") or event.get("stage") or "", flush=True)
            q.put({"type": "event", **event})

        try:
            print("WORKER: start", run_id, "resume=", resume, flush=True)
            q.put({"type": "meta", "run_id": run_id, "model": model,
                   "task": task, "dir": workdir, "started": time.time(),
                   "resume": resume})
            print("WORKER: meta queued", flush=True)
            os.makedirs(workdir, exist_ok=True)
            llm = LLM(model=model, host=host)
            team = Team(llm=llm, project_dir=os.path.abspath(workdir),
                        event_sink=sink).build_company()
            with LOCK:
                RUN_TEAMS[run_id] = team
            print("WORKER: team built, calling run...", flush=True)
            sink({"type": "stage", "stage": "Company",
                  "content": "Company ready: Leadership · Product · Design · Web · Mobile · Platform · Quality · AI"})
            report = team.run(task, fix_rounds=2, verbose=False, gate=True,
                              resume=resume)
            print("WORKER: run finished", flush=True)
            sink({"type": "report", "report": report})
            sink({"type": "done", "ok": True})
        except Exception as exc:  # noqa: BLE001
            print("WORKER ERROR:", exc, flush=True)
            sink({"type": "error", "message": str(exc)})
            sink({"type": "done", "ok": False})
        finally:
            with LOCK:
                RUN_TEAMS.pop(run_id, None)
            q.put({"type": "__end__"})
            print("WORKER: end", run_id, flush=True)

    threading.Thread(target=worker, daemon=True).start()
    return run_id


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AstraMind — mission control</title>
<style>
  :root {
    --bg:#070a14; --panel:rgba(20,25,41,.72); --panel2:#161c30;
    --line:rgba(120,140,200,.16); --text:#eef1fa; --muted:#8b95b3;
    --accent:#5b8cff; --accent2:#8b5bff; --good:#3ddc84; --warn:#f5b942;
    --bad:#ff5c5c; --arch:#c792ea; --dev:#5b8cff; --rev:#3ddc84;
    --glow1:rgba(91,140,255,.28); --glow2:rgba(139,91,255,.25);
  }
  * { box-sizing:border-box; }
  html,body { margin:0; }
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
         background:var(--bg); color:var(--text); min-height:100vh; overflow-x:hidden; }

  /* ---- animated aurora background ---- */
  .aurora { position:fixed; inset:0; z-index:-1; overflow:hidden;
            background:radial-gradient(1200px 800px at 15% -10%, #101736 0%, transparent 60%),
                       radial-gradient(1000px 700px at 110% 20%, #1a1136 0%, transparent 55%); }
  .aurora .blob { position:absolute; border-radius:50%; filter:blur(80px); opacity:.5;
                  mix-blend-mode:screen; animation:drift 22s ease-in-out infinite alternate; }
  .aurora .b1 { width:480px; height:480px; left:-120px; top:-80px; background:var(--glow1); }
  .aurora .b2 { width:420px; height:420px; right:-100px; top:30%; background:var(--glow2);
                animation-delay:-6s; animation-duration:26s; }
  .aurora .b3 { width:360px; height:360px; left:35%; bottom:-120px; background:rgba(61,220,132,.16);
                animation-delay:-12s; animation-duration:30s; }
  @keyframes drift { 0%{transform:translate(0,0) scale(1);} 50%{transform:translate(60px,40px) scale(1.15);} 100%{transform:translate(-40px,80px) scale(.95);} }

  header { position:sticky; top:0; z-index:40; display:flex; align-items:center; gap:14px;
           padding:14px 26px; background:rgba(7,10,20,.72); backdrop-filter:blur(14px);
           border-bottom:1px solid var(--line); }
  .brand { display:flex; align-items:center; gap:12px; }
  .brand .orb { width:38px; height:38px; border-radius:12px; display:grid; place-items:center;
                font-size:20px; background:linear-gradient(135deg,#2b3cff,#8b5bff);
                box-shadow:0 0 18px var(--glow1); animation:orb 4s ease-in-out infinite; }
  @keyframes orb { 50%{ box-shadow:0 0 30px var(--glow2); transform:scale(1.06) rotate(4deg);} }
  .brand h1 { margin:0; font-size:20px; font-weight:800; letter-spacing:-.02em;
              background:linear-gradient(90deg,#fff,#b9c8ff); -webkit-background-clip:text;
              background-clip:text; -webkit-text-fill-color:transparent; }
  .brand .sub { font-size:11px; color:var(--muted); margin-top:1px; }
  header .badge { margin-left:auto; background:var(--panel); border:1px solid var(--line);
         padding:7px 14px; border-radius:20px; font-size:12px; color:var(--muted);
         display:flex; align-items:center; gap:8px; }
  header .badge .pulse-dot { width:8px; height:8px; border-radius:50%; background:var(--good);
                             box-shadow:0 0 8px var(--good); animation:blink 1.6s infinite; }
  @keyframes blink { 50%{opacity:.35;} }

  .wrap { max-width:1180px; margin:0 auto; padding:24px; display:grid;
          grid-template-columns: 1fr 380px; gap:22px; align-items:start; }
  @media (max-width:960px){ .wrap{grid-template-columns:1fr;} }

  .card { background:var(--panel); border:1px solid var(--line); border-radius:16px;
          padding:18px; backdrop-filter:blur(10px); box-shadow:0 8px 30px rgba(0,0,0,.25);
          transition:transform .18s ease, box-shadow .18s ease, border-color .2s ease;
          animation:cardin .5s ease both; }
  .card:hover { transform:translateY(-2px); box-shadow:0 14px 40px rgba(0,0,0,.4);
                border-color:rgba(120,140,200,.3); }
  @keyframes cardin { from{opacity:0; transform:translateY(10px);} to{opacity:1; transform:none;} }

  textarea { width:100%; min-height:104px; background:rgba(10,13,24,.7); color:var(--text);
             border:1px solid var(--line); border-radius:12px; padding:13px;
             font-size:14px; resize:vertical; font-family:inherit; transition:border-color .2s, box-shadow .2s; }
  textarea:focus{ outline:none; border-color:var(--accent); box-shadow:0 0 0 3px rgba(91,140,255,.18); }

  .row { display:flex; gap:10px; margin-top:12px; flex-wrap:wrap; align-items:center; }
  button { background:linear-gradient(135deg,var(--accent),var(--accent2)); color:#fff;
           border:none; border-radius:10px; padding:10px 18px; font-size:14px; font-weight:700;
           cursor:pointer; transition:transform .12s ease, box-shadow .2s ease, opacity .2s;
           box-shadow:0 4px 16px rgba(91,140,255,.35); }
  button:hover:not(:disabled){ transform:translateY(-1px); box-shadow:0 8px 24px rgba(91,140,255,.5); }
  button:active:not(:disabled){ transform:scale(.97); }
  button:disabled{ opacity:.45; cursor:not-allowed; }
  button.ghost { background:rgba(255,255,255,.05); color:var(--text); border:1px solid var(--line);
                 box-shadow:none; font-weight:600; }
  button.ghost:hover:not(:disabled){ background:rgba(255,255,255,.1); box-shadow:none; }
  select, input[type=text]{ background:rgba(10,13,24,.7); color:var(--text);
           border:1px solid var(--line); border-radius:10px; padding:8px 10px; font-size:13px; }
  .hint{ color:var(--muted); font-size:12px; margin-top:9px; line-height:1.5; }
  h2 { font-size:12px; text-transform:uppercase; letter-spacing:.1em; color:var(--muted);
       margin:0 0 12px; display:flex; align-items:center; gap:8px; }

  .status { display:flex; align-items:center; gap:9px; font-size:13px; color:var(--muted);
            margin-top:14px; }
  .dot { width:10px; height:10px; border-radius:50%; background:var(--muted); position:relative; flex-shrink:0; }
  .dot.live { background:var(--accent); animation:pulseRing 1.4s infinite; }
  .dot.live::after { content:""; position:absolute; inset:-5px; border-radius:50%;
         border:2px solid rgba(91,140,255,.5); animation:ping 1.4s ease-out infinite; }
  .dot.ok { background:var(--good); box-shadow:0 0 10px var(--good); }
  .dot.bad{ background:var(--bad); box-shadow:0 0 10px var(--bad); }
  @keyframes pulseRing { 50%{opacity:.4;} }
  @keyframes ping { 0%{transform:scale(.6); opacity:1;} 100%{transform:scale(1.6); opacity:0;} }

  /* ---- phase stepper ---- */
  .stepper { display:flex; gap:6px; margin:4px 0 16px; flex-wrap:wrap; }
  .step-chip { flex:1; min-width:96px; text-align:center; padding:8px 6px; border-radius:10px;
               border:1px solid var(--line); background:rgba(10,13,24,.5); font-size:11px;
               color:var(--muted); transition:all .3s ease; position:relative; overflow:hidden; }
  .step-chip .si { font-size:15px; display:block; margin-bottom:2px; }
  .step-chip.done { border-color:rgba(61,220,132,.4); color:var(--good);
                    background:rgba(61,220,132,.08); }
  .step-chip.done .si{ animation:pop .4s ease; }
  .step-chip.active { border-color:var(--accent); color:#fff;
                      background:linear-gradient(135deg,rgba(91,140,255,.22),rgba(139,91,255,.22));
                      box-shadow:0 0 16px rgba(91,140,255,.25); }
  .step-chip.active .si { animation:floaty 1.6s ease-in-out infinite; display:inline-block; }
  @keyframes pop { 0%{transform:scale(.3);} 60%{transform:scale(1.4);} 100%{transform:scale(1);} }
  @keyframes floaty { 50%{ transform:translateY(-3px);} }

  /* ---- activity banner ---- */
  .activity { display:flex; align-items:center; gap:12px; padding:12px 14px; border-radius:12px;
              background:linear-gradient(90deg,rgba(91,140,255,.12),rgba(139,91,255,.12));
              border:1px solid rgba(91,140,255,.25); margin-bottom:12px; min-height:54px; }
  .activity .ai { font-size:24px; animation:floaty 1.8s ease-in-out infinite; flex-shrink:0; }
  .activity .at { flex:1; font-size:13.5px; line-height:1.4; }
  .activity .typing { display:inline-flex; gap:4px; margin-left:6px; vertical-align:middle; }
  .activity .typing span { width:5px; height:5px; border-radius:50%; background:var(--accent);
        animation:tdot 1.2s infinite; }
  .activity .typing span:nth-child(2){ animation-delay:.2s; } .activity .typing span:nth-child(3){ animation-delay:.4s; }
  @keyframes tdot { 0%,60%,100%{opacity:.25; transform:translateY(0);} 30%{opacity:1; transform:translateY(-3px);} }

  #log { margin-top:4px; max-height:430px; overflow:auto; font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
         font-size:12px; line-height:1.55; background:rgba(10,13,24,.55); border:1px solid var(--line);
         border-radius:12px; padding:12px; }
  #log .l{ margin:3px 0; animation:slidein .25s ease both; }
  @keyframes slidein { from{opacity:0; transform:translateX(-8px);} to{opacity:1; transform:none;} }
  .muted{ color:var(--muted);} .arch{ color:var(--arch);} .dev{ color:var(--dev);}
  .rev{ color:var(--rev);} .err{ color:var(--bad);} .warn{ color:var(--warn);}
  .good{ color:var(--good);} .toolc{ color:var(--accent);} .mgr{ color:#f0c36d;}
  .ops{ color:#b18cff;} .test{ color:#58a6ff;}

  #report { margin-top:14px; white-space:pre-wrap; font-size:13px; line-height:1.6;
            background:rgba(10,13,24,.55); border:1px solid var(--line); border-radius:12px;
            padding:14px; max-height:420px; overflow:auto; display:none; }
  .repsec { margin-bottom:14px; }
  .repsec .reptitle { font-size:11px; font-weight:700; color:var(--muted);
                      text-transform:uppercase; letter-spacing:.06em; margin-bottom:4px; }
  .repsec pre { margin:0; white-space:pre-wrap; font-family:ui-monospace,Menlo,monospace;
                font-size:12px; line-height:1.55; }

  .dept { margin-bottom:14px; }
  .dept h3 { font-size:11px; text-transform:uppercase; letter-spacing:.1em;
             color:var(--muted); margin:0 0 8px; border-bottom:1px solid var(--line);
             padding-bottom:6px; }
  .dept .agents { display:flex; flex-direction:column; gap:8px; }
  .agent { background:rgba(255,255,255,.035); border:1px solid var(--line); border-radius:12px;
           padding:10px 12px; transition:all .3s ease; position:relative; }
  .agent.standby { opacity:.5; }
  .agent.working { border-color:rgba(91,140,255,.6); background:rgba(91,140,255,.08);
                   box-shadow:0 0 18px rgba(91,140,255,.22); animation:workglow 1.8s ease-in-out infinite; }
  @keyframes workglow { 50%{ box-shadow:0 0 26px rgba(139,91,255,.35);} }
  .agent.done { border-color:rgba(61,220,132,.45); background:rgba(61,220,132,.06); }
  .agent .head { display:flex; align-items:center; gap:9px; font-weight:700; font-size:13.5px; }
  .agent .ava { width:30px; height:30px; border-radius:9px; display:grid; place-items:center;
                font-size:15px; background:rgba(255,255,255,.06); border:1px solid var(--line);
                flex-shrink:0; }
  .agent.working .ava { background:linear-gradient(135deg,rgba(91,140,255,.3),rgba(139,91,255,.3));
                        box-shadow:0 0 14px rgba(91,140,255,.4); animation:avaPulse 1.2s infinite; }
  @keyframes avaPulse { 50%{ transform:scale(1.12);} }
  .agent.done .ava { background:rgba(61,220,132,.18); border-color:rgba(61,220,132,.5); }
  .agent .role { color:var(--muted); font-weight:400; font-size:11px; display:block; }
  .agent .state { margin-left:auto; font-size:10px; font-weight:700; text-transform:uppercase;
                  letter-spacing:.05em; color:var(--muted); display:flex; align-items:center; gap:6px; }
  .agent .state .working-dots { display:inline-flex; gap:3px; }
  .agent .state .working-dots i { width:4px; height:4px; border-radius:50%; background:var(--accent);
        animation:tdot 1s infinite; }
  .agent .state .working-dots i:nth-child(2){ animation-delay:.15s; }
  .agent .state .working-dots i:nth-child(3){ animation-delay:.3s; }
  .agent.done .state { color:var(--good); }
  .agent .steps { margin-top:8px; display:flex; flex-direction:column; gap:4px;
                  max-height:120px; overflow:auto; font-family:ui-monospace,Menlo,monospace;
                  font-size:11px; }
  .step { padding:4px 6px; border-radius:6px; background:rgba(0,0,0,.25); white-space:nowrap;
          overflow:hidden; text-overflow:ellipsis; animation:slidein .2s ease both; }
  .step .tool{ color:var(--accent); } .step .done{ color:var(--good); }

  .modal { position:fixed; inset:0; background:rgba(5,7,14,.75); display:none;
           align-items:center; justify-content:center; z-index:60; padding:20px;
           backdrop-filter:blur(6px); }
  .modal.show { display:flex; animation:fadein .25s ease; }
  @keyframes fadein { from{opacity:0;} to{opacity:1;} }
  .modal .box { background:var(--panel); border:1px solid var(--accent); border-radius:16px;
                max-width:760px; width:100%; padding:22px; box-shadow:0 20px 60px rgba(0,0,0,.5);
                animation:popup .3s cubic-bezier(.2,.9,.3,1.2); }
  @keyframes popup { from{opacity:0; transform:scale(.9) translateY(10px);} to{opacity:1; transform:none;} }
  .modal .box h3 { margin:0 0 6px; font-size:16px; }
  .modal .box .sub { color:var(--muted); font-size:12px; margin-bottom:12px; }
  .modal .box textarea { min-height:160px; font-size:13px; }
  .modal .box .roles { display:flex; flex-wrap:wrap; gap:6px; margin:12px 0; }
  .modal .box .roles span { background:rgba(91,140,255,.12); border:1px solid rgba(91,140,255,.3);
          padding:4px 10px; border-radius:14px; font-size:12px; color:#cfe0ff; }
  .waiting { color:var(--warn); font-size:13px; margin-left:6px; }

  /* scorecard */
  .scorecard { border:1px solid var(--line); border-radius:14px; padding:14px;
               background:rgba(0,0,0,.25); }
  .scorecard h3 { margin:0 0 12px; font-size:15px; }
  .sc-row { display:flex; align-items:center; gap:10px; margin:8px 0; }
  .sc-name { width:130px; font-size:12px; flex-shrink:0; }
  .sc-bar { flex:1; height:12px; background:rgba(0,0,0,.35); border:1px solid var(--line);
            border-radius:6px; overflow:hidden; position:relative; }
  .sc-fill { height:100%; width:0; border-radius:6px; transition:width 1s cubic-bezier(.2,.8,.2,1);
             background-size:200% 100%; animation:shimmer 2.4s linear infinite; }
  @keyframes shimmer { 0%{background-position:0 0;} 100%{background-position:200% 0;} }
  .sc-score { width:46px; text-align:right; font-size:12px; font-variant-numeric:tabular-nums; font-weight:700; }
  .sc-chip { font-size:10px; font-weight:700; padding:2px 8px; border-radius:10px;
             text-transform:uppercase; width:66px; text-align:center; flex-shrink:0; }
  .sc-chip.PASS{ background:rgba(61,220,132,.15); color:var(--good); }
  .sc-chip.PARTIAL{ background:rgba(245,185,66,.15); color:var(--warn); }
  .sc-chip.FAIL{ background:rgba(255,92,92,.15); color:var(--bad); }
  .sc-chip.N-A{ background:rgba(255,255,255,.05); color:var(--muted); }
  .sc-overall { margin-top:12px; padding-top:12px; border-top:1px solid var(--line);
                display:flex; justify-content:space-between; align-items:center; font-size:14px; }
  .sc-grade { font-size:34px; font-weight:800; line-height:1;
              background:linear-gradient(135deg,#fff,#9db8ff); -webkit-background-clip:text;
              background-clip:text; -webkit-text-fill-color:transparent;
              animation:gradepop .6s cubic-bezier(.2,.9,.3,1.4); }
  @keyframes gradepop { from{opacity:0; transform:scale(.4);} to{opacity:1; transform:scale(1);} }

  /* confetti canvas */
  #confetti { position:fixed; inset:0; pointer-events:none; z-index:100; }
  ::-webkit-scrollbar{ width:9px; height:9px; }
  ::-webkit-scrollbar-thumb{ background:rgba(120,140,200,.25); border-radius:6px; }
  ::-webkit-scrollbar-track{ background:transparent; }
</style>
</head>
<body>
<canvas id="confetti"></canvas>
<div class="aurora"><div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div></div>

<header>
  <div class="brand">
    <div class="orb">🧠</div>
    <div>
      <h1>AstraMind</h1>
      <div class="sub">fully-local AI company · no token limits · via Ollama</div>
    </div>
  </div>
  <div class="badge"><span class="pulse-dot"></span><span id="modelBadge">model: loading…</span></div>
</header>

<div class="wrap">
  <div style="display:flex;flex-direction:column;gap:20px">
    <div class="card">
      <h2>🚀 Give your team a task</h2>
      <textarea id="task" placeholder='e.g.  Build a web todo app (Python, Node, React, Angular — your choice) with add/list/complete/delete, persisted, plus tests that pass.'></textarea>
      <div class="row">
        <button id="runBtn" onclick="startRun()">▶ Start team</button>
        <button class="ghost" id="demoBtn" onclick="openAppDemo()">📱 Open app demo</button>
        <button class="ghost" id="stopBtn" onclick="stopRun()" disabled>⏹ Stop</button>
        <select id="modelSel" title="Model (small = fast)"></select>
        <select id="dirSel" title="Output directory"></select>
        <input type="text" id="dirInput" value="./output" placeholder="./output">
      </div>
      <div class="hint">The team can build in <b>any language</b> — Python, Node.js, React, Angular, Vue, HTML/CSS, Swift, Kotlin. After it finishes, the <b>📊 scorecard</b> appears on the right, and <b>📱 Open app demo</b> opens the <b>real app</b> in a new screen.</div>
      <div class="status"><span class="dot" id="dot"></span><span id="statusText">Idle — tell your team what to build</span></div>
    </div>

    <div class="card" id="resumeBar" style="display:none;border-color:rgba(245,185,66,.5)">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        <span style="font-size:16px">↻</span>
        <div style="flex:1;font-size:13px">
          <b>Checkpoint found.</b> An interrupted run was saved. Resume it from where it stopped — no need to start over.
          <div class="muted" id="resumeInfo" style="font-size:11px;margin-top:2px"></div>
        </div>
        <button id="resumeBtn" onclick="resumeRun()">↻ Resume run</button>
        <button class="ghost" onclick="clearResume()">✖ Discard</button>
      </div>
    </div>

    <div class="card">
      <h2>🛰️ Mission control <span class="muted" style="text-transform:none;letter-spacing:0;font-size:11px">— live activity</span></h2>
      <div class="stepper" id="stepper"></div>
      <div class="activity" id="activity">
        <div class="ai">🌙</div>
        <div class="at" id="activityText">Team is idle. Give them a task to kick off the mission.</div>
      </div>
      <div id="log"><div class="l muted">— waiting for a task —</div></div>
    </div>
  </div>

  <div style="display:flex;flex-direction:column;gap:20px">
    <div class="card">
      <h2>🏢 Company — departments & roles</h2>
      <div id="org"></div>
    </div>
    <div class="card">
      <h2>📊 Functionality Scorecard</h2>
      <div id="scorecard"><div class="muted">No scorecard yet — run a task first.</div></div>
    </div>
    <div class="card">
      <h2>📄 Final report</h2>
      <div id="report">Company hasn't finished a task yet.</div>
    </div>
  </div>
</div>

<!-- Prompt Engineer approval modal -->
<div class="modal" id="approveModal">
  <div class="box">
    <h3>✍️ Prompt Engineer — please review before the company starts</h3>
    <div class="sub">Your request was refined into a compact, token-efficient prompt. Approve it, edit it, or cancel. The company will not start until you approve.</div>
    <textarea id="approvePrompt"></textarea>
    <div class="roles" id="approveRoles"></div>
    <div class="row">
      <button onclick="approvePrompt()">✅ Approve & start</button>
      <button class="ghost" onclick="approvePrompt(true)">✏️ Approve my edited version</button>
      <button class="ghost" onclick="cancelPrompt()" style="margin-left:auto">✖ Cancel</button>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
let es = null, runId = null, busy = false;

async function init(){
  try {
    const r = await fetch('/api/models');
    const m = await r.json();
    const sel = $('modelSel');
    if (m.models && m.models.length) {
      // sort: small/fast models first
      const order = ['1.5b','3b','7b','8b','13b','14b','70b'];
      const sorted = [...m.models].sort((a,b)=>{
        const ia = order.findIndex(o=>a.toLowerCase().includes(o));
        const ib = order.findIndex(o=>b.toLowerCase().includes(o));
        return (ia<0?99:ia)-(ib<0?99:ib);
      });
      sorted.forEach(name=>{
        const o = document.createElement('option'); o.value = name; o.textContent = name;
        if (name.toLowerCase().includes('1.5b') || name.toLowerCase().includes('3b')) o.textContent += ' ⚡';
        sel.appendChild(o);
      });
      $('modelBadge').textContent = 'models: ' + m.models.length + ' ready';
    } else {
      $('modelBadge').textContent = 'model: none found (ollama pull qwen2.5:1.5b)';
    }
  } catch(e){ $('modelBadge').textContent = 'model: server unreachable'; }
}
init();

// keep an eye on the output dir for a saved checkpoint (resume support)
$('dirInput').addEventListener('input', () => { checkResume(); loadSavedReport(); });
$('dirInput').addEventListener('change', () => { checkResume(); loadSavedReport(); });
setTimeout(checkResume, 400);
setTimeout(loadSavedReport, 400);

function addLog(cls, text){
  const div = document.createElement('div');
  div.className = 'l ' + cls;
  div.textContent = text;
  $('log').appendChild(div);
  $('log').scrollTop = $('log').scrollHeight;
}
function agentClass(name){
  const n = (name||'').toLowerCase();
  if (n.includes('lead') || n.includes('scrum') || n.includes('manager')) return 'mgr';
  if (n.includes('architect') || n.includes('design')) return 'arch';
  if (n.includes('prompt')) return 'warn';
  if (n.includes('frontend') || n.includes('ui')) return 'dev';
  if (n.includes('backend') || n.includes('api')) return 'dev';
  if (n.includes('ios') || n.includes('android')) return 'test';
  if (n.includes('devops') || n.includes('monitor')) return 'ops';
  if (n.includes('test')) return 'test';
  if (n.includes('writer')) return 'good';
  if (n.includes('ai') || n.includes('ml')) return 'arch';
  return '';
}

// Company org: name -> [department, icon]
const COMPANY = [
  ['Team Lead','Leadership','🧭'],
  ['Scrum Master','Leadership','📋'],
  ['Product Manager','Product','🎯'],
  ['Prompt Engineer','Product','✍️'],
  ['Architect','Design','📐'],
  ['UI/UX Designer','Design','🎨'],
  ['Frontend Developer','Web','🖥️'],
  ['Backend Developer','Web','⚙️'],
  ['iOS Developer','Mobile','📱'],
  ['Android Developer','Mobile','🤖'],
  ['DevOps Engineer','Platform','🚀'],
  ['Monitoring Engineer','Platform','📈'],
  ['Tester','Quality','🧪'],
  ['Technical Writer','Quality','📝'],
  ['AI/ML Engineer','AI','🧠'],
];

function renderOrg(){
  const org = $('org');
  org.innerHTML = '';
  const depts = [...new Set(COMPANY.map(c=>c[1]))];
  for (const d of depts){
    const wrap = document.createElement('div');
    wrap.className = 'dept';
    const h = document.createElement('h3');
    h.textContent = d;
    const list = document.createElement('div');
    list.className = 'agents';
    for (const [name, dept, icon] of COMPANY){
      if (dept !== d) continue;
      const el = document.createElement('div');
      el.className = 'agent standby';
      el.id = 'a-' + name;
      el.innerHTML = '<div class="head"><div class="ava">'+icon+'</div><div>'+name+
        '<span class="role"></span></div><span class="state">standby</span></div><div class="steps"></div>';
      list.appendChild(el);
    }
    wrap.appendChild(h); wrap.appendChild(list);
    org.appendChild(wrap);
  }
}
renderOrg();

// ---- phase stepper: Plan → Design → Build → Verify → Ship ----
const PHASES = [
  ['📝','Plan'], ['📐','Design'], ['🏗️','Build'],
  ['🧪','Verify'], ['🚀','Ship']
];
function renderStepper(){
  $('stepper').innerHTML = PHASES.map((p,i)=>
    '<div class="step-chip" id="phase-'+i+'"><span class="si">'+p[0]+'</span>'+p[1]+'</div>'
  ).join('');
}
renderStepper();
function setPhase(idx){
  PHASES.forEach((_,i)=>{
    const el = $('phase-'+i);
    if (!el) return;
    el.className = 'step-chip' + (i < idx ? ' done' : i === idx ? ' active' : '');
  });
}

// live activity banner
function setActivity(icon, text){
  $('activity').querySelector('.ai').textContent = icon || '⚡';
  const t = $('activityText');
  t.textContent = text || '';
  // add typing dots when we're mid-task (icon has no completion feel)
  if (icon && !text.toLowerCase().includes('complete') && !text.toLowerCase().includes('done')
      && !text.toLowerCase().includes('idle') && !text.toLowerCase().includes('finished')) {
    if (!t.querySelector('.typing')){
      const ty = document.createElement('span');
      ty.className = 'typing';
      ty.innerHTML = '<span></span><span></span><span></span>';
      t.appendChild(ty);
    }
  } else {
    const ty = t.querySelector('.typing'); if (ty) ty.remove();
  }
}

function agentState(name, state){
  const el = $('a-' + name);
  if (!el) return;
  el.classList.remove('working','done');
  const st = el.querySelector('.state');
  if (state === 'working…' || state === 'running tool…'){
    el.classList.add('working');
    st.innerHTML = '<span class="working-dots"><i></i><i></i><i></i></span> working';
  } else if (state === 'done ✓'){
    el.classList.add('done'); el.classList.remove('standby');
    st.textContent = '✓ done';
  } else if (state === 'standby'){
    el.classList.add('standby'); st.textContent = 'standby';
  } else if (state === 'idle'){
    el.classList.remove('standby'); st.textContent = 'idle';
  } else {
    el.classList.remove('standby'); st.textContent = state;
  }
}
function agentStep(name, cls, text){
  const el = $('a-' + name);
  if (!el) return;
  const steps = el.querySelector('.steps');
  const div = document.createElement('div');
  div.className = 'step ' + cls;
  div.textContent = text;
  steps.appendChild(div);
  steps.scrollTop = steps.scrollHeight;
  // keep a cap
  while (steps.children.length > 60) steps.removeChild(steps.firstChild);
}

async function startRun(){
  if (busy) return;
  const task = $('task').value.trim();
  if (!task) { addLog('err', 'Please enter a task first.'); return; }
  const dir = $('dirInput').value.trim() || './output';
  busy = true;
  $('runBtn').disabled = true; $('stopBtn').disabled = false;
  $('statusText').textContent = 'Starting team…';
  $('dot').className = 'dot live';
  $('log').innerHTML = '';
  $('report').style.display = 'none';
  setPhase(0);
  setActivity('🚀','Waking up the team — mobilising departments…');
  $('scorecard').innerHTML = '<div class="muted">Working — the scorecard appears when the team finishes.</div>';
  COMPANY.forEach(c=>{ agentState(c[0],'standby'); const el=$('a-'+c[0]); if(el) el.querySelector('.steps').innerHTML=''; });
  try {
    const r = await fetch('/api/run', { method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ task, dir, model: $('modelSel').value }) });
    const data = await r.json();
    if (!data.run_id) throw new Error(data.error || 'no run id');
    runId = data.run_id;
    connectStream(runId);
  } catch(e){ addLog('err', 'Start failed: ' + e.message); resetBusy(); }
}

// ---- 📱 Open the REAL app the team built in a new screen ----
// This is the "app demo": it serves the actual output folder over HTTP and
// opens it so you can see & use the real product (QA verification panel only;
// the 📊 scorecard lives in its own section on the main page).
function openAppDemo(){
  const dir = $('dirInput').value.trim() || './output';
  const win = window.open('/demo?dir=' + encodeURIComponent(dir), 'aiteam-appdemo', 'width=1280,height=900');
  if (!win) location.href = '/demo?dir=' + encodeURIComponent(dir);  // popup blocked -> same tab
}

// ---- ↻ Resume an interrupted run from its checkpoint ----
async function resumeRun(){
  if (busy) return;
  const task = $('task').value.trim();
  const dir = $('dirInput').value.trim() || './output';
  busy = true;
  $('resumeBar').style.display = 'none';
  $('runBtn').disabled = true; $('stopBtn').disabled = false;
  $('statusText').textContent = 'Resuming from checkpoint…';
  $('dot').className = 'dot live';
  $('log').innerHTML = '';
  $('report').style.display = 'none';
  setPhase(0);
  setActivity('↻','Resuming the mission from the last checkpoint…');
  COMPANY.forEach(c=>{ agentState(c[0],'standby'); const el=$('a-'+c[0]); if(el) el.querySelector('.steps').innerHTML=''; });
  try {
    const r = await fetch('/api/run', { method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ task, dir, model: $('modelSel').value, resume: true }) });
    const data = await r.json();
    if (!data.run_id) throw new Error(data.error || 'no run id');
    runId = data.run_id;
    connectStream(runId);
  } catch(e){ addLog('err', 'Resume failed: ' + e.message); resetBusy(); }
}
function clearResume(){
  $('resumeBar').style.display = 'none';
  fetch('/api/checkpoint?delete=1&dir=' + encodeURIComponent($('dirInput').value.trim() || './output')).catch(()=>{});
}
async function checkResume(){
  const dir = $('dirInput').value.trim() || './output';
  const bar = $('resumeBar');
  try {
    const r = await fetch('/api/checkpoint?dir=' + encodeURIComponent(dir));
    const d = await r.json();
    if (d.exists && !busy){
      $('resumeInfo').textContent = 'Stage ' + d.stage + ' (' + d.stage_name + ') · ' +
        d.sections + ' section(s) saved · task: ' + String(d.task||'').slice(0,70);
      bar.style.display = 'block';
    } else {
      bar.style.display = 'none';
    }
  } catch(e){ bar.style.display = 'none'; }
}

// ---- report renderer (the scorecard now lives in its own section) ----
function esc(s){ return String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function renderReport(report){
  let html = '';
  for (const [k,v] of Object.entries(report)){
    if (k === 'scorecard') continue;
    html += '<div class="repsec"><div class="reptitle">'+esc(k)+'</div><pre>'+esc(v)+'</pre></div>';
  }
  return html;
}

// ---- 📊 Functionality Scorecard — its own dedicated section on this page ----
function renderScorecard(report){
  const box = $('scorecard');
  if (!report || !report.scorecard){
    box.innerHTML = '<div class="muted">No scorecard yet — run a task first.</div>';
    return;
  }
  const sc = report.scorecard;
  let html = '<div class="scorecard"><h3>📊 Functionality Scorecard</h3>';
  (sc.rows||[]).forEach(r=>{
    const status = r.status==='N/A' ? 'N-A' : r.status;
    const score = r.score==null ? 'N/A' : r.score;
    const pct = r.score==null ? 0 : (r.score*10);
    const grad = r.status==='PASS' ? 'linear-gradient(90deg,#1fae56,#3ddc84)' :
                 (r.status==='PARTIAL' ? 'linear-gradient(90deg,#d19a22,#f5b942)' :
                  'linear-gradient(90deg,#d14040,#ff5c5c)');
    html += '<div class="sc-row"><div class="sc-name">'+esc(r.name)+'</div>'+
      '<div class="sc-bar"><div class="sc-fill" data-pct="'+pct+'" style="background:'+grad+'"></div></div>'+
      '<div class="sc-score">'+score+'/10</div><span class="sc-chip '+status+'">'+status+'</span></div>';
  });
  const gradeColor = sc.grade==='A' ? 'var(--good)' : (sc.grade==='B' ? 'var(--accent)' : 'var(--warn)');
  html += '<div class="sc-overall"><span>Overall functionality</span>'+
    '<span style="display:flex;align-items:center;gap:12px">'+
    (sc.overall==null ? '—' : sc.overall+' / 10')+
    '<span class="sc-grade" style="color:'+gradeColor+'">'+esc(sc.grade)+'</span></span></div>';
  html += '</div>';
  box.innerHTML = html;
  requestAnimationFrame(()=>{ requestAnimationFrame(()=>{
    box.querySelectorAll('.sc-fill').forEach(el=>{ el.style.width = el.dataset.pct + '%'; });
  }); });
}

// Load a saved report/scorecard for the current dir (survives a refresh).
function loadSavedReport(){
  const dir = $('dirInput').value.trim() || './output';
  let report = null;
  try { report = JSON.parse(localStorage.getItem('aiteam:report:' + dir) || 'null'); } catch(e){}
  renderScorecard(report);
  if (report && Object.keys(report).length){
    $('report').style.display = 'block';
    $('report').innerHTML = renderReport(report);
  }
}

// ---- ⚡ Fast demo: plays a simulated company run so you can see everything work ----
function runDemo(){
  if (busy) return;
  const task = $('task').value.trim() || 'Build a web app: backend /api/hello, frontend page, Dockerfile, passing test.';
  const dir = $('dirInput').value.trim() || './output';
  busy = true;
  $('runBtn').disabled = true; $('stopBtn').disabled = true; $('demoBtn').disabled = true;
  $('statusText').textContent = 'Demo mode — fast simulated run…';
  $('dot').className = 'dot live';
  $('log').innerHTML = '';
  $('report').style.display = 'none';
  COMPANY.forEach(c=>{ agentState(c[0],'standby'); const el=$('a-'+c[0]); if(el) el.querySelector('.steps').innerHTML=''; });

  const model = $('modelSel').value || 'qwen2.5:1.5b';
  const steps = [];
  let t = 0;
  const at = (ms, msg) => { t += ms; steps.push([t, msg]); };

  at(60, {type:'meta', model, task, dir});
  at(60, {type:'stage', stage:'Company', content:'Company ready: Leadership · Product · Design · Web · Mobile · Platform · Quality · AI'});
  at(70, {type:'stage', stage:'Prompt Engineer', content:'Prompt Engineer: refining your request…'});
  at(70, {type:'agent_start', agent:'Prompt Engineer', content:'Translating human language into a compact prompt…'});
  at(300, {type:'agent_final', agent:'Prompt Engineer', content:'Refined into 120 words. Roles selected, token-efficient.'});
  at(70, {type:'stage', stage:'Approved', content:'✅ Human approved the prompt — mobilising company'});
  at(90, {type:'stage', stage:'Scrum Master', content:'Scrum Master: planning the sprint…'});
  at(70, {type:'agent_start', agent:'Scrum Master', content:'Breaking work into tickets…'});
  at(260, {type:'agent_final', agent:'Scrum Master', content:'Sprint: 4 tickets — API, frontend, Docker, QA.'});
  at(90, {type:'stage', stage:'Architect', content:'Architect: system design…'});
  at(70, {type:'agent_start', agent:'Architect', content:'Designing client/server split…'});
  at(260, {type:'agent_final', agent:'Architect', content:'Design: REST API + static frontend + JSON persistence.'});
  at(90, {type:'stage', stage:'Product Manager', content:'Product Manager: locking requirements…'});
  at(70, {type:'agent_start', agent:'Product Manager', content:'Defining acceptance criteria…'});
  at(240, {type:'agent_final', agent:'Product Manager', content:'Acceptance: /api/hello 200, page shows message, test passes.'});
  at(90, {type:'stage', stage:'Build', content:'Build: specialists working in parallel…'});

  // parallel builders (looks like a real sprint)
  const builders = [
    ['Backend Developer', ['write_file server.py','run_command python3 app.py','write_file app.py'], 'Backend done: /api/hello returns JSON, app runs.'],
    ['Frontend Developer', ['write_file index.html','write_file styles.css'], 'Frontend done: index.html fetches /api/hello.'],
    ['DevOps Engineer', ['write_file Dockerfile','run_command docker build'], 'DevOps done: Dockerfile builds clean.'],
    ['iOS Developer', ['write_file TodoApp.swift','write_file Info.plist'], 'iOS done: Swift app scaffold + API call.'],
    ['Android Developer', ['write_file MainActivity.kt','write_file AndroidManifest.xml'], 'Android done: Kotlin app scaffold + API call.'],
    ['AI/ML Engineer', ['write_file predict.py','run_command python3 predict.py'], 'AI done: small classifier trained.'],
  ];
  builders.forEach((b, i) => {
    const [name, tools, final] = b;
    at(60 + i * 30, {type:'agent_start', agent:name, content:'Agent started.'});
    tools.forEach(tl => {
      at(110, {type:'tool_call', agent:name, tool:tl, args:{}});
      at(70, {type:'tool_result', agent:name, tool:tl, content:'ok'});
    });
    at(100, {type:'agent_final', agent:name, content:final});
  });

  at(140, {type:'stage', stage:'Tester', content:'Tester: running QA…'});
  at(70, {type:'agent_start', agent:'Tester', content:'Executing test suite…'});
  at(70, {type:'tool_call', agent:'Tester', tool:'run_command', args:{cmd:'python3 -m pytest'}});
  at(220, {type:'agent_final', agent:'Tester', content:'3 tests passed, 0 failed. API returns 200.'});
  at(90, {type:'stage', stage:'Monitoring Engineer', content:'Monitoring: health checks…'});
  at(70, {type:'agent_start', agent:'Monitoring Engineer', content:'Checking the app is reachable…'});
  at(200, {type:'agent_final', agent:'Monitoring Engineer', content:'Health check 200 OK, uptime stable.'});
  at(90, {type:'stage', stage:'Technical Writer', content:'Technical Writer: writing docs…'});
  at(70, {type:'agent_start', agent:'Technical Writer', content:'Writing README…'});
  at(200, {type:'agent_final', agent:'Technical Writer', content:'README.md written with run instructions.'});
  at(90, {type:'stage', stage:'Team Lead', content:'Team Lead: compiling final report…'});
  at(70, {type:'agent_start', agent:'Team Lead', content:'Summarising the delivery…'});
  at(260, {type:'agent_final', agent:'Team Lead', content:'Delivery complete — all tickets done, QA green.'});
  at(110, {type:'report', report:{
    'summary':'Built a complete web app: backend API, frontend page, Dockerfile, passing tests.',
    'deliverables':'server.py · index.html · Dockerfile · tests · README.md',
    'quality':'3/3 tests passing · health check OK',
    'team':'All 8 departments mobilised; specialists worked in parallel.'
  }});
  at(110, {type:'done', ok:true});
  at(60, {type:'stage', stage:'Done', content:'Demo complete ✓'});

  // Self-correcting scheduler: fires each step at its scheduled time and
  // catches up immediately if the browser throttled timers (e.g. tab hidden).
  let i = 0;
  const t0 = performance.now();
  const now = () => performance.now() - t0;
  function fireDue(){
    let fired = false;
    while (i < steps.length && steps[i][0] <= now()) {
      handleEvent(steps[i][1]); i++; fired = true;
    }
    return fired;
  }
  function next(){
    if (i >= steps.length){
      resetBusy();
      $('dot').className = 'dot ok';
      $('statusText').textContent = 'Demo complete ✓';
      return;
    }
    if (fireDue()){ setTimeout(next, 40); return; }   // caught up -> keep going
    const wait = Math.max(10, steps[i][0] - now());
    setTimeout(next, Math.min(wait, 80));
  }
  next();
}

function stopRun(){ if (es) es.close(); if (runId){ fetch('/api/stop?id=' + runId).catch(()=>{});} resetBusy(); }

function resetBusy(){
  busy = false;
  $('runBtn').disabled = false; $('stopBtn').disabled = true; $('demoBtn').disabled = false;
  $('dot').className = 'dot'; $('statusText').textContent = 'Idle — tell your team what to build';
  setPhase(-1);
  checkResume();
}

function connectStream(id){
  if (es) es.close();
  es = new EventSource('/api/stream?id=' + id);
  es.onmessage = function(ev){
    console.log('SSE MSG:', String(ev.data).slice(0, 120));
    try {
      const msg = JSON.parse(ev.data);
      handleEvent(msg);
    } catch(e){
      addLog('err', 'JS handle error: ' + e.message + ' | raw: ' + String(ev.data).slice(0,120));
    }
  };
  es.onopen = function(){ console.log('SSE OPEN'); };
  es.onerror = function(){
    // stream closed -> run finished
  };
}

function handleEvent(m){
  switch (m.type) {
    case 'meta':
      $('statusText').textContent = 'Running: ' + (m.task.length>60?m.task.slice(0,60)+'…':m.task);
      addLog('muted', '— started ' + m.model + ' in ' + m.dir + (m.resume ? ' (RESUME)' : '') + ' —');
      break;
    case 'stage': {
      $('statusText').textContent = m.content;
      addLog('muted', '▸ ' + m.content);
      const s = String(m.stage||'').toLowerCase();
      const icon = stageIcon(m.stage);
      // map stage name -> phase index
      if (/prompt|team lead|scrum|product/.test(s)) setPhase(0);
      else if (/architect|design|ui/.test(s)) setPhase(1);
      else if (/build|backend|frontend|ios|android|devops|ai|ml/.test(s)) setPhase(2);
      else if (/test|tester|monitor|fix/.test(s)) setPhase(3);
      else if (/writer|docs|summary|final|scorecard|done/.test(s)) setPhase(4);
      if (m.stage === 'Done') { $('dot').className = 'dot ok'; }
      else setActivity(icon, m.content);
      break;
    }
    case 'agent_start': {
      agentState(m.agent, 'working…');
      addLog(agentClass(m.agent), '[' + m.agent + '] ' + m.content);
      setActivity(agentIcon(m.agent), m.agent + ' is on it — ' + (m.content||'').replace(/[.]$/,'') + '…');
      break;
    }
    case 'agent_final':
      agentState(m.agent, 'done ✓');
      addLog(agentClass(m.agent), '[' + m.agent + '] FINAL: ' + m.content);
      setActivity(agentIcon(m.agent), m.agent + ' finished ✓');
      break;
    case 'tool_call':
      agentState(m.agent, 'running tool…');
      const a = JSON.stringify(m.args||{});
      addLog('toolc', '  [' + m.agent + '] ⚙ ' + m.tool + ' ' + a.slice(0,140));
      agentStep(m.agent, 'tool', m.tool + ' ' + a.slice(0,90));
      break;
    case 'tool_result':
      agentStep(m.agent, 'done', '✓ ' + (m.content||'').slice(0,90).replace(/\\n/g,' '));
      break;
    case 'prompt_review':
      $('approvePrompt').value = m.prompt || '';
      $('approveRoles').innerHTML = '';
      (m.roles || []).forEach(r => {
        const s = document.createElement('span'); s.textContent = r; $('approveRoles').appendChild(s);
      });
      $('statusText').textContent = 'Waiting for your approval of the refined prompt…';
      addLog('warn', '✍️ Prompt Engineer: awaiting your approval before the company starts.');
      setActivity('✍️','Prompt Engineer refined your request — waiting for YOUR approval…');
      $('approveModal').classList.add('show');
      break;
    case 'report':
      $('report').style.display = 'block';
      $('report').innerHTML = renderReport(m.report);
      renderScorecard(m.report);   // separate section on this page
      // persist so the scorecard section survives a refresh
      try {
        const dir = $('dirInput').value.trim() || './output';
        localStorage.setItem('aiteam:report:' + dir, JSON.stringify(m.report));
      } catch(e){}
      break;
    case 'done':
      $('dot').className = 'dot ' + (m.ok ? 'ok' : 'bad');
      $('statusText').textContent = m.ok ? 'Mission complete ✓' : 'Finished with errors';
      if (m.ok){ setPhase(4); setActivity('🎉','Mission complete — all departments reported in.'); confetti(); }
      else { setActivity('⚠️','Mission finished with errors.'); }
      break;
    case 'error':
      addLog('err', 'ERROR: ' + m.message);
      break;
    case '__end__':
      $('approveModal').classList.remove('show');
      if (es) { es.close(); es = null; }
      resetBusy();
      break;
  }
}

// ---- helpers for the live mission-control feel ----
function stageIcon(stage){
  const s = String(stage||'').toLowerCase();
  if (/prompt/.test(s)) return '✍️';
  if (/approv/.test(s)) return '✅';
  if (/team lead|scrum|product/.test(s)) return '🧭';
  if (/architect|design|ui/.test(s)) return '📐';
  if (/build/.test(s)) return '🏗️';
  if (/test|fix/.test(s)) return '🧪';
  if (/monitor/.test(s)) return '📈';
  if (/writer|docs/.test(s)) return '📝';
  if (/summary|final|scorecard/.test(s)) return '🎯';
  if (/done/.test(s)) return '🎉';
  return '⚡';
}
function agentIcon(name){
  const n = (name||'').toLowerCase();
  if (n.includes('lead')) return '🧭';
  if (n.includes('scrum')) return '📋';
  if (n.includes('manager')) return '🎯';
  if (n.includes('prompt')) return '✍️';
  if (n.includes('architect')) return '📐';
  if (n.includes('design')) return '🎨';
  if (n.includes('frontend') || n.includes('ui')) return '🖥️';
  if (n.includes('backend') || n.includes('api')) return '⚙️';
  if (n.includes('ios')) return '📱';
  if (n.includes('android')) return '🤖';
  if (n.includes('devops')) return '🚀';
  if (n.includes('monitor')) return '📈';
  if (n.includes('test')) return '🧪';
  if (n.includes('writer')) return '📝';
  if (n.includes('ai') || n.includes('ml')) return '🧠';
  return '👤';
}

// ---- 🎉 confetti when the mission completes ----
const confettiCv = document.getElementById('confetti');
const confettiCtx = confettiCv.getContext('2d');
let confettiParts = [], confettiRaf = null;
function sizeConfetti(){ confettiCv.width = innerWidth; confettiCv.height = innerHeight; }
addEventListener('resize', sizeConfetti); sizeConfetti();
function confetti(){
  const colors = ['#5b8cff','#8b5bff','#3ddc84','#f5b942','#ff5c5c','#e6e8ee'];
  confettiParts = [];
  for (let i=0;i<160;i++){
    confettiParts.push({
      x: Math.random()*confettiCv.width,
      y: -20 - Math.random()*confettiCv.height*0.4,
      w: 5+Math.random()*6, h: 8+Math.random()*8,
      c: colors[Math.floor(Math.random()*colors.length)],
      vy: 2+Math.random()*3.5, vx: -1.5+Math.random()*3,
      rot: Math.random()*Math.PI*2, vr: -0.15+Math.random()*0.3,
    });
  }
  if (confettiRaf) cancelAnimationFrame(confettiRaf);
  (function tick(){
    confettiCtx.clearRect(0,0,confettiCv.width,confettiCv.height);
    let alive = false;
    for (const p of confettiParts){
      p.x += p.vx; p.y += p.vy; p.rot += p.vr; p.vy += 0.04;
      if (p.y < confettiCv.height + 30) alive = true;
      confettiCtx.save(); confettiCtx.translate(p.x,p.y); confettiCtx.rotate(p.rot);
      confettiCtx.fillStyle = p.c; confettiCtx.fillRect(-p.w/2,-p.h/2,p.w,p.h);
      confettiCtx.restore();
    }
    if (alive) confettiRaf = requestAnimationFrame(tick);
    else { confettiCtx.clearRect(0,0,confettiCv.width,confettiCv.height); confettiRaf=null; }
  })();
}

async function approvePrompt(edited){
  const prompt = edited ? $('approvePrompt').value.trim() : null;
  $('approveModal').classList.remove('show');
  addLog('good', '✅ Prompt approved — company is starting.');
  $('statusText').textContent = 'Approved — starting…';
  try {
    await fetch('/api/approve', { method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ run_id: runId, approved: true, prompt }) });
  } catch(e){ addLog('err', 'approve failed: ' + e.message); }
}
async function cancelPrompt(){
  $('approveModal').classList.remove('show');
  addLog('err', '✖ Run cancelled by user.');
  try {
    await fetch('/api/approve', { method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ run_id: runId, approved: false }) });
  } catch(e){}
}
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 📱 Full-screen app demo (served at /demo). It serves the REAL app the team
# built over HTTP and shows it full-screen so you can actually use it — nothing
# else. The verification + scorecard live on the main page.
# ---------------------------------------------------------------------------
DEMO_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AstraMind — App Demo</title>
<style>
  :root {
    --bg:#070a14; --panel:rgba(255,255,255,.04); --panel2:rgba(255,255,255,.07);
    --line:rgba(255,255,255,.09); --text:#e6e8ee; --muted:#8b93a7;
    --accent:#5b8cff; --accent2:#8b5bff; --good:#3ddc84; --warn:#f5b942; --bad:#ff5c5c;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
         background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; overflow:hidden; }
  body::before, body::after { content:''; position:fixed; z-index:0; width:60vw; height:60vw; border-radius:50%;
         filter:blur(120px); opacity:.22; pointer-events:none; animation:drift 24s ease-in-out infinite alternate; }
  body::before { background:radial-gradient(circle,#5b8cff,transparent 70%); top:-30vw; left:-15vw; }
  body::after { background:radial-gradient(circle,#8b5bff,transparent 70%); bottom:-30vw; right:-15vw; animation-delay:-12s; }
  @keyframes drift { from{transform:translate(0,0) scale(1)} to{transform:translate(6vw,4vw) scale(1.15)} }
  header { position:relative; z-index:1; padding:14px 22px; border-bottom:1px solid var(--line);
           display:flex; align-items:center; gap:14px; flex-shrink:0;
           background:rgba(7,10,20,.55); backdrop-filter:blur(14px); }
  header .orb { width:38px; height:38px; border-radius:50%; display:flex; align-items:center; justify-content:center;
         font-size:20px; background:linear-gradient(135deg,rgba(91,140,255,.25),rgba(139,91,255,.25));
         border:1px solid rgba(255,255,255,.14); box-shadow:0 0 24px rgba(91,140,255,.35); animation:orb 5s ease-in-out infinite; }
  @keyframes orb { 0%,100%{transform:scale(1) rotate(0)} 50%{transform:scale(1.08) rotate(6deg)} }
  header h1 { font-size:16px; margin:0; }
  header .sub { color:var(--muted); font-size:12px; }
  header .status { margin-left:auto; display:flex; align-items:center; gap:8px; font-size:13px; color:var(--muted);
         background:var(--panel); border:1px solid var(--line); padding:6px 12px; border-radius:12px; }
  header a { color:var(--accent); text-decoration:none; font-size:12px; transition:color .2s; }
  header a:hover { color:#7aa1ff; }
  .dot { width:9px; height:9px; border-radius:50%; background:var(--muted); }
  .dot.ok { background:var(--good); box-shadow:0 0 10px var(--good); animation:blink 2s infinite; }
  .dot.bad { background:var(--bad); box-shadow:0 0 10px var(--bad); }
  @keyframes blink { 50%{opacity:.4} }
  .main { flex:1; display:flex; flex-direction:column; min-height:0; position:relative; z-index:1; padding:18px; }
  .left { flex:1; display:flex; flex-direction:column; min-height:0;
         background:var(--panel); border:1px solid var(--line); border-radius:16px; overflow:hidden;
         backdrop-filter:blur(10px); box-shadow:0 20px 60px rgba(0,0,0,.35); }
  .toolbar { display:flex; align-items:center; gap:10px; padding:10px 16px; border-bottom:1px solid var(--line);
         font-size:12px; color:var(--muted); flex-shrink:0; }
  .toolbar input { flex:1; background:var(--panel2); color:var(--text); border:1px solid var(--line);
                   border-radius:8px; padding:7px 11px; font-size:12px; }
  button { background:linear-gradient(135deg,var(--accent),var(--accent2)); color:#fff; border:none; border-radius:8px;
           padding:7px 14px; font-size:12px; font-weight:600; cursor:pointer; transition:transform .15s, filter .15s; }
  button:hover { transform:translateY(-1px); filter:brightness(1.1); }
  button.ghost { background:var(--panel2); color:var(--text); border:1px solid var(--line); }
  .frame-wrap { flex:1; min-height:0; position:relative; }
  iframe { width:100%; height:100%; border:0; background:#fff; }
  .empty { height:100%; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:14px;
           color:var(--muted); text-align:center; padding:40px; animation:fadein .6s ease; }
  @keyframes fadein { from{opacity:0; transform:translateY(10px)} to{opacity:1; transform:none} }
  .files { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; justify-content:center; }
  .files span { background:var(--panel2); border:1px solid var(--line); padding:4px 10px; border-radius:14px;
                font-size:11px; transition:transform .15s; }
  .files span:hover { transform:scale(1.05); }
  .muted{ color:var(--muted);}
</style>
</head>
<body>
<header>
  <div class="orb">🧠</div>
  <div><h1>AstraMind — App Demo</h1>
  <div class="sub" id="subtitle">Loading the real built app…</div></div>
  <div class="status"><span class="dot" id="dot"></span><span id="statusText">starting…</span>
    <a href="/" target="_top" style="margin-left:12px">← Back to team</a></div>
</header>
<div class="main">
  <div class="left">
    <div class="toolbar">
      <span>🌐 App preview:</span>
      <input id="urlBar" readonly>
      <button class="ghost" onclick="reloadFrame()">↻ Reload</button>
      <button class="ghost" onclick="window.open($('urlBar').value,'_blank')">Open full screen ↗</button>
    </div>
    <div class="frame-wrap" id="frameWrap">
      <div class="empty" id="empty">
        <div style="font-size:40px">🛠️</div>
        <div style="font-size:15px">Nothing built yet in this folder.</div>
        <div>Give AstraMind a task first (on the main page), then come back here to demo the app.</div>
        <a href="/" style="color:var(--accent)">← Go run a task</a>
      </div>
      <iframe id="appFrame" style="display:none"></iframe>
    </div>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const dir = params.get('dir') || './output';

function esc(s){ return String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

async function loadApp(){
  try {
    const r = await fetch('/api/demo?dir=' + encodeURIComponent(dir));
    const info = await r.json();
    if (info.url){
      $('urlBar').value = info.url;
      $('subtitle').textContent = 'Folder: ' + info.dir + (info.backend ? ' · backend detected (' + info.backend.file + ')' : '');
      $('statusText').textContent = 'app running';
      $('dot').className = 'dot ok';
      if (info.has_index){
        $('appFrame').src = info.url;
        $('appFrame').style.display = 'block';
        $('empty').style.display = 'none';
      } else {
        // not a web app — show the files it built so you can still see the product
        $('empty').style.display = 'flex';
        $('empty').innerHTML = '<div style="font-size:40px">📦</div>'+
          '<div style="font-size:15px">This build has no index.html to preview in a browser.</div>'+
          '<div>It looks like a CLI / library / native app. Here are the files the team built:</div>'+
          '<div class="files">'+(info.files||[]).map(f=>'<span>'+esc(f)+'</span>').join('')+'</div>'+
          '<div class="muted">Files are also on disk at '+esc(info.dir)+' — open the terminal to run it.</div>';
        $('statusText').textContent = 'no web UI (files listed)';
      }
    } else {
      $('statusText').textContent = info.error || 'failed to start';
      $('dot').className = 'dot bad';
    }
  } catch(e){ $('statusText').textContent = 'cannot reach server'; }
}
function reloadFrame(){ const f=$('appFrame'); if(f.src){ f.src = f.src; } }
loadApp();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # debug: log requests
        print("REQ:", self.command, self.path, flush=True)

    # ---------------- helpers ----------------
    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode("utf-8"))

    # ---------------- routes ----------------
    def do_GET(self):
        if self.path == "/" or self.path.startswith("/index"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/demo" or self.path.startswith("/demo?"):
            self._send(200, DEMO_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path.startswith("/api/demo"):
            import urllib.parse
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            d = qs.get("dir", ["./output"])[0]
            if "stop" in self.path:
                stop_preview(d)
                self._json({"ok": True, "stopped": True})
                return
            info = start_preview(d)
            self._json(info)
        elif self.path == "/api/models":
            try:
                models = LLM().models()
                self._json({"models": models})
            except Exception as exc:  # noqa: BLE001
                self._json({"models": [], "error": str(exc)})
        elif self.path.startswith("/api/checkpoint"):
            self._checkpoint_info()
        elif self.path.startswith("/api/stream"):
            self._stream()
        elif self.path.startswith("/api/stop"):
            import urllib.parse
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            rid = qs.get("id", [""])[0]
            with LOCK:
                RUNS.pop(rid, None)
                RUN_TEAMS.pop(rid, None)
            self._json({"ok": True})
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:  # noqa: BLE001
            self._json({"error": "bad json"}, 400)
            return

        if self.path == "/api/run":
            task = (data.get("task") or "").strip()
            if not task:
                self._json({"error": "task is required"}, 400)
                return
            workdir = (data.get("dir") or "./output").strip() or "./output"
            resume = bool(data.get("resume", False))
            rid = start_team_run(task, workdir,
                                 data.get("model") or self.server.model,
                                 self.server.host, resume=resume)
            self._json({"run_id": rid, "resume": resume})
        elif self.path == "/api/approve":
            rid = (data.get("run_id") or "").strip()
            approved = bool(data.get("approved", True))
            edited = data.get("prompt") or None
            with LOCK:
                team = RUN_TEAMS.get(rid)
            if team is None:
                self._json({"error": "unknown run"}, 404)
                return
            team.set_approval(approved, edited)
            self._json({"ok": True, "approved": approved})
        else:
            self._send(404, b"not found", "text/plain")

    # ---------------- checkpoint info ----------------
    def _checkpoint_info(self):
        import urllib.parse
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        d = qs.get("dir", ["./output"])[0]
        path = os.path.join(os.path.abspath(d), ".ai-team-checkpoint.json")
        if qs.get("delete"):
            try:
                if os.path.exists(path):
                    os.remove(path)
                self._json({"ok": True, "deleted": True})
            except Exception as exc:  # noqa: BLE001
                self._json({"ok": False, "error": str(exc)})
            return
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    cp = json.load(fh)
                self._json({
                    "exists": True,
                    "task": cp.get("task", ""),
                    "stage": cp.get("stage_index", 0),
                    "stage_name": cp.get("stage", ""),
                    "saved_at": cp.get("saved_at"),
                    "sections": len(cp.get("report", {})),
                })
            except Exception as exc:  # noqa: BLE001
                self._json({"exists": False, "error": str(exc)})
        else:
            self._json({"exists": False})

    # ---------------- SSE ----------------
    def _stream(self):
        import urllib.parse
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        rid = qs.get("id", [""])[0]
        q = RUNS.get(rid)
        if q is None:
            self._json({"error": "unknown run"}, 404)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        try:
            while True:
                try:
                    item = q.get(timeout=1.0)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                if item.get("type") == "__end__":
                    self.wfile.write(b"event: done\ndata: {}\n\n")
                    self.wfile.flush()
                    break
                payload = ("data: " + json.dumps(item) + "\n\n").encode("utf-8")
                self.wfile.write(payload)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with LOCK:
                RUNS.pop(rid, None)


def main(argv=None):
    ap = argparse.ArgumentParser(description="AstraMind web UI")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--ollama", default="http://localhost:11434")
    args = ap.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.model = args.model
    server.host = args.ollama

    print(f"🧠 AstraMind UI  ->  http://{args.host}:{args.port}")
    print(f"   model: {args.model}   ollama: {args.ollama}")
    print("   Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\nBye.")


if __name__ == "__main__":
    main()
