"""Agent definitions — each agent is a role with a system prompt.

The team is intentionally simple: an agent receives a task, calls tools to
gather info / make changes, and returns a final report. The team runner
(team.py) chains them together and can run fix loops.
"""

from __future__ import annotations

import json
import os
import re

from .llm import LLM
from .tools import execute_tool, tool_schema

# Tools that actually CREATE/MODIFY the workspace. Merely inspecting with
# list_dir/read_file is NOT "doing the work" — a weak model will happily read
# an empty folder and then claim it built the whole app. mkdir/touch create
# empty structure but NO content, so they do NOT count either (see nudge).
MUTATING_TOOLS = {"write_file", "append_file", "run_command"}
# Tools that only make empty dirs/files — not enough to claim a build.
EMPTY_ONLY_TOOLS = {"mkdir", "touch"}

SYSTEM_CORE = f"""You are {{name}}, one member of the AstraMind AI company. You act on a real
machine, so changes you make are real. Work carefully and completely.

You have access to these tools (call them to inspect or modify the workspace):

{tool_schema()}

IMPORTANT: ONLY the tools listed above exist. If you call any other tool name
(e.g. mkdir, touch, rm, npm, cat, exec, shell) it will ERROR. To create a file
with real content, use write_file. To create a directory, use mkdir. To create
empty files, use touch (but they contain NO code until you write_file into them).
To run commands, use run_command.

PROTOCOL — respond with EXACTLY ONE JSON object, nothing else. No markdown fences.
Two shapes are allowed:

1) To call one or more tools (do this first, as needed):
{{"thought": "short reasoning", "tool_calls": [
    {{"tool": "write_file", "args": {{"path": "foo.js", "content": "..."}}}}
]}}

2) When your work is done:
{{"thought": "short summary", "final": "your final message to the team lead"}}

RULES:
- You may call tools many times. After each tool result, keep going.
- Use `run_command` to install dependencies or test your work (e.g.
  `cd <dir> && node --test`, `npm test`, `python3 -m pytest`, `node server.js`).
- Creating EMPTY files with mkdir/touch is NOT building. You must use write_file
  with real content, then run it to verify.
- Only emit "final" when the task is genuinely complete. Include what you did,
  what works, and any caveats. Keep "final" concise but informative.
- Never invent file contents or command output you did not actually see.
"""

# The "tool result" is fed back to the model as a user message with this marker.
TOOL_RESULT_PROMPT = "Tool result (JSON string):\n{tool_result}\n\nContinue. You may call more tools or reply with {{final}}."


class Agent:
    def __init__(self, name: str, role: str, goal: str, llm: LLM,
                 temperature: float = 0.3, max_steps: int = 25,
                 one_shot: bool = False, workdir: str | None = None):
        self.name = name
        self.role = role
        self.goal = goal
        self.llm = llm
        self.temperature = temperature
        self.max_steps = max_steps
        # Advisory roles (plans/JSON) answer in ONE fast call — no tool loop.
        # This is dramatically faster than letting the model wander through
        # tools it doesn't need. Build/test roles keep the tool loop.
        self.one_shot = one_shot
        # Bind the agent to a workspace folder so relative file paths and
        # run_command always resolve into the project dir (not the process CWD).
        self.workdir = workdir

    def system_prompt(self) -> str:
        if self.one_shot:
            # One-shot roles skip the tool protocol entirely: reply directly
            # with the deliverable (JSON or short plan) — one fast call.
            return (
                f"You are {self.name}, one member of a local AI company. "
                f"You are {self.role}.\n\n"
                f"YOUR GOAL: {self.goal}\n\n"
                "Respond in ONE message with ONLY your deliverable (JSON or a "
                "short plan as instructed). Do not call any tools and do not "
                "add commentary outside the deliverable.\n"
            )
        return (
            SYSTEM_CORE.replace("{name}", self.name)
            + f"\nYOUR ROLE: {self.role}\nYOUR GOAL: {self.goal}\n"
        )

    # ------------------------------------------------------------------
    # FILE-GENERATION MODE (reliable for small models).
    #
    # The 1.5B model cannot reliably run the JSON tool-calling loop: it invents
    # tools (mkdir/touch), never writes content, and exhausts its step budget.
    # But it CAN produce real code as plain text. So for build roles we ask for
    # the files in a plain delimited format and write them deterministically:
    #
    #     <<<FILE:server.js>>>
    #     const http = require('http');
    #     ...
    #     <<<END>>>
    #
    # The harness parses the blocks and writes them to the workspace itself, so
    # the file contents are exactly what the model produced (no JSON escaping,
    # no tool loop, no invented tools).
    # ------------------------------------------------------------------
    def generate_files(self, task: str, context: str = "",
                       on_event=None, retries: int = 1, max_calls: int = 5) -> dict:
        """Write the task's source files, iterating until the model says DONE.

        The 1.5B model reliably emits 1–2 complete files per call, but it
        truncates if asked to produce many files at once. So we loop: each call
        asks for the files not yet written (tracked by name), write new ones
        immediately, and stop when a reply contains no new file blocks (or the
        model replies DONE). The context stays small every iteration, so each
        generation is fast and complete.
        """
        def emit(event: dict):
            event = {"agent": self.name, **event}
            if on_event is not None:
                on_event(event)

        emit({"type": "agent_start",
              "content": f"Writing source files: {self.role}."})

        system = (
            f"You are {self.name}, {self.role}, in the AstraMind AI company.\n"
            f"YOUR GOAL: {self.goal}\n\n"
            "You are asked to WRITE the actual source files for the task.\n\n"
            "Output ONLY the files, each in this EXACT delimited format — no "
            "JSON, no markdown fences, no commentary, no explanations:\n\n"
            "<<<FILE:relative/path/in/workspace>>>\n"
            "the file's full contents go here, line by line\n"
            "<<<END>>>\n\n"
            "Rules:\n"
            "- One <<<FILE:...>>> ... <<<END>>> block per file, nothing else.\n"
            "- Use REAL, complete, runnable code — this will be executed.\n"
            "- Relative paths are inside the workspace directory.\n"
            "- Do not create extra files the task does not ask for.\n"
            "- If the task needs a config/data file, include it too.\n"
            "- CRITICAL: use ONLY the language's built-in standard library. "
            "NO external packages, NO frameworks that need installation "
            "(no express, no flask, no fastapi, no jest, no supertest, no "
            "pytest, no react build steps). If the task mentions a framework, "
            "implement the equivalent with built-ins only. "
            "Do NOT write `require('express')`, `from flask import`, "
            "`npm install`, `pip install` or any install step — the app must "
            "run with zero dependencies.\n"
            "  - Node.js: use `http`, `fs`, `path`, `node:test`, `assert`. "
            "Write tests with `node --test` and `node:test` — they run "
            "with zero `npm install`.\n"
            "  - Python: use `http.server`, `json`, `unittest`. Write tests "
            "with `unittest` or plain `test_*.py` runnable with `python3`.\n"
            "  - Frontend: plain HTML + CSS + vanilla JS (no build step).\n\n"
            "REFERENCE — a correct Node.js API server with ONLY the stdlib "
            "(copy this style, adapt paths/endpoints to the task):\n"
            "<<<FILE:server.js>>>\n"
            "const http = require('http');\n"
            "const fs = require('fs');\n"
            "const path = require('path');\n"
            "const DATA = path.join(__dirname, 'todos.json');\n"
            "function load(){ try{ return JSON.parse(fs.readFileSync(DATA)); }catch(e){ return []; } }\n"
            "function save(t){ fs.writeFileSync(DATA, JSON.stringify(t, null, 2)); }\n"
            "const server = http.createServer((req, res) => {\n"
            "  res.setHeader('Content-Type', 'application/json');\n"
            "  if (req.method === 'GET' && req.url === '/todos') {\n"
            "    res.end(JSON.stringify(load()));\n"
            "  } else if (req.method === 'POST' && req.url === '/todos') {\n"
            "    let body = ''; req.on('data', c => body += c);\n"
            "    req.on('end', () => {\n"
            "      const todos = load(); const todo = { id: Date.now(), text: JSON.parse(body).text, done: false };\n"
            "      todos.push(todo); save(todos);\n"
            "      res.end(JSON.stringify(todo));\n"
            "    });\n"
            "  } else { res.statusCode = 404; res.end(JSON.stringify({ error: 'not found' })); }\n"
            "});\n"
            "if (require.main === module) server.listen(3000, () => console.log('up on 3000'));\n"
            "module.exports = server;\n"
            "<<<END>>>\n"
            "<<<FILE:test/server.test.js>>>\n"
            "const test = require('node:test');\n"
            "const assert = require('node:assert');\n"
            "const server = require('../server');\n"
            "test('GET /todos returns a list', async () => {\n"
            "  await new Promise(resolve => server.listen(0, resolve));\n"
            "  const { port } = server.address();\n"
            "  const res = await fetch('http://127.0.0.1:' + port + '/todos');\n"
            "  assert.strictEqual(res.status, 200);\n"
            "  server.close();\n"
            "});\n"
            "<<<END>>>\n"
            "These two files are a REAL passing example (no npm install needed). "
            "Follow this EXACT style for every Node.js task.\n"
        )
        base_messages = [{"role": "system", "content": system}]
        if context:
            base_messages.append(
                {"role": "user",
                 "content": f"CONTEXT FROM THE TEAM:\n{self._cap_context(context)}"})

        written: dict[str, str] = {}   # relpath -> content
        zero_file_retries = 0

        for call in range(max_calls):
            if not written:
                # FIRST call: demand files, no DONE escape hatch (the small
                # model will happily reply DONE instead of writing anything if
                # you offer it).
                prompt = (
                    f"TASK:\n{task}\n\n"
                    "Create ALL the source files the task needs NOW. One "
                    "<<<FILE:path>>>\ncontents\n<<<END>>> block per file. "
                    "Every file must be complete and runnable. Do not stop "
                    "until every required file is written."
                )
            else:
                existing = ", ".join(sorted(written))
                prompt = (
                    f"TASK:\n{task}\n\n"
                    f"Files already written (do NOT rewrite these): {existing}.\n"
                    "Create any files the task still needs (frontend, tests, "
                    "config, etc.), each in the format:\n"
                    "<<<FILE:path>>>\ncontents\n<<<END>>>\n"
                    "If every file the task requires is already written, "
                    "reply with exactly: DONE"
                )
            reply = self.llm.chat(base_messages + [{"role": "user", "content": prompt}],
                                  temperature=0.3, max_tokens=2200, num_ctx=8192)
            new_files = self._parse_file_blocks(reply)
            added = False
            for relpath, content in new_files.items():
                if not content.strip():
                    continue
                if relpath in written:
                    continue
                written[relpath] = content
                # write incrementally so a mid-loop failure still leaves files
                self._write_file(relpath, content)
                added = True
            if not added:
                if not written and zero_file_retries < retries:
                    # Nothing written at all yet -> one sharper retry.
                    zero_file_retries += 1
                    continue
                break  # DONE / no new files -> we're complete.

        written_list = sorted(written)
        summary = (f"Wrote {len(written_list)} file(s): "
                   + (", ".join(written_list) if written_list else "NONE"))
        emit({"type": "agent_final", "content": summary})
        print(f"  [{self.name}] {summary}")
        if not written_list:
            print(f"  [{self.name}] RAW REPLY (first 1200 chars):\n{reply[:1200]}")
            print(f"  [{self.name}] RAW REPLY TAIL (last 600 chars):\n{reply[-600:]}")
        return {"files": sorted(written), "raw": reply}

    def _write_file(self, relpath: str, content: str) -> None:
        """Write a file into the agent's workspace.

        Small models often echo the absolute workspace path from the context
        (e.g. `<<<FILE:/Users/.../demo_output/server.py>>>`). We accept both
        relative and absolute paths, but ALWAYS resolve into the agent's
        workdir so files land in the user's project folder, never elsewhere.
        """
        if os.path.isabs(relpath):
            base = os.path.abspath(self.workdir or ".")
            # keep only the part under the workdir (strip a known prefix)
            try:
                rel = os.path.relpath(relpath, base)
            except ValueError:
                rel = os.path.basename(relpath)
            if rel.startswith(".."):
                rel = os.path.basename(relpath)  # outside -> just the filename
            dest = os.path.join(base, rel)
        else:
            dest = os.path.join(self.workdir or ".", relpath)
        try:
            os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(content)
        except OSError as exc:  # noqa: BLE001
            print(f"  [{self.name}] write failed {dest}: {exc}")

    # ------------------------------------------------------------------
    @staticmethod
    def _cap_context(context: str, limit: int = 6000) -> str:
        """Trim the team context to keep small models fast.

        The team appends the verbatim output of every prior stage to the
        context, so by the build stage it can be tens of thousands of chars.
        A 1.5B model on a laptop churns through that very slowly. We keep the
        HEAD (base info: workspace, env) plus the TAIL (most recent stage
        outputs — usually the most relevant), dropping the middle.
        """
        if not context or len(context) <= limit:
            return context
        head = context[: limit // 3]
        tail = context[- (2 * limit // 3):]
        return head + "\n… [intermediate context trimmed] …\n" + tail

    @staticmethod
    def _parse_file_blocks(text: str) -> dict[str, str]:
        """Parse files out of a model reply -> {path: content}.

        The small model is inconsistent about format, so we accept BOTH:
          1. Delimited:  <<<FILE:path>>> ... <<<END>>>
          2. Markdown fenced code blocks, with the filename taken from a
             leading comment line (e.g. `// server.js`, `# server.py`,
             `<!-- index.html -->`) or from the fence info string.
        Anything between blocks (commentary) is ignored.
        """
        files: dict[str, str] = {}
        if not text:
            return files

        # ---- 1) delimited <<<FILE:path>>> ... <<<END>>> blocks ----
        # NOTE: the small model is inconsistent — it writes `<<<FILE:x>>>` and
        # `<<<FILE:x>>` (2 OR 3 closing brackets). Accept 2+.
        markers = list(re.finditer(r"<<{2,3}FILE:\s*([^\n>]+?)\s*>>+", text))
        for i, m in enumerate(markers):
            start = m.end()
            end_m = re.search(r"<<<END>>+", text[start:])
            end_marker = start + end_m.start() if end_m else -1
            next_marker = markers[i + 1].start() if i + 1 < len(markers) else -1
            ends = [e for e in (end_marker, next_marker) if e != -1]
            if not ends:
                # Unterminated last block (the small model frequently gets
                # truncated before <<<END>>>). Best-effort: take everything
                # up to the end of the reply — a partial file beats nothing,
                # and the next iteration can top it up.
                end = len(text)
            else:
                end = min(ends)
            if end <= start:
                continue
            path = m.group(1).strip().strip("\"'")
            content = Agent._strip_outer_fence(text[start:end]).rstrip("\n")
            if path:
                files[path] = content

        # ---- 2) markdown fenced code blocks ----
        for m in re.finditer(r"```([a-zA-Z0-9+#._-]*)\s*\n(.*?)```", text, re.DOTALL):
            info = m.group(1).strip()
            body = m.group(2)
            # Try to find a filename: from the fence info (e.g. ```server.js),
            # or from a leading comment line inside the body.
            name = Agent._filename_from_info(info)
            if not name:
                name = Agent._filename_from_comment(body)
            if not name:
                continue
            # Strip the leading filename-comment line from the content.
            content = Agent._strip_filename_comment(body)
            if name not in files:
                files[name] = content.rstrip("\n")
        return files

    @staticmethod
    def _filename_from_info(info: str) -> str | None:
        """`server.js` or `js server.js` -> 'server.js' (if it has an extension)."""
        info = info.strip()
        if not info:
            return None
        for tok in re.findall(r"\S+", info):
            if re.search(r"\.(py|js|mjs|cjs|ts|jsx|tsx|html|css|json|sh|go|rb|"
                         r"java|kt|swift|md|txt|yaml|yml|toml|ini|cfg|sql)$",
                         tok, re.IGNORECASE):
                return tok.strip("`'\"")
        return None

    @staticmethod
    def _filename_from_comment(body: str) -> str | None:
        """Look for a leading comment line naming the file (e.g. `// server.js`)."""
        for line in body.splitlines()[:4]:
            s = line.strip()
            m = re.match(
                r"^(?://|#|<!--|/\*|'|\")\s*"
                r"([A-Za-z0-9_./-]+\.(?:py|js|mjs|cjs|ts|jsx|tsx|html|css|json|"
                r"sh|go|rb|java|kt|swift|md|txt|yaml|yml|toml|ini|cfg|sql))"
                r"\s*(?:\*/|-->)?\s*$", s)
            if m:
                return m.group(1)
        return None

    @staticmethod
    def _strip_filename_comment(body: str) -> str:
        """Remove a leading filename comment line if present."""
        lines = body.split("\n")
        if lines and Agent._filename_from_comment("\n".join(lines[:1])):
            return "\n".join(lines[1:]).lstrip("\n")
        return body

    @staticmethod
    def _strip_outer_fence(content: str) -> str:
        """Remove markdown fences the model sometimes wraps around file content.

        The small model often emits `<<<FILE:server.js>>>` followed by
        ```js ... ``` (fences nested inside the delimited block). Strip a
        single leading fence line and a single trailing fence line so the
        file on disk contains only the actual code.
        """
        s = content.lstrip()
        m = re.match(r"```[a-zA-Z0-9+#._-]*\s*\n", s)
        if m:
            s = s[m.end():]
        # strip trailing fence (allow trailing whitespace/newlines before it)
        s = re.sub(r"\n?```\s*$", "", s)
        return s

    # ------------------------------------------------------------------
    def _resolve_args(self, tool: str, args: dict) -> dict:
        """Resolve relative paths / commands into the agent's workspace dir.

        Agents write relative paths like "server.js"; without this they would
        land in the process CWD (wherever the web UI / CLI was launched), NOT
        in the project the user chose. This pins every file op and shell
        command to the project directory.
        """
        if not self.workdir:
            return args
        args = dict(args or {})
        if tool in ("write_file", "read_file", "append_file", "list_dir"):
            p = str(args.get("path", "."))
            if not os.path.isabs(p):
                args["path"] = os.path.join(self.workdir, p)
        elif tool == "run_command":
            args.setdefault("cwd", self.workdir)
        return args

    # ------------------------------------------------------------------
    def run(self, task: str, context: str = "", on_event=None) -> str:
        """Execute a single task: loop tools until the agent says 'final'.

        `on_event` is an optional callback receiving dict events for live
        progress streaming (e.g. tool calls, final report).
        """
        def emit(event: dict):
            event = {"agent": self.name, **event}
            if on_event is not None:
                on_event(event)

        messages = [
            {"role": "system", "content": self.system_prompt()},
            {"role": "user", "content": f"TASK:\n{task}"},
        ]
        if context:
            messages.append(
                {"role": "user", "content": f"CONTEXT FROM THE TEAM:\n{self._cap_context(context)}"}
            )

        emit({"type": "agent_start", "content": f"Agent started: {self.role}."})

        # One-shot mode: single fast call, reply is the final deliverable.
        # Advisory replies are short plans/JSON — cap max_tokens so the model
        # doesn't ramble, and use a large context window so the accumulated
        # team context isn't truncated mid-thought (truncation makes the model
        # slow and repetitive on small local models).
        if self.one_shot:
            reply = self.llm.chat(messages, temperature=self.temperature,
                                  max_tokens=700, num_ctx=8192)
            emit({"type": "agent_final", "content": reply})
            return reply

        # Track whether the agent has actually MUTATED the workspace, so we can
        # stop it from "finishing" without creating anything (see nudge below).
        made_tool_call = False
        did_mutate = False
        tool_nudge = 0

        for step in range(1, self.max_steps + 1):
            reply = self.llm.chat(messages, temperature=self.temperature,
                                  max_tokens=1500, num_ctx=8192)
            action = self._parse_action(reply)

            if action is None:
                # Model didn't follow JSON protocol — nudge it back.
                messages.append({"role": "assistant", "content": reply})
                messages.append({
                    "role": "user",
                    "content": (
                        "Your previous reply was not valid JSON. "
                        "Reply with EXACTLY one JSON object using the protocol."
                    ),
                })
                continue

            if "final" in action:
                # Don't let the model "finish" without actually BUILDING anything.
                # Small models love to reply with final + a made-up summary after
                # only calling list_dir/read_file (or creating EMPTY files with
                # mkdir/touch). We require real content writes — write_file /
                # append_file / run_command — so build agents genuinely create
                # working files on disk.
                if not did_mutate and tool_nudge < 2:
                    tool_nudge += 1
                    messages.append({"role": "assistant", "content": reply})
                    messages.append({
                        "role": "user",
                        "content": (
                            "You replied with final, but you have NOT actually built "
                            "anything yet. You have not written any real file content. "
                            "Creating empty folders/files with mkdir or touch does NOT "
                            "count, and calling list_dir/read_file does NOT count. "
                            "You MUST use the write_file tool with actual content "
                            "(or append_file), then verify with run_command (e.g. ls, "
                            "node server.js, node --test). Only tools named in the "
                            "protocol exist — do not invent tool names. Only reply "
                            "with final AFTER real, non-empty files exist on disk and "
                            "you have verified they work."
                        ),
                    })
                    continue
                final = action["final"]
                emit({"type": "agent_final", "content": final})
                return final

            for call in action.get("tool_calls", []):
                tool = call.get("tool")
                args = call.get("args", {})
                args = self._resolve_args(tool, args)
                made_tool_call = True
                if tool in MUTATING_TOOLS:
                    did_mutate = True
                print(f"  [{self.name}] {tool}({json.dumps(args, ensure_ascii=False)})")
                emit({"type": "tool_call", "tool": tool, "args": args})
                result = execute_tool(tool, args)
                emit({"type": "tool_result", "tool": tool, "content": result[:2000]})
                messages.append({"role": "assistant", "content": reply})
                messages.append({
                    "role": "user",
                    "content": TOOL_RESULT_PROMPT.format(tool_result=result),
                })
                # drop the assistant reply so the next model turn re-parses cleanly
                messages = messages[:-2] + [{"role": "user",
                                             "content": TOOL_RESULT_PROMPT.format(
                                                 tool_result=result)}]

        emit({"type": "agent_error", "content": "Exceeded max steps without finishing."})
        return "FAILED: agent exceeded max steps without finishing."

    # ------------------------------------------------------------------
    @staticmethod
    def _parse_action(reply: str) -> dict | None:
        """Extract a JSON object from the model's reply (tolerates noise)."""
        reply = reply.strip()
        # Strip markdown fences if the model wrapped the JSON.
        fence = re.search(r"```(?:json)?\s*(.*?)```", reply, re.DOTALL)
        if fence:
            reply = fence.group(1).strip()
        try:
            data = json.loads(reply)
            if isinstance(data, dict) and ("final" in data or "tool_calls" in data):
                return data
        except json.JSONDecodeError:
            pass
        # Fall back: find the first {...} block.
        start = reply.find("{")
        end = reply.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(reply[start : end + 1])
                if isinstance(data, dict) and ("final" in data or "tool_calls" in data):
                    return data
            except json.JSONDecodeError:
                pass
        return None
