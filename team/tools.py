"""Tools the agents can use to act on your machine.

Each tool is a plain function. A registry maps tool names to functions and
documents their JSON signatures, which are injected into the agent prompts.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time

# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def list_dir(path: str = ".") -> str:
    """List the contents of a directory."""
    try:
        entries = sorted(os.listdir(path))
    except OSError as exc:
        return f"ERROR: {exc}"
    parts = []
    for e in entries:
        full = os.path.join(path, e)
        marker = "/" if os.path.isdir(full) else ""
        parts.append(f"{e}{marker}")
    return "\n".join(parts) if parts else "(empty directory)"


def read_file(path: str, max_bytes: int = 20000) -> str:
    """Read a text file. Returns up to max_bytes characters."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            content = fh.read(max_bytes)
    except OSError as exc:
        return f"ERROR: {exc}"
    if len(content) == max_bytes:
        content += "\n...(truncated, file is larger)"
    return content


def write_file(path: str, content: str) -> str:
    """Create/overwrite a file with the given content (creates dirs)."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        return f"OK: wrote {len(content)} bytes to {path}"
    except OSError as exc:
        return f"ERROR: {exc}"


def append_file(path: str, content: str) -> str:
    """Append content to a file."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(content)
        return f"OK: appended {len(content)} bytes to {path}"
    except OSError as exc:
        return f"ERROR: {exc}"

def mkdir(path: str) -> str:
    """Create a directory (and parents). Empty dirs alone do NOT build an app."""
    try:
        os.makedirs(path, exist_ok=True)
        return f"OK: created directory {path}"
    except OSError as exc:
        return f"ERROR: {exc}"


def touch(path: str = "", files: list | None = None) -> str:
    """Create empty file(s). Accepts `touch(path=...)` or `touch(files=[...])`.

    Empty files contain NO code — you still need write_file to put real content
    in them. Creating empty files alone does NOT build an app."""
    targets: list[str] = []
    if isinstance(files, (list, tuple)):
        targets.extend(str(f) for f in files)
    if path:
        targets.append(path)
    if not targets:
        return "ERROR: no path given (use touch(path=...) or touch(files=[...]))"
    done = []
    for p in targets:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
            if not os.path.exists(p):
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write("")
            done.append(p)
        except OSError as exc:
            return f"ERROR: {exc}"
    return f"OK: touched {len(done)} file(s): " + ", ".join(done)

def _fix_python(command: str) -> str:
    """Make sure agents run the LATEST fast Python interpreter.

    On this machine only `python3` exists (no bare `python`), and the newest
    Python lives at /usr/local/bin (3.14.x). We substitute any bare
    `python`/`python3` with the absolute path of the interpreter this tool is
    running under, so agents always use the newest, fastest Python regardless
    of PATH. Regex keeps quoting, pipes and redirects intact."""
    import re as _re
    import shutil as _sh

    target = None
    if sys.executable and os.path.basename(sys.executable).startswith("python"):
        target = sys.executable
    if not _sh.which("python") and (_sh.which("python3") or target):
        target = target or _sh.which("python3")
        # replace both bare `python` and bare `python3` with the absolute path
        command = _re.sub(r"(?<![\w./-])python3?(?![\w./-])", target, command)
    if not _sh.which("pip") and _sh.which("pip3"):
        command = _re.sub(r"(?<![\w./-])pip(?![\w./-])", "pip3", command)
    return command


def run_command(command: str, timeout: int = 120, cwd: str = ".") -> str:
    """Run a shell command and return its stdout/stderr (capped)."""
    # This machine has python3 but not `python` on PATH — fix the common
    # mistake so agents' commands actually run instead of failing + retrying.
    command = _fix_python(command)
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"ERROR: command timed out after {timeout}s"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"

    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        out = f"(exit code {proc.returncode})\n" + out
    if len(out) > 8000:
        out = out[:8000] + "\n...(truncated)"
    return out.strip() or "(no output)"


# ---------------------------------------------------------------------------
# Registry + JSON schema injected into prompts
# ---------------------------------------------------------------------------

TOOLS: dict[str, dict] = {
    "list_dir": {
        "function": list_dir,
        "description": "List the contents of a directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory to list. Default '.'."}
            },
        },
    },
    "read_file": {
        "function": read_file,
        "description": "Read a text file from disk.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path of the file to read."}
            },
        },
        "required": ["path"],
    },
    "write_file": {
        "function": write_file,
        "description": "Create or overwrite a file with the given content.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path of the file to write."},
                "content": {"type": "string", "description": "Full file content."},
            },
        },
        "required": ["path", "content"],
    },
    "append_file": {
        "function": append_file,
        "description": "Append text to an existing file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path of the file."},
                "content": {"type": "string", "description": "Text to append."},
            },
        },
        "required": ["path", "content"],
    },
    "mkdir": {
        "function": mkdir,
        "description": "Create a directory (and any missing parents).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory to create."}
            },
        },
        "required": ["path"],
    },
    "touch": {
        "function": touch,
        "description": "Create empty file(s). Use write_file to put real content in them.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "A single file path (optional)."},
                "files": {"type": "array", "items": {"type": "string"},
                          "description": "A list of file paths (optional)."},
            },
        },
    },
    "run_command": {
        "function": run_command,
        "description": "Run a shell command (e.g. to install deps, run tests). "
                       "Use `cd <dir> && ...` to run in a specific folder.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to run."},
                "timeout": {"type": "integer", "description": "Max seconds. Default 120."},
                "cwd": {"type": "string", "description": "Working directory. Default '.'."},
            },
        },
        "required": ["command"],
    },
}


def tool_schema() -> str:
    """A compact JSON schema listing every tool, for the agent prompt."""
    schema = {}
    for name, meta in TOOLS.items():
        schema[name] = {
            "description": meta["description"],
            "parameters": meta["parameters"],
            "required": meta.get("required", []),
        }
    return json.dumps(schema, indent=2)


def execute_tool(name: str, args: dict) -> str:
    """Execute a tool by name with args; returns a string result."""
    meta = TOOLS.get(name)
    if meta is None:
        return f"ERROR: unknown tool '{name}'. Available: {', '.join(TOOLS)}"
    try:
        result = meta["function"](**args)
    except TypeError as exc:
        return f"ERROR: bad arguments for '{name}': {exc}"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"
    return str(result)
