#!/usr/bin/env python3
"""A tiny single-file coding agent with bash and file-reading tool use.

Usage:
    export OPENAI_API_KEY="..."
    python3 agent.py

Optional environment variables:
    MODEL=gpt-4o-mini
    OPENAI_BASE_URL=https://api.openai.com/v1
    AGENT_CWD=/path/to/workspace
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


SYSTEM_PROMPT = """You are a simple coding agent running in a terminal.
You can answer normally, call read_file to inspect text files, or call run_bash
when you need to run tests or execute shell commands. Be concise, explain what
you are doing, and do not run destructive commands unless the user explicitly
asks for them.
"""


@dataclass
class BashResult:
    command: str
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False

    def as_text(self) -> str:
        payload = {
            "command": self.command,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }
        return json.dumps(payload, indent=2)


class Agent:
    """Minimal chat agent with history, an LLM loop, and simple tools."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        cwd: str | None = None,
        max_tool_rounds: int = 8,
        verbose: bool = True,
    ) -> None:
        self.model = model or os.environ.get("MODEL", "gpt-4o-mini")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.cwd = cwd or os.environ.get("AGENT_CWD") or os.getcwd()
        self.max_tool_rounds = max_tool_rounds
        self.verbose = verbose
        self.history: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

        if not self.api_key:
            raise RuntimeError("Set OPENAI_API_KEY before running this agent.")

    @property
    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a UTF-8 text file from the agent workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "File path to read. Relative paths are resolved from the agent workspace.",
                            },
                            "max_chars": {
                                "type": "integer",
                                "description": "Maximum number of characters to return. Defaults to 20000.",
                                "default": 20000,
                            },
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_bash",
                    "description": "Execute a bash command in the agent workspace and return stdout, stderr, and exit code.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "Command to run with bash -lc.",
                            },
                            "timeout_seconds": {
                                "type": "integer",
                                "description": "Maximum runtime in seconds. Defaults to 120.",
                                "default": 120,
                            },
                        },
                        "required": ["command"],
                    },
                },
            }
        ]

    def run(self, user_text: str) -> str:
        """Add user input, loop through tool calls, and return final text."""
        self.history.append({"role": "user", "content": user_text})

        final_text = ""
        for round_index in range(1, self.max_tool_rounds + 1):
            if self.verbose:
                print(f"\n--- agent round {round_index} ---")

            message, raw_response = self._chat_completion()
            self._print_raw_response(raw_response)
            self._print_assistant_message(message)
            self.history.append(message)

            content = message.get("content") or ""
            if content:
                final_text = content

            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                return final_text

            for tool_call in tool_calls:
                tool_result = self._execute_tool_call(tool_call)
                self.history.append(tool_result)

        warning = f"Stopped after {self.max_tool_rounds} tool rounds."
        print(warning)
        return final_text or warning

    def _chat_completion(self) -> tuple[dict[str, Any], dict[str, Any]]:
        body = {
            "model": self.model,
            "messages": self.history,
            "tools": self.tools,
            "tool_choice": "auto",
        }
        request = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP error {exc.code}: {detail}") from exc

        choice = raw["choices"][0]
        message = choice["message"]
        return message, raw

    def _execute_tool_call(self, tool_call: dict[str, Any]) -> dict[str, Any]:
        function = tool_call.get("function") or {}
        name = function.get("name")
        raw_args = function.get("arguments") or "{}"

        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = {}

        if name == "run_bash":
            command = str(args.get("command", ""))
            timeout_seconds = int(args.get("timeout_seconds", 120))
            result_text = self.run_bash(command, timeout_seconds).as_text()
        elif name == "read_file":
            path = str(args.get("path", ""))
            max_chars = int(args.get("max_chars", 20000))
            result_text = json.dumps(self.read_file(path, max_chars), indent=2)
        else:
            result_text = json.dumps({"error": f"Unknown tool: {name}"})

        print("\n[tool result]")
        print(result_text)

        return {
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": result_text,
        }

    def run_bash(self, command: str, timeout_seconds: int = 120) -> BashResult:
        print("\n[tool call]")
        print(json.dumps({"name": "run_bash", "command": command, "cwd": self.cwd, "timeout_seconds": timeout_seconds}, indent=2))

        try:
            completed = subprocess.run(
                ["bash", "-lc", command],
                cwd=self.cwd,
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
            )
            return BashResult(
                command=command,
                exit_code=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
            )
        except subprocess.TimeoutExpired as exc:
            return BashResult(
                command=command,
                exit_code=None,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
                timed_out=True,
            )

    def read_file(self, path: str, max_chars: int = 20000) -> dict[str, Any]:
        print("\n[tool call]")
        print(json.dumps({"name": "read_file", "path": path, "cwd": self.cwd, "max_chars": max_chars}, indent=2))

        if not path.strip():
            return {"ok": False, "error": "No path provided."}

        absolute_path = path if os.path.isabs(path) else os.path.join(self.cwd, path)
        absolute_path = os.path.abspath(absolute_path)

        try:
            with open(absolute_path, "r", encoding="utf-8") as file:
                content = file.read(max_chars + 1)
        except OSError as exc:
            return {"ok": False, "path": path, "absolute_path": absolute_path, "error": str(exc)}
        except UnicodeDecodeError as exc:
            return {
                "ok": False,
                "path": path,
                "absolute_path": absolute_path,
                "error": f"Could not decode file as UTF-8: {exc}",
            }

        truncated = len(content) > max_chars
        if truncated:
            content = content[:max_chars]

        return {
            "ok": True,
            "path": path,
            "absolute_path": absolute_path,
            "truncated": truncated,
            "content": content,
        }

    def _print_raw_response(self, raw_response: dict[str, Any]) -> None:
        if not self.verbose:
            return
        print("\n[raw llm response]")
        print(json.dumps(raw_response, indent=2))

    def _print_assistant_message(self, message: dict[str, Any]) -> None:
        print("\n[assistant message]")
        content = message.get("content")
        if content:
            print(content)
        else:
            print("<no text; tool call only>")

        tool_calls = message.get("tool_calls") or []
        for tool_call in tool_calls:
            print("\n[assistant requested tool]")
            print(json.dumps(tool_call, indent=2))


def main() -> None:
    try:
        agent = Agent()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)

    print("Simple coding agent. Type 'exit' or press Ctrl-D to quit.")
    print(f"Model: {agent.model}")
    print(f"Workspace: {agent.cwd}")

    while True:
        try:
            user_text = input("\nyou> ").strip()
        except EOFError:
            print()
            break

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", ":q"}:
            break

        try:
            agent.run(user_text)
        except KeyboardInterrupt:
            print("\nInterrupted current turn.")
        except Exception as exc:  # Keep the REPL alive while showing failures.
            print(f"\n[error] {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
