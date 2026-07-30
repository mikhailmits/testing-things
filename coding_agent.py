#!/usr/bin/env python3
"""A tiny one-file coding agent with history, Bash, and file reading tools.

Environment:
  OPENAI_API_KEY   Required for the default OpenAI-compatible endpoint.
  OPENAI_MODEL     Optional, defaults to gpt-4.1-mini.
  OPENAI_BASE_URL  Optional, defaults to https://api.openai.com/v1.

Run:
  python3 coding_agent.py
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import textwrap
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional


BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a Bash command in the current working directory and return stdout/stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The Bash command to execute.",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Maximum time to allow the command to run.",
                    "default": 60,
                    "minimum": 1,
                    "maximum": 600,
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}


READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a UTF-8 text file from the current working directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path to read. Relative paths are resolved from the current working directory.",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum number of characters to return.",
                    "default": 20000,
                    "minimum": 1,
                    "maximum": 200000,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}


DEFAULT_SYSTEM_PROMPT = """
You are a small coding agent running in a terminal.

You can call two tools:
- bash(command, timeout_seconds): execute shell commands in the current working directory.
- read_file(path, max_chars): read a UTF-8 text file from the current working directory.

Before tool calls, briefly state your visible plan in normal text. Keep it concise.
After tool results, explain what happened and either continue with another tool call or give the final answer.
Do not claim you ran a command unless you used the bash tool.
""".strip()


@dataclass
class AgentEvent:
    kind: str
    data: Dict[str, Any]


class Agent:
    """Minimal OpenAI-compatible chat agent with persistent history."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.history: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    def run_turn(self, user_text: str, max_tool_rounds: int = 10) -> List[AgentEvent]:
        """Add a user message, loop through model/tool steps, and return everything that happened."""
        events: List[AgentEvent] = []
        self.history.append({"role": "user", "content": user_text})
        events.append(AgentEvent("user", {"text": user_text}))

        for round_index in range(max_tool_rounds):
            response = self._chat_completion()
            message = response["choices"][0]["message"]
            self.history.append(message)
            events.append(AgentEvent("raw_assistant_message", message))

            text = message.get("content")
            if text:
                events.append(AgentEvent("assistant_text", {"text": text}))

            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                return events

            for tool_call in tool_calls:
                function = tool_call.get("function", {})
                name = function.get("name", "")
                raw_args = function.get("arguments") or "{}"
                args = self._parse_tool_args(raw_args)

                events.append(
                    AgentEvent(
                        "tool_call",
                        {
                            "id": tool_call.get("id"),
                            "name": name,
                            "arguments": args,
                            "raw_arguments": raw_args,
                        },
                    )
                )

                result = self._run_tool(name, args)
                events.append(AgentEvent("tool_result", result))
                self.history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.get("id"),
                        "name": name,
                        "content": json.dumps(result, ensure_ascii=True),
                    }
                )

        events.append(
            AgentEvent(
                "error",
                {"message": f"Stopped after {max_tool_rounds} tool rounds to avoid an infinite loop."},
            )
        )
        return events

    def _chat_completion(self) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")

        payload = {
            "model": self.model,
            "messages": self.history,
            "tools": [BASH_TOOL, READ_FILE_TOOL],
            "tool_choice": "auto",
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"API request failed: HTTP {exc.code}: {detail}") from exc

    def _run_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "bash":
            return self._run_bash(args)
        if name == "read_file":
            return self._read_file(args)
        return {"ok": False, "error": f"Unknown tool: {name}"}

    def _run_bash(self, args: Dict[str, Any]) -> Dict[str, Any]:
        command = str(args.get("command", ""))
        timeout_seconds = int(args.get("timeout_seconds", 60))

        if not command.strip():
            return {"ok": False, "error": "No command provided."}

        try:
            completed = subprocess.run(
                command,
                shell=True,
                executable="/bin/bash",
                cwd=os.getcwd(),
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
            )
            return {
                "ok": completed.returncode == 0,
                "command": command,
                "cwd": os.getcwd(),
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "ok": False,
                "command": command,
                "cwd": os.getcwd(),
                "error": f"Timed out after {timeout_seconds} seconds.",
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or "",
            }

    def _read_file(self, args: Dict[str, Any]) -> Dict[str, Any]:
        path = str(args.get("path", ""))
        max_chars = int(args.get("max_chars", 20000))

        if not path.strip():
            return {"ok": False, "error": "No path provided."}

        absolute_path = path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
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

    @staticmethod
    def _parse_tool_args(raw_args: str) -> Dict[str, Any]:
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"_parse_error": "Invalid JSON arguments.", "raw": raw_args}


def render_events(events: Iterable[AgentEvent]) -> None:
    for event in events:
        if event.kind == "user":
            continue

        if event.kind == "assistant_text":
            print("\n[assistant]")
            print(event.data["text"])
            continue

        if event.kind == "tool_call":
            name = event.data["name"]
            args = event.data["arguments"]
            print("\n[tool call]")
            print(f"{name}({json.dumps(args, ensure_ascii=True)})")
            continue

        if event.kind == "tool_result":
            print("\n[tool result]")
            print(format_tool_result(event.data))
            continue

        if event.kind == "raw_assistant_message":
            print("\n[raw assistant message]")
            print(json.dumps(event.data, indent=2, ensure_ascii=True))
            continue

        if event.kind == "error":
            print("\n[error]")
            print(event.data["message"])
            continue

        print(f"\n[{event.kind}]")
        print(json.dumps(event.data, indent=2, ensure_ascii=True))


def format_tool_result(result: Dict[str, Any]) -> str:
    lines = [
        f"ok: {result.get('ok')}",
    ]
    if result.get("cwd"):
        lines.append(f"cwd: {result.get('cwd')}")
    if "returncode" in result:
        lines.append(f"returncode: {result.get('returncode', '')}")
    if result.get("path"):
        lines.append(f"path: {result['path']}")
    if result.get("absolute_path"):
        lines.append(f"absolute_path: {result['absolute_path']}")
    if "truncated" in result:
        lines.append(f"truncated: {result['truncated']}")
    if result.get("command"):
        lines.append(f"command: {shlex.quote(result['command'])}")
    if result.get("error"):
        lines.append(f"error: {result['error']}")
    if result.get("content"):
        lines.append("content:\n" + indent_block(result["content"]))
    if result.get("stdout"):
        lines.append("stdout:\n" + indent_block(result["stdout"]))
    if result.get("stderr"):
        lines.append("stderr:\n" + indent_block(result["stderr"]))
    return "\n".join(lines)


def indent_block(text: str) -> str:
    return textwrap.indent(text.rstrip(), "  ")


def main() -> int:
    agent = Agent()
    print(f"Simple coding agent. model={agent.model} cwd={os.getcwd()}")
    print("Type /exit or press Ctrl-D to quit.\n")

    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return 0

        if not user_text:
            continue
        if user_text in {"/exit", "/quit"}:
            print("bye")
            return 0

        try:
            events = agent.run_turn(user_text)
            render_events(events)
            print()
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
