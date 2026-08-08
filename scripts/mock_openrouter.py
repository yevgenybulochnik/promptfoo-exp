"""Tiny OpenAI-compatible stub that stands in for OpenRouter.

Lets you exercise the whole ADK -> LiteLLM -> HTTP -> promptfoo chain without an
API key or spending credits. It fakes one tool-call round trip: if the incoming
messages contain no tool result yet it asks for `get_weather`/`get_current_time`,
otherwise it echoes the tool result back as the final answer.

    uv run python scripts/mock_openrouter.py &
    OPENROUTER_BASE_URL=http://127.0.0.1:8899/v1 OPENROUTER_API_KEY=mock \
        uv run python evals/adk_provider.py "What's the weather in Tokyo?"
"""

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8899
KNOWN_CITIES = ("new york", "london", "tokyo", "sydney")


def _pick_city(text: str) -> str:
    lowered = text.lower()
    for city in KNOWN_CITIES:
        if city in lowered:
            return city.title()
    match = re.search(r"\bin ([A-Z][a-zA-Z ]+)", text)
    return match.group(1).strip() if match else "Atlantis"


def _reply(messages: list[dict], tools: list[dict] | None) -> dict:
    user_text = next(
        (m.get("content") or "" for m in messages if m.get("role") == "user"), ""
    )
    if isinstance(user_text, list):  # content parts
        user_text = " ".join(p.get("text", "") for p in user_text)

    tool_results = [m for m in messages if m.get("role") == "tool"]
    if tools and not tool_results:
        name = "get_current_time" if "time" in user_text.lower() else "get_weather"
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_mock_1",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps({"city": _pick_city(user_text)}),
                    },
                }
            ],
        }

    payload = tool_results[-1].get("content") if tool_results else ""
    try:
        parsed = json.loads(payload) if isinstance(payload, str) else payload
    except json.JSONDecodeError:
        parsed = {}
    if isinstance(parsed, dict) and parsed.get("status") == "error":
        content = (
            f"{parsed.get('error_message', 'No data available.')} "
            "I can cover New York, London, Tokyo, and Sydney."
        )
    elif isinstance(parsed, dict) and parsed.get("report"):
        content = parsed["report"]
    else:
        content = str(payload) or "Mock response."
    return {"role": "assistant", "content": content}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"] or 0)))
        message = _reply(body.get("messages", []), body.get("tools"))
        response = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "mock"),
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                }
            ],
            "usage": {"prompt_tokens": 42, "completion_tokens": 17, "total_tokens": 59},
        }
        encoded = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args):  # keep eval output readable
        pass


if __name__ == "__main__":
    print(f"mock openrouter listening on http://127.0.0.1:{PORT}/v1", flush=True)
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
