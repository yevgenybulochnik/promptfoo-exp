"""promptfoo custom provider that drives the ADK `root_agent`.

promptfoo calls `call_api(prompt, options, context)` once per test case. Each
call runs a fresh in-memory ADK session so test cases stay independent.

Returned metadata (`tools_called`) is what the `javascript` assertions in
promptfooconfig.yaml inspect, so tool usage is gradeable and not just the text.
"""

import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types  # noqa: E402

from weather_agent.agent import build_agent  # noqa: E402

APP_NAME = "weather_agent_eval"


def call_api(prompt: str, options: dict | None = None, context: dict | None = None) -> dict:
    options = options or {}
    config = options.get("config") or {}
    try:
        return asyncio.run(_invoke(prompt, config))
    except Exception as exc:  # surfaced by promptfoo as a test error, not a crash
        return {"error": f"{type(exc).__name__}: {exc}"}


async def _invoke(prompt: str, config: dict) -> dict:
    user_id = config.get("user_id", "promptfoo")
    # `config.model` lets one provider file back several model columns; without
    # it the agent falls back to OPENROUTER_MODEL.
    agent = build_agent(config.get("model"))
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    session = await runner.session_service.create_session(
        app_name=APP_NAME, user_id=user_id
    )

    message = types.Content(role="user", parts=[types.Part(text=prompt)])
    final_text: list[str] = []
    reasoning: list[str] = []
    tools_called: list[str] = []
    prompt_tokens = completion_tokens = 0

    try:
        async for event in runner.run_async(
            user_id=user_id, session_id=session.id, new_message=message
        ):
            for call in event.get_function_calls():
                tools_called.append(call.name)

            usage = event.usage_metadata
            if usage:
                prompt_tokens += usage.prompt_token_count or 0
                completion_tokens += usage.candidates_token_count or 0

            if event.content and event.content.parts:
                # DeepSeek's reasoning arrives as `thought=True` parts; keep it
                # out of the graded output but stash it for debugging.
                reasoning.extend(
                    p.text for p in event.content.parts if p.text and p.thought
                )
                if event.is_final_response():
                    final_text.extend(
                        p.text for p in event.content.parts if p.text and not p.thought
                    )
    finally:
        await runner.close()

    return {
        "output": "".join(final_text).strip(),
        "tokenUsage": {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": prompt_tokens + completion_tokens,
        },
        "metadata": {
            "tools_called": tools_called,
            "reasoning": "\n".join(reasoning).strip(),
        },
    }


if __name__ == "__main__":  # manual smoke test: python evals/adk_provider.py "..."
    import json

    query = sys.argv[1] if len(sys.argv) > 1 else "What's the weather in Tokyo?"
    print(json.dumps(call_api(query), indent=2))
