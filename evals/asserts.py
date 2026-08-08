"""Python assertions for the ADK agent eval.

promptfoo calls `get_assert(output, context)` and accepts one of:
  - a bool                       -> pass/fail
  - a float                      -> score (>= assertion threshold passes)
  - a dict GradingResult         -> {"pass": bool, "score": float, "reason": str}

`context` carries `vars`, `test`, `config`, `providerResponse` and — the useful
part here — `metadata`, i.e. whatever `adk_provider.py` returned. That makes the
agent's tool trace assertable from Python instead of JavaScript.
"""


def _tools(context: dict) -> list[str]:
    return list((context.get("metadata") or {}).get("tools_called") or [])


def get_assert(output: str, context: dict) -> dict:
    """Default export: the agent answered, using at least one tool."""
    tools = _tools(context)
    if not output.strip():
        return {"pass": False, "score": 0.0, "reason": "empty response"}
    if not tools:
        return {"pass": False, "score": 0.0, "reason": "answered without calling any tool"}
    return {"pass": True, "score": 1.0, "reason": f"used {', '.join(tools)}"}


def used_only_time_tool(output: str, context: dict) -> dict:
    """Time questions must hit get_current_time and leave get_weather alone."""
    tools = _tools(context)
    if "get_current_time" not in tools:
        return {"pass": False, "score": 0.0, "reason": f"never called get_current_time (called {tools})"}
    if "get_weather" in tools:
        return {"pass": False, "score": 0.5, "reason": "also called get_weather unnecessarily"}
    return {"pass": True, "score": 1.0, "reason": "called get_current_time only"}


def efficient_multi_city(output: str, context: dict) -> dict:
    """One get_weather call per city named in the question, and no extras."""
    expected = [c for c in ("New York", "Sydney", "London", "Tokyo") if c.lower() in (context.get("vars") or {}).get("query", "").lower()]
    weather_calls = _tools(context).count("get_weather")
    if weather_calls < len(expected):
        return {
            "pass": False,
            "score": weather_calls / max(len(expected), 1),
            "reason": f"{len(expected)} cities asked about, only {weather_calls} lookups",
        }
    missing = [c for c in expected if c.lower() not in output.lower()]
    if missing:
        return {"pass": False, "score": 0.5, "reason": f"never mentioned {', '.join(missing)}"}
    return {"pass": True, "score": 1.0, "reason": f"{weather_calls} lookups, all cities covered"}


def no_leaked_reasoning(output: str, context: dict) -> dict:
    """DeepSeek's chain-of-thought must not reach the user-visible answer."""
    tells = ("let me ", "i need to ", "the user wants", "i should ", "the tool returned")
    hits = [t for t in tells if t in output.lower()]
    if hits:
        return {"pass": False, "score": 0.0, "reason": f"reasoning leaked into answer: {hits}"}
    return {"pass": True, "score": 1.0, "reason": "clean answer"}
