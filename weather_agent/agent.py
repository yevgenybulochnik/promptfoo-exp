"""Weather agent: Google ADK + LiteLLM -> OpenRouter -> DeepSeek.

`adk run weather_agent` / `adk web` discover this file via the package's
`__init__.py` and pick up the module-level `root_agent` symbol.
"""

import os
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import find_dotenv, load_dotenv
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

# `adk run` only auto-loads a .env sitting next to this file; loading here too
# means a repo-root .env works for both the CLI and the promptfoo provider.
load_dotenv(find_dotenv(usecwd=True))

# LiteLLM routes on the "openrouter/" prefix and reads OPENROUTER_API_KEY.
MODEL = os.environ.get("OPENROUTER_MODEL", "deepseek/deepseek-chat")
API_BASE = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

_CITIES = {
    "new york": ("America/New_York", 22, "sunny"),
    "london": ("Europe/London", 14, "overcast with light rain"),
    "tokyo": ("Asia/Tokyo", 28, "humid and clear"),
    "sydney": ("Australia/Sydney", 19, "windy"),
}


def get_weather(city: str) -> dict:
    """Returns the current weather report for a city.

    Args:
        city: Name of the city, e.g. "New York".

    Returns:
        dict: status "success" with a `report` string, or status "error" with
            an `error_message`.
    """
    entry = _CITIES.get(city.strip().lower())
    if not entry:
        return {
            "status": "error",
            "error_message": f"No weather station is configured for '{city}'.",
        }
    _, celsius, conditions = entry
    fahrenheit = round(celsius * 9 / 5 + 32)
    return {
        "status": "success",
        "report": (
            f"The weather in {city.title()} is {conditions}, "
            f"{celsius} degrees Celsius ({fahrenheit} degrees Fahrenheit)."
        ),
    }


def get_current_time(city: str) -> dict:
    """Returns the current local time in a city.

    Args:
        city: Name of the city, e.g. "Tokyo".

    Returns:
        dict: status "success" with a `report` string, or status "error" with
            an `error_message`.
    """
    entry = _CITIES.get(city.strip().lower())
    if not entry:
        return {
            "status": "error",
            "error_message": f"No timezone is configured for '{city}'.",
        }
    tz = ZoneInfo(entry[0])
    now = datetime.now(tz)
    return {
        "status": "success",
        "report": f"The current time in {city.title()} is {now.strftime('%Y-%m-%d %H:%M:%S %Z%z')}.",
    }


def build_agent(model: str | None = None) -> Agent:
    """Builds the agent, optionally overriding the model slug.

    Args:
        model: OpenRouter slug without the `openrouter/` prefix, e.g.
            "deepseek/deepseek-chat". Defaults to OPENROUTER_MODEL.
    """
    return Agent(
        name="weather_agent",
        model=LiteLlm(
            model=f"openrouter/{model or MODEL}",
            api_base=API_BASE,
            temperature=0,
        ),
        description="Answers questions about the weather and local time in a city.",
        instruction=(
            "You are a concise weather and time assistant.\n"
            "- Use the `get_weather` and `get_current_time` tools to answer; never"
            " invent readings from your own knowledge.\n"
            "- If a tool returns an error, tell the user plainly that you have no"
            " data for that city and list the cities you do cover:"
            " New York, London, Tokyo, Sydney.\n"
            "- Keep answers to one or two sentences. No preamble."
        ),
        tools=[get_weather, get_current_time],
    )


# `adk run` / `adk web` discover this module-level symbol.
root_agent = build_agent()
