# ADK + LiteLLM + OpenRouter (DeepSeek) + promptfoo

A working Google ADK agent whose model is DeepSeek on OpenRouter (routed through
LiteLLM), plus a promptfoo suite that evaluates the agent — not just the raw
model — including which tools it chose.

```
weather_agent/          ADK agent package; `adk run weather_agent` finds root_agent here
  agent.py              root_agent = Agent(model=LiteLlm("openrouter/deepseek/..."), tools=[...])
  __init__.py           `from . import agent` — required for ADK discovery
evals/
  adk_provider.py       promptfoo custom provider: runs the agent via InMemoryRunner
  promptfooconfig.yaml  test cases + assertions (text, tool-choice, LLM rubric)
scripts/
  mock_openrouter.py    offline OpenAI-compatible stub, for testing without credits
```

## Setup

```bash
uv sync          # python deps (google-adk, litellm)
npm install      # promptfoo
cp .env.example .env   # then add your OPENROUTER_API_KEY
```

`.env` is already populated with the key copied from `../deepeval-exp/.env` and
defaults to `deepseek/deepseek-v4-flash`. Any tool-capable slug from
[openrouter.ai/models](https://openrouter.ai/models) works — set
`OPENROUTER_MODEL`.

## Run the agent

```bash
uv run adk run weather_agent    # interactive CLI, type `exit` to quit
uv run adk web                  # browser dev UI at http://localhost:8000
```

Both commands discover the agent by importing `weather_agent/__init__.py` and
reading the module-level `root_agent`. Run them from the repo root — ADK scans
the current directory for agent packages.

## Run the evals

```bash
npm run eval           # full suite against real OpenRouter
npm run eval -- --no-cache
npm run view           # browse results in the promptfoo UI
```

Results are also written to `evals/results/latest.json`.

## How the pieces connect

**LiteLLM → OpenRouter.** `LiteLlm(model="openrouter/deepseek/...")` — the
`openrouter/` prefix is what makes LiteLLM route there, and it picks up
`OPENROUTER_API_KEY` from the environment. Extra kwargs (`api_base`,
`temperature`) are forwarded to `litellm.completion`.

**ADK → promptfoo.** promptfoo has no native ADK provider, so
`evals/adk_provider.py` implements the `call_api(prompt, options, context)`
contract: it spins up a fresh `InMemoryRunner` session per test case, streams
the agent's events, and returns

```python
{"output": ..., "tokenUsage": {...}, "metadata": {"tools_called": [...], "reasoning": "..."}}
```

`pythonExecutable: .venv/bin/python` in the config is what makes promptfoo use
this repo's uv venv. Because npm scripts always run from the repo root, that
relative path resolves correctly — invoke the eval via `npm run eval` rather
than calling `promptfoo` from inside `evals/`.

**Comparing models.** The config lists `file://adk_provider.py` twice with
different `config.model` values; promptfoo keys a run on id+config, so each one
becomes its own column (named by `label`) and every test runs against both.
`weather_agent.agent.build_agent(model)` is what makes this work — the provider
builds an agent per call from `config.model` instead of importing the
module-level `root_agent`, which is fixed at `OPENROUTER_MODEL`. The `llm-rubric`
grader in `defaultTest` stays pinned to one model on purpose, so the comparison
measures candidates and not graders. `--filter-providers <regex>` re-runs a
single column.

**Grading tool choice.** `metadata.tools_called` is visible to code assertions
as `context["metadata"]`, so a test can assert the agent called
`get_current_time` and *not* `get_weather` — a behavior that text assertions
alone would miss. Model-graded checks (`llm-rubric`) use the same DeepSeek model
via promptfoo's native `openrouter:` provider, configured in `defaultTest`.

**Python assertions.** `evals/asserts.py` holds them; two forms are in use:

```yaml
- type: python
  value: len(output.strip()) > 0            # inline expression
- type: python
  value: file://asserts.py:used_only_time_tool   # file:func, default func is get_assert
```

A function takes `(output, context)` and returns a bool, a float score, or a
`{"pass", "score", "reason"}` dict — the `reason` shows up in the results table
and in `latest.json`, which makes failures self-explaining (`"also called
get_weather unnecessarily"`). `context` carries `vars`, `test`, `config`,
`providerResponse`, and `metadata`. Assertions run under the same interpreter as
the provider (verified: `.venv/bin/python`), so they can import project deps;
`PROMPTFOO_PYTHON` overrides it explicitly. `javascript` assertions work
identically and a couple remain in the config for comparison.

**Reasoning vs. answer.** DeepSeek returns reasoning content, which ADK converts
into parts flagged `thought=True`. The provider strips those from `output` (they
would otherwise pollute every assertion) and keeps them in `metadata.reasoning`.

## Testing without spending credits

```bash
uv run python scripts/mock_openrouter.py &
npm run eval:mock
```

The stub fakes one tool-call round trip, so it exercises the entire
ADK → LiteLLM → HTTP → promptfoo path offline. Note that model-graded
assertions still call the real OpenRouter API, since the grader is a separate
promptfoo provider.

## Notes / gotchas

- `litellm` is pinned `<1.90`: 1.9x ships a Rust extension with no prebuilt
  wheel for x86_64 macOS and fails to build from source here.
- If you have a `VIRTUAL_ENV` pointing at another project, `uv run` prints a
  warning and correctly ignores it in favor of this repo's `.venv`.

## Extending

- **More tools:** add a typed, docstring'd function to `weather_agent/agent.py`
  and list it in `tools=[...]`. ADK builds the schema from the signature.
- **Multi-turn tests:** `adk_provider.py` creates one session per call; to test
  a conversation, send several turns through `runner.run_async` reusing the same
  `session.id`.
- **Compare models:** add another entry under `providers:` with a different
  `config.model` (see below), or point one provider at `openrouter:deepseek/...`
  directly to compare "agent with tools" vs "bare model".
