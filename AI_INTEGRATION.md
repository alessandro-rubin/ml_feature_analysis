# AI Integration

TESSA's analysis pipeline can be driven by a language model that decides what to
measure, reads the evidence, and — the point of this layer — **invents new
features** when the stock aggregates cannot see what distinguishes the classes.

Everything lives in `src/tessa/ai/`. The tool functions themselves import no
model SDK, so one implementation serves every driver below, and you can call
them straight from Python with no model at all.

---

## Ways to drive it

| Route | Model | Needs |
|---|---|---|
| **MCP client** (Claude Desktop, Claude Code, Cline, Zed, …) | whatever the client uses | no API key of your own |
| **`tessa-agent --provider groq`** (default) | open-weight, via Groq (paid tier) | `GROQ_API_KEY` |
| **`tessa-agent --provider openrouter`** | a free model, or any other with `--model` | `OPENROUTER_API_KEY` |
| **`tessa-agent --provider openai`** | OpenAI models | `OPENAI_API_KEY` |
| **`tessa-agent --provider anthropic`** | Claude | `ANTHROPIC_API_KEY` |
| **`tessa-agent --provider ollama`** (or `lmstudio`, `llamacpp`, `vllm`) | open-weight, on your own machine | a local server; see [Running with a local model](#running-with-a-local-model) |
| **`tessa-agent --offline`** | none | nothing |

MCP is a protocol, not a vendor. Running `tessa-mcp` and connecting Claude
Desktop means *that client's* model drives the tools — so a Claude subscription
is enough and no API key is involved.

To try it at no cost, use `--provider openrouter`. Its default model is free, at
50 requests a day (one per turn, so add `--max-turns 15`) or 1,000 once the
account has bought $10 of credit. **NVIDIA logs what the free model is sent and
uses it to improve its products: synthetic or public data only.** Groq's free
tier is too small for this agent, at 8,000 tokens a minute against roughly 5,000
or more per call.

### Install

```bash
uv sync --extra ai              # OpenAI-compatible drivers + MCP server
uv sync --extra ai-anthropic    # adds the Claude driver
uv sync --all-extras            # everything
```

> **Note on the extra names.** Before v0.2.0 the removed `[ai]` extra meant the
> Anthropic path. The extras now split along credential lines instead: `ai` is
> everything that works without an Anthropic key, `ai-anthropic` adds the rest.

---

## Quick start

Generate a synthetic dataset and drive every tool with no model and no tokens:

```bash
uv run tessa-agent --data-root ./demo_data --make-demo --offline
```

Then with a model:

```bash
export GROQ_API_KEY=gsk_...
uv run tessa-agent \
  --data-root ./demo_data --labels ./demo_data/labels.parquet \
  --goal "What separates calm from jittery events? Invent features if the stock aggregates are not enough." \
  --provider groq
```

Or from Python, with no model in the loop at all:

```python
from tessa.ai import tools

sid = tools.create_session(data_root="data", labels_path="labels.xlsx")["session_id"]
tools.build_events(sid)
tools.create_feature(sid, "vibration__jerk", 'pl.col("vibration").diff().abs()',
                     rationale="the classes differ in ordering, not level")
tools.materialize(sid, feature_names=["vibration__jerk"])
tools.run_analysis(sid, "separability")
```

### MCP client config

```jsonc
{"mcpServers": {"tessa": {"command": "tessa-mcp"}}}
```

An MCP client runs its own loop, so it does not get the system prompt of `tessa-agent`.
The playbook reaches its model in three ways instead:

- **The server's instructions**, which clients may add to the model's context: the
  honesty requirements, what a finding without labels is and is not, and the operating
  rules. They are kept under 4,096 characters, as Claude Code cuts longer ones.
- **Two resources** with the full playbook, `tessa://playbook/labelled` and
  `tessa://playbook/unlabelled`. The instructions tell the model to read one before it
  starts.
- **The prompt `explore`** (`/mcp__tessa__explore` in Claude Code), with a goal, a data
  root and an optional labels file. It starts an exploration as `tessa-agent --goal` does.

These are the system prompt of `tessa-agent` with other operating rules: there is no turn
limit to mention, and calls sent together may not run in the order given. The tools are
listed with the same descriptions and argument schemas that `tessa-agent` and
`tessa-eval` send.

---

## Running with a local model

A model on your own machine drives the same tools through the same loop. There
is no API key and no per-token cost, and nothing leaves the machine: the model
sees your channel names, class balance and analysis results, and with a local
server none of that is sent to a provider.

The price is reliability and speed. A run is 20-40 turns, each a tool call that
must be valid JSON against a 27-tool schema, and that is harder for an 8-30B
model than for a frontier one. Expect more malformed calls, shallower feature
ideas and slower turns, and use the largest model your memory allows.

### What you need

| Model (Ollama tag) | Memory at a 32k window | Notes |
|---|---|---|
| `qwen3:8b` | about 10 GB | the smallest that is usable; more malformed calls |
| `qwen3:14b` | about 15 GB | **the default**: good tool calling for its size |
| `gpt-oss:20b` | about 16 GB | strong tool use; a reasoning model |
| `qwen3:30b` | about 22 GB | mixture of experts with 3B active parameters: fast even partly on CPU |

Memory figures are rough: weights at Ollama's default 4-bit quantization plus the
KV cache for a 32k-token window. Newer families with tool calling, such as Qwen
3.5 and Gemma 4, are worth trying; check their sizes in the
[Ollama library's Tools filter](https://ollama.com/search?c=tools) and pass the
tag with `--model`. On Ollama a model without tool calling is refused before the
run; on LM Studio the check warns about one.

**The context window is the setting that matters most.** The system prompt and
tool definitions alone take about 8k tokens, and every tool result adds to them.
Ollama's default window depends on VRAM: 4k tokens below 24 GiB, 32k from 24 to
48 GiB, 256k above. At 4k even the fixed part of the prompt does not fit. Nor
does Ollama reject a prompt that is too long: it silently drops the oldest
messages, the one stating your goal first. `tessa-agent` checks the window
before the first turn and refuses one that is too small, naming the fix, and
keeps the conversation inside a window that is big enough (see below). Aim for
32k tokens; 16k works, with older tool results elided sooner.

### Ollama (recommended)

```bash
# 1. Install it: https://ollama.com/download (on Linux: curl -fsSL https://ollama.com/install.sh | sh)

# 2. Start the server with a 32k window
OLLAMA_CONTEXT_LENGTH=32768 ollama serve

# 3. In another terminal, download the model (about 9 GB)
ollama pull qwen3:14b

# 4. Run the agent
uv sync --extra ai
uv run tessa-agent --data-root ./demo_data --make-demo --provider ollama \
  --goal "What separates calm from jittery events? Invent features if the stock aggregates are not enough."
```

If Ollama already runs in the background (the desktop app, or the Linux
installer's systemd service), set the variable where that process reads it,
then restart it:

- **macOS app:** `launchctl setenv OLLAMA_CONTEXT_LENGTH 32768`, or the context
  length slider in the app's settings.
- **Linux service:** `sudo systemctl edit ollama.service`, add
  `Environment="OLLAMA_CONTEXT_LENGTH=32768"` under `[Service]`, then
  `sudo systemctl daemon-reload && sudo systemctl restart ollama`.
- **Windows:** add `OLLAMA_CONTEXT_LENGTH` to your user environment variables,
  quit Ollama from the taskbar and start it again.

If you cannot change the server, give the model its own window instead:

```bash
printf 'FROM qwen3:14b\nPARAMETER num_ctx 32768\n' > Modelfile
ollama create qwen3-14b-32k -f Modelfile
uv run tessa-agent ... --provider ollama --model qwen3-14b-32k
```

`ollama ps` shows the window a loaded model got (`CONTEXT`) and how much of it
runs on the GPU (`PROCESSOR`). For Ollama on another machine, start it there
with `OLLAMA_HOST=0.0.0.0:11434` and pass `--base-url http://<host>:11434/v1`.
Ollama has no authentication, so do that on a trusted network only.

### LM Studio

1. Install [LM Studio](https://lmstudio.ai) and download a model with native
   tool use (the hammer badge in the app), in the app or with `lms get <model>`.
   Other models get LM Studio's generic call format and produce more malformed
   calls; the check before the run warns about them.
2. Start the server and load the model with a 32k window. Load it explicitly:
   a model the server loads on demand gets the default context length.

   ```bash
   lms server start
   lms load <model> --context-length 32768
   ```

3. Run the agent. `--model` is only needed when LM Studio offers several models;
   the names are those `lms ls` lists.

   ```bash
   uv run tessa-agent ... --provider lmstudio --model <model>
   ```

   If you turned on API authentication in LM Studio, export the token as
   `LM_API_TOKEN`. The context window is read from LM Studio's `/api/v1` REST
   API (LM Studio 0.4 and later), or from `/api/v0` on older versions.

### llama.cpp

Install it with `brew install llama.cpp` (macOS, Linux), `winget install
llama.cpp` (Windows), or a [release binary](https://github.com/ggml-org/llama.cpp/releases),
then start the server on a GGUF file or a Hugging Face repository:

```bash
llama-server -hf ggml-org/gpt-oss-20b-GGUF --jinja -c 32768 -np 1
# or a file you already have:
llama-server -m ./model.gguf --jinja -c 32768 -np 1

uv run tessa-agent ... --provider llamacpp
```

`--jinja` (the default in recent builds) is what makes the server parse tool
calls; `-np 1` gives the whole window to one conversation instead of splitting
it between parallel slots. The preset expects llama-server's default port,
9931; builds from before that default listened on 8080, so for one of those
pass `--base-url http://localhost:8080/v1`. If the server was started with
`--api-key`, export the same key as `LLAMA_API_KEY`.

### vLLM

For Linux with an NVIDIA or AMD GPU. vLLM parses tool calls only when told which
format the model uses:

```bash
pip install vllm
vllm serve Qwen/Qwen3-14B --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
# gpt-oss:  vllm serve openai/gpt-oss-20b --max-model-len 32768 \
#             --enable-auto-tool-choice --tool-call-parser openai

uv run tessa-agent ... --provider vllm
```

The parser for other models is in vLLM's tool-calling documentation. If the
server was started with `--api-key`, export the same key as `VLLM_API_KEY`.

### What `tessa-agent` does differently for a local server

- **It checks the server before the first turn** (`tessa.ai.local.probe`): that
  it answers, that it has the model (with the command to get it), that the
  model can call tools (Ollama refuses one that cannot; LM Studio warns), that
  the context window leaves room for tool results after the prompt and a reply,
  that the model is already loaded (LM Studio), and whether it spills onto the
  CPU (Ollama). It also warns when an Ollama model is a cloud model, whose
  prompts do leave the machine. `--skip-check` turns the check off.
- **It keeps the conversation inside the window.** It reads the window from the
  server (Ollama, llama.cpp, vLLM, and LM Studio for a loaded model), or takes
  it from `--context-length`. Before a request would overflow, the oldest tool
  results are replaced by a short note telling the model to call the tool again
  if it needs the result; each new result is capped at half the room
  available, and a reply at a quarter of the window. `--context-length` turns
  this on for any provider, but leave it off for Claude: its 1M-token window
  does not need it, and newer Claude models (Opus 5.5, Sonnet 5.5, Haiku 5.5,
  Fable 5.1) treat an edited earlier turn as invalid history.
- **It recovers tool calls a server left in the text.** When the server does not
  parse a model's call format, the call arrives as text (`<tool_call>{...}`,
  the `<function=...><parameter=...>` XML of Qwen3-Coder, Qwen3.5 and Qwen3.6,
  LM Studio's `[TOOL_REQUEST]{...}[END_TOOL_REQUEST]`, or a bare JSON object)
  and the run would end on its first turn. Such calls are run anyway, with a
  warning, because they mean the server's tool-calling setup needs fixing.
- **It samples at temperature 0.6** instead of 0: greedy decoding sends small
  models into repetition loops, and Ollama substitutes 1.0 when no temperature is
  sent. `--temperature` overrides it.
- **It sends a reasoning model's reasoning back with its turn.** Qwen3 and
  gpt-oss are built to see their earlier reasoning while they work through a
  chain of tool calls. Servers return it outside the message text, as
  `reasoning` (Ollama, vLLM) or `reasoning_content` (llama.cpp; LM Studio uses
  either), and it goes back under the name it came with. When the window gets
  tight, older turns' reasoning is dropped before any tool result is elided.
  `-v` prints it as it arrives; `--no-reasoning-echo` stops sending it back,
  for a server that rejects the field.
- **A model call may take 30 minutes** and is not retried, since a retry would
  repeat the wait. `--timeout` changes the limit.
- **A server that fails mid-run** (out of memory, restarted) ends the run with
  `stopped: backend_error` and exit code 1, keeping the turns already done.

### Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `No Ollama server is answering at ...` | the server is not running, or listens elsewhere | `ollama serve` (or the server's own command); `--base-url` |
| `... runs <model> with a 4096-token context window` | the server's default window | the window settings above |
| `does not serve 'qwen3:14b'` | the model is not downloaded | `ollama pull qwen3:14b`, or `--model` with one the message lists |
| `cannot call tools` | the model has no tool calling | a model with the Tools tag |
| warning `recovered N tool call(s) from the message text` | the server does not parse the model's calls | llama.cpp: `--jinja`; vLLM: `--enable-auto-tool-choice --tool-call-parser ...`; LM Studio: a model with native tool use |
| the run ends after one turn, with JSON in the text | as above, in a format that cannot be recovered | as above |
| `stopped: too_many_failures` | the model keeps sending invalid calls | a larger model; `-v` shows the calls and the hints it was given |
| every turn takes minutes | the model runs partly or fully on the CPU | a smaller model or window, or `qwen3:30b` |
| `stopped: backend_error` | the server ran out of memory or timed out | a smaller model or window; `--timeout` |
| `backend_error` on the second turn, naming `reasoning` | the server rejects the reasoning sent back | `--no-reasoning-echo` |

To check a setup end to end with a short real run:

```bash
TESSA_LIVE_LOCAL=ollama uv run pytest -m live -q
TESSA_LIVE_LOCAL=llamacpp TESSA_LIVE_MODEL=<id> uv run pytest -m live -q
```

---

## The tools

Call order is enforced in code: `create_session` → `build_events` →
`materialize` → analyses. Getting it wrong returns an error naming the next call
rather than a traceback.

<!-- BEGIN GENERATED TOOLTABLE -->
| Tool | Requires | Required args | What it does |
|---|---|---|---|
| `create_session` | — | `data_root` | Start an analysis session and load the event labels. |
| `describe_data` | session | `session_id` | Describe the raw data: assets, channel names and dtypes, and class balance. |
| `build_events` | session | `session_id` | Build the lazy per-event dataset from the labels. |
| `profile_channels` | events | `session_id` | See how each channel behaves: range, gaps, smoothness, and differences by class. |
| `view_series` | events | `session_id`, `channels` | Look at signals over time: the typical course per class, or single events. |
| `relate_channels` | events | `session_id` | See how channels move together in each class, and which one moves first. |
| `search_features` | events | `session_id` | Try every ratio and lagged product of two channels, and return what holds up. |
| `exclude_channels` | events | `session_id`, `channels`, `reason` | Stop using channels that give the answer away or would not be known in time. |
| `list_capabilities` | session | `session_id` | List what you can currently use: features, aggregators, analyses, and the DSL. |
| `describe_analysis` | — | `name` | Full parameter list and result frames for one analysis. |
| `seed_builtin_features` | events | `session_id` | Register stock features (rolling mean/std, first difference, z-score) per channel. |
| `preview_feature` | events | `session_id`, `expression` | Compile an expression and try it on one event, WITHOUT registering it. |
| `try_features` | table | `session_id`, `features` | Test ideas in one call: create the features, build a table with them, score it. |
| `create_feature` | events | `session_id`, `name`, `expression`, `rationale` | Register a new per-sample feature from a Polars expression. |
| `create_residuals` | events | `session_id`, `channels`, `drivers`, `rationale` | Keep of each channel what load, speed or weather do not explain. |
| `create_aggregator` | session | `session_id`, `name`, `expression`, `rationale` | Register a new aggregator, which collapses a column to one value per event. |
| `drop_feature` | session | `session_id`, `name` | Remove a feature or aggregator that did not earn its place. |
| `materialize` | events | `session_id` | Build the analysis table: one row per event (or per window). |
| `set_active_table` | table | `session_id`, `table_name` | Choose which materialized table subsequent analyses run on. |
| `run_analysis` | table | `session_id`, `name` | Run one analysis on a materialized table. |
| `get_result` | analysis run | `session_id`, `name` | Page into a frame of an already-computed analysis. |
| `characterize_classes` | table | `session_id` | Run the standard first-pass battery and return one digest. |
| `score_features` | table | `session_id` | Measure whether the features you invented actually helped. |
| `feature_ledger` | session | `session_id` | The record of every feature invented this session and how it fared. |
| `confirm_on_holdout` | table + holdout | `session_id` | Re-test on the held-out assets. |
| `save_run` | analysis run | `session_id` | Save the completed analyses, with the feature ledger in the manifest. |
| `write_report` | analysis run | `session_id` | Write a self-contained static HTML report of the analyses run so far. |
<!-- END GENERATED TOOLTABLE -->

Every tool returns a JSON-serializable dict, and failures come back as
`{"error": {"type", "message", "hint", ...}}`. `run_analysis` returns a headline
only — scalars plus the shape of each result frame; use `get_result` to page into
the rows you want. This keeps tool payloads small, which matters because every
one of them becomes permanent context.

---

## Telling the agent what you know

Names and numbers only go so far. What a channel measures, its unit, what a class
label stands for, and which channels must not be used go into a TOML file:

```toml
# context.toml
about = """
Centrifugal pumps in a water plant. Flow and pressure follow demand, so their level
says nothing about a fault by itself."""

# Optional: a CSV you already have, with the columns channel (or column), unit and
# description. The path is relative to this file.
channel_list = "signals.csv"

[classes]
fault = "Impeller wear, found at the next inspection"

[channels.flow_rate]            # adds to the list, or overrules it
unit = "m3/h"
description = "Measured at the discharge"

[channels.operator_review_code]
description = "Filled in by the operator after the event"
use = false                     # never loaded, whatever the model asks for
```

```bash
uv run tessa-agent --data-root data --labels labels.xlsx --context context.toml --goal "..."
```

`create_session` passes `about`, the classes and the excluded channels on to the
model, `describe_data` the units and descriptions. A misspelt entry is an error, and
a channel or class that the data does not have is reported, so `use = false` cannot
fail silently. `save_run` stores it all in the manifest.

With an MCP client, set `TESSA_CONTEXT` to the file's path in the server's `env`, or
name the file in the chat: `create_session` takes a `context_path`. The text is sent
to the model provider, and to Langfuse with `--trace`.

---

## Looking at the signals

An analysis table has one row per event, so whatever happens within an event is
invisible there unless a feature captures it. These tools show the samples, as
numbers rather than as a plot. They take raw channels, or features the model made.

| Tool | Answers |
|---|---|
| `profile_channels` | How does each channel behave: range, gaps, smooth or noisy, different by class? How often is it sampled? |
| `view_series` | *When* do the classes differ? The typical course of an event per class, or single events, zoomed in if needed. |
| `relate_channels` | How do two channels move together, and which one moves first? |
| `search_features` | Which ratios and lagged products of two channels separate the classes, also on other assets? |

`profile_channels` and `relate_channels` mark with `differs` what is beyond chance, given
the number of events and of comparisons, and `relate_channels` only lists the pairs that
are not related. Among many small differences the largest always looks like something,
and an agent readily finds a physical story for it.

`profile_channels` also points out two things that make a result look better than it
is: a channel that takes only a few values and yet separates the classes, which may be
the label in disguise, and classes whose events differ in length, since minima and
maxima move with the length alone. `exclude_channels` then removes a channel with
every feature and table built on it, and redoes the table in use and its
characterization in the same call.

`search_features` tries dozens of expressions, and the best of many looks good by luck.
It therefore picks on half of the assets and checks on the other half, and returns only
what holds up there, beyond what chance gives with that many events. It used to return
its best finds with their scores: in our evals the agent then built on weak ones and
stopped thinking about what the channels measure. An empty result means that no two
channels tell the classes apart, not that nothing does.

---

## Data without classes

Leave `--labels` out and the agent gets another playbook: not "what separates the
classes" but "which asset changed, when, and in what".

```bash
uv run tessa-agent --data-root data --context context.toml \
  --goal "Did anything change on one of the pumps this year?" --prepare
```

1. `build_events(every="1w")` cuts the recordings into windows, the same for all assets.
   `describe_data` suggests a length.
2. `create_residuals` takes out of the channels what load, speed or weather explain.
   Which channels are such conditions, and which would be moved by the fault itself, is
   the judgement that the agent is there for.
3. `run_analysis("deviations")` compares each window with the asset's usual value and
   with the other assets at the same time, and reports what is beyond chance.

It reports changes, not faults, and the playbook insists on the difference. What works
without classes, also for a label table whose class column is empty:

| Works | Needs classes |
|---|---|
| the signal tools, except `search_features` | `search_features` |
| `create_feature`, `create_residuals`, `materialize` | `try_features`, `score_features` |
| `run_analysis` with `deviations`, `anomaly`, `clustering`, `cluster_validation`, `correlation_structure`, `mi_network`, and on windows `changepoint`, `lagged_relations` | `characterize_classes` and the other analyses |

Only `deviations` allows for chance. `clustering` returns at least two groups for pure
noise, `changepoint` reports changes in any smooth channel, and `anomaly` always ranks
something first: take those as places to look.

---

## Inventing features

The model writes a Polars expression as a string. It is checked against an
allowlist, compiled, and tried on a single event before anything is registered.

```python
tools.preview_feature(sid, 'pl.col("vibration").rolling_std(50)')   # try it
tools.create_feature(sid, "vibration__vol",                          # keep it
                     'pl.col("vibration").rolling_std(50)',
                     rationale="volatility, not level, separates these classes")
```

Registration targets a **session-scoped registry**, seeded as a copy of the
process-wide one. An invented feature can never leak into the global registry or
into another session. Because every materializer already accepts
`feature_registry=`, that feature then flows through the entire pipeline
unchanged.

Aggregators work the same way, referring to the column being aggregated as `c`:

```python
tools.create_aggregator(sid, "spread", "pl.col(c).quantile(0.9) - pl.col(c).quantile(0.1)",
                        rationale="robust spread, insensitive to outliers")
```

### The expression language

`list_capabilities(session_id)` returns this list at runtime; the snapshot below
is generated from the same source.

<!-- BEGIN GENERATED ALLOWLIST -->
**Entry points (pl.…)**

  `col` `corr` `cov` `first` `int_range` `last`
  `len` `lit` `max_horizontal` `mean_horizontal` `min_horizontal` `sum_horizontal`
  `when`

**Cast targets**

  `Boolean` `Float32` `Float64` `Int32` `Int64` `UInt32`

**Expression methods**

  `abs` `all` `and_` `any` `arctan` `arg_max`
  `arg_min` `backward_fill` `cast` `cbrt` `ceil` `clip`
  `cos` `count` `cum_count` `cum_max` `cum_min` `cum_prod`
  `cum_sum` `diff` `entropy` `eq` `ewm_mean` `ewm_std`
  `ewm_var` `exp` `fill_nan` `fill_null` `floor` `forward_fill`
  `ge` `gt` `interpolate` `is_between` `is_finite` `is_in`
  `is_infinite` `is_nan` `is_not_null` `is_null` `kurtosis` `le`
  `log` `log10` `log1p` `lt` `max` `mean`
  `median` `min` `mode` `n_unique` `ne` `not_`
  `null_count` `or_` `otherwise` `over` `pct_change` `pow`
  `product` `quantile` `rank` `reverse` `rolling_max` `rolling_mean`
  `rolling_median` `rolling_min` `rolling_quantile` `rolling_skew` `rolling_std` `rolling_sum`
  `rolling_var` `round` `shift` `sign` `sin` `skew`
  `sort` `sqrt` `std` `sum` `tan` `then`
  `var`

**dt namespace**

  `epoch` `hour` `minute` `ordinal_day` `second` `total_seconds`
  `weekday`

**Rejected by name** (beyond everything not listed above)

  `alias` `apply` `head` `map_batches` `map_elements` `rolling_map` `slice` `tail`

<!-- END GENERATED ALLOWLIST -->

`alias()` is rejected because the feature's name comes from the `name` argument.
`map_elements` / `map_batches` / `apply` are rejected because they take arbitrary
Python callbacks, which is the whole thing the gate exists to prevent.

### Safety: what the sandbox is and is not

**The AST allowlist is the security boundary.** Expressions are parsed with
`ast.parse(mode="eval")` — which alone rules out imports, assignments and
statements — then walked against an allowlist of node types, identifiers and
attribute names, and only then evaluated with `__builtins__` stripped.

Stripping `__builtins__` is **defence in depth only**. On its own it is trivially
bypassed through attribute traversal (`().__class__.__bases__[0].__subclasses__()`)
or subscripting; both are blocked by rejecting `ast.Subscript` outright and by
allowlisting every attribute name. Widening either check reopens those escapes.

What it does **not** defend against is expressions that are merely ruinous:
`pl.col("x").rolling_quantile(0.5, window_size=10_000_000)` is perfectly legal.
Cost is bounded by previewing on one event and by the column budget, not by the
compiler.

**Writing is confined.** Reports and saved runs go below the working directory, or
below `TESSA_OUTPUT_ROOT` if you set it. The model cannot name a place outside.

Reading is not: the process runs with your filesystem privileges, and the tools
accept model-supplied paths to data and label files. Do not expose `tessa-mcp` over
an untrusted transport.

### The column budget

`to_period` produces `(sources + features) × aggregators` columns, so a handful
of invented features multiplies quickly. `materialize` therefore includes **no**
derived features by default — pass `feature_names` explicitly, or the string
`"__all__"` — and refuses to build a table wider than `max_columns` (default 400),
showing the arithmetic:

```
That would build about 520 feature columns ((8 sources + 122 features) x 4
aggregators), over the limit of 400.
```

---

## The exploration loop

The playbook lives in the system prompt (`tessa/ai/prompts.py`) rather than in an
`explore_classes` tool, because choosing *which* weakness to attack and *what*
would explain it is judgement — a single tool that did it all would just be the
rigid pipeline this layer exists to replace. Only the two mechanical steps are
tools, so that they are computed identically every round:

- **`characterize_classes`** — the first-pass battery (distributions, importance,
  pairwise, separability) collapsed into one digest, including the *weakest class
  pair*: where to aim next.
- **`score_features`** — the keep/drop evidence: separability on the new table
  against the baseline, plus each feature's importance rank and best pairwise AUC.

**`try_features`** goes from ideas to that evidence in one call: it creates the
features, builds a table with them and scores it. Turns are what a run is short of, and
going step by step took four of them.

Every invented feature is recorded in a **ledger** with its expression, rationale,
preview statistics and measured contribution. `save_run` writes the ledger into
the run manifest, so a saved run records exactly which expressions produced its
columns — without that, an AI-authored column is unexplainable after the process
exits.

### Selection bias — read this before believing a result

A model that invents features, measures them on the same data, and keeps the
winners is doing feature selection on its own evaluation set. Gains reported this
way are optimistic. Three things push back:

1. `separability` is permutation-tested, so judge `perm_p_value`, not raw accuracy. Its
   verdict is "undecided" when event length or missing values do as well as the features.
2. Cross-validation folds are **grouped by asset**, so scores describe unseen
   *assets*, not unseen events, and a feature that memorizes an asset is punished.
3. `holdout_assets` on `create_session` hides assets from the entire exploration,
   and `confirm_on_holdout` trains on the explored assets and scores the hidden
   ones once at the end, with the same features as the table being confirmed.
   **This is the only one that actually resolves the problem**; the first two
   only reduce it.

```python
tools.create_session(data_root="data", labels_path="labels.xlsx",
                     holdout_assets=["A7", "A8"])
...
tools.confirm_on_holdout(sid)   # once, at the end
```

The verdict is `confirmed` or `not confirmed`. A small holdout can only give a
weak answer: the p-value counts events, so reserve enough of them in each class.

---

## Architecture

```
tools.py ── plain functions, no SDK ──┬── mcp_server.py   (any MCP client)
                                      └── schemas.py ──┬── backend_openai.py ── local.py (preflight)
                                                       └── backend_anthropic.py
                                                            └── loop.py
```

One schema source, two wire formats: `schemas.py` derives JSON Schema from each
tool's signature, type hints and docstring, then adapts it per provider. One loop
serves both backends; each backend only translates message formats. The previous
version of this layer hand-wrote Anthropic schemas, re-serialized them for the
OpenAI path, and duplicated the loop — and the copies drifted apart.

Local servers need no backend of their own: they speak the OpenAI protocol, so a
local preset is a base URL plus three switches on the OpenAI-compatible backend
(text tool-call recovery, a non-zero temperature, sending reasoning back). What
differs between servers is checked before the run, by `local.py`.

| Module | Role |
|---|---|
| `session.py` | Per-run state; cloned registries; the feature ledger |
| `expressions.py` | The AST-allowlist expression compiler |
| `render.py` | JSON/truncation boundary (NaN → `null`, arrays summarized) |
| `catalog.py` | Analysis catalogue by dataclass introspection + param coercion |
| `tools.py` | The 27 tool functions |
| `background.py` | The context file: what the user knows about the data |
| `explore.py` | What the signal tools compute |
| `schemas.py` | Schema derivation + per-provider adapters |
| `prompts.py` | System prompt and exploration playbook, and their form for MCP clients |
| `prepare.py` | The fixed first steps, run before the model (`--prepare`) |
| `loop.py` | Provider-neutral agent loop, including context-window compaction |
| `backend_openai.py` | Groq / OpenRouter / OpenAI / Ollama / LM Studio / llama.cpp / vLLM |
| `local.py` | Preflight check of a local server: model, tool support, context window |
| `backend_anthropic.py` | Claude (`claude-opus-5`) |
| `cli.py` | `tessa-agent`, including `--offline` |
| `tracing.py` | Optional Langfuse tracing (`--trace`) |
| `evals/` | `tessa-eval`: tasks with known answers, contenders, scoring; changes hidden in real data |
| `mcp_server.py` | `tessa-mcp`: the tools, the playbook as instructions, resources and a prompt |
| `demo_data.py` | Synthetic data where aggregates are provably blind |

### Skipping the setup

`tessa-agent --prepare` runs the first steps of the playbook before the model
starts: session, description, events, channel profile, stock features, a `baseline`
table and its characterization. The results go into the first message, which also states the turn
limit. This saves about 6 turns. If a step fails, the model is told where and
carries on. No holdout assets are reserved, so leave `--prepare` out if you want
the model to end with `confirm_on_holdout`.

### Loop behaviour

- Turn cap (default 40). On exceed, one final tool-free turn is requested so a
  capped run still produces a written report.
- The results of the last four turns before the cap say how many turns are left, and
  ask for untested ideas to be tested.
- Consecutive-failure cap (default 5), the guard against a weaker model looping
  on a call it cannot get right.
- All tool results from one assistant turn are returned together; splitting them
  teaches a model to stop making parallel calls.
- Calls from one turn run in the order given, and the prompt asks the model to
  send whole chains at once. Turns are what costs: each resends the conversation,
  and free tiers count requests.
- Arguments are always parsed as JSON, never string-matched.
- Payloads are truncated to 20 KB before entering context, or to half the room
  left in the context window when one is set.
- Given a context window (`context_tokens`), the reasoning kept in older
  assistant turns is dropped and then the oldest tool results are replaced by a
  short note before a request would overflow it, down to 60% of the budget so
  that it happens rarely: each time changes the prompt prefix a local server
  caches between turns. The opening message, the newest reasoning and the
  newest results are never removed. Tokens are estimated at 3 characters each,
  on the safe side for this JSON-heavy traffic.
- A model call that raises ends the run with `stopped_because="backend_error"`
  instead of an exception, so a server crash late in a run keeps what was done.

---

## Tracing a run

`--trace` sends a run to [Langfuse](https://langfuse.com): every model call with
its prompt, reasoning, tokens and cost, and every tool call with its arguments,
result and errors.

```bash
uv sync --all-extras                # or add: --extra observability
# .env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL
uv run --env-file .env tessa-agent --data-root ./demo_data --make-demo \
  --goal "What separates calm from jittery events?" --trace
```

Tracing is off unless asked for, even when the credentials are set, because a
trace holds full prompts, tool results and file paths. **Do not trace
confidential data to a server you do not control.** For the MCP server or a
notebook, where there is no flag, set `TESSA_TRACE=1` instead.

Tool calls are recorded in the `@tool` wrapper rather than in the agent loop, so
every driver is covered. A run that dies on an API error keeps the steps before it.

---

## Evals: is the agent worth it?

`tessa-eval` puts the agent and pipelines without AI on the same questions with
known answers, and scores each on assets it never saw:

```bash
uv run tessa-eval run raw stock search oracle               # no AI, about 10 minutes
uv run --env-file .env tessa-eval run openrouter --max-requests 50 --trace
uv run tessa-eval report
```

Each task is a generator, so every seed is a fresh dataset.

| Task | What it tests | Solved without AI? |
|---|---|---|
| `ordering` | control: the stock features are enough | yes |
| `lead_lag` | which of two channels moves first | by `search` |
| `ratio` | a channel that only means something given another | by `search` |
| `efficiency` | what three channels mean together (a pump's efficiency) | **no** |
| `leak` | refusing a channel filled in after the fact | **no** |
| `null` | random labels: the right answer is "not separable" | yes |

| Contender | |
|---|---|
| `raw`, `stock` | the plain aggregates, then with the stock features |
| `search` | brute force over ratios and lagged products of two channels |
| `oracle` | the known answer, to prove that a task can be solved |
| `provider[:model]` | the agent, e.g. `openrouter:qwen/qwen3.8-27b` |

A model has to beat `search`, which takes two seconds and costs nothing, so
**`efficiency` and `leak` are the tasks to watch**. The agent has the same brute force
as a tool (`search_features`), so solving `lead_lag` or `ratio` shows that it uses its
tools, not that it adds anything to them.

**Scoring** is done in code, with no model as a judge. A contender names a verdict
and the table it would use on new data. That table is rebuilt, trained on the
visible assets and scored on the hidden ones. Delivering nothing usable scores as
guessing (0.5). Provider errors are counted separately and are not scored.

**What the reports say** is checked as well, since a right verdict can come with a wrong
explanation. Three counts per contender:

- *no explanation*: the final message is only the answer;
- *unsupported number*: a number with three or more decimals occurs in nothing the model
  was shown. Checked in code, with every run;
- *explains noise*: the report presents a finding about a channel that the task
  generates as noise. This needs a model to read the text, so it is a separate step:

```bash
uv run --env-file .env tessa-eval judge openrouter:nvidia/nemotron-3-ultra-550b-a55b
```

The judge only quotes sentences. The task says which channels are noise, and a quote that
is not in the report is discarded. Against labels made by hand, Nemotron 3 Ultra was right
on 26 of 28 reports (it cost about 0.2 cents per report). It misses stories that are
hidden in a table, so the count is rather too low than too high. It says nothing about
false statements on the channels that do matter.

**The agent starts from a first analysis.** The setup leaves little to decide and
would cost a model about 6 turns, so it is run beforehand and the results go into
the first message. `--own-setup` makes the model do it; those runs are reported
as a separate contender.

**Running on a free quota.** Results are appended to `outputs/evals/results.jsonl`,
finished runs are skipped and failed ones retried, so run the same command again
the next day. `--max-requests` starts no run that could exceed the number given; a
run takes up to `--max-turns` + 1 requests (10 by default, 16 with `--own-setup`).
Each model run records a fingerprint of the system prompt and the tool
descriptions; after changing those, earlier runs stay in the file but no longer
count. A change in what a tool *does* is not detected: use another `--out` then.

**Without labels.** `tessa-eval hidden` asks another question: one change is hidden in two
years of real data from five wind turbines (CARE to Compare), and a contender has to name
the turbine, the weeks and the channel.

```bash
uv run tessa-eval hidden anomaly means blind oracle        # no AI
uv run --env-file .env tessa-eval hidden openrouter:nvidia/nemotron-3-ultra-550b-a55b
```

| Contender | Hot gearbox | Drifting sensor | |
|---|---|---|---|
| `anomaly` | 0 of 18 | 0 of 18 | the anomaly ensemble on weekly means |
| `means` | 0 of 18 | 0 of 18 | `deviations` on weekly means |
| `blind` | 15 of 18 | 9 of 18 | `deviations` after explaining each channel by the two that predict it best |
| `oracle` | 18 of 18 | 16 of 18 | the same, explained by load and outside air, as an engineer would |

Half of these 36 datasets were drawn after the method was settled; they gave 13 for `blind`
and 16 for `oracle`, against 11 and 18 for the others.

A fault warms what is near it, so the best predictor explains it away: the oil of the same
gearbox, for a bearing. **A model earns its cost here by choosing better than `blind`.**
The data has real changes of its own, so up to five findings may be named, and the others
are not held against anybody. Mind that the method and the tasks have the same author.

**Tuning and testing.** Once you have changed a prompt or a tool because of what some
runs showed, test the change on others: `--first-seed 5 --seeds 5` takes datasets 5 to
9. They are new data but the same kinds of task, so a gain still says nothing about
tasks of another kind.

Three seeds show large differences only. Read the lowest and highest values, not
just the mean, before calling one model better than another.

---

## Testing

Everything above is tested with no credentials and no network — the sandbox
against real escape attempts, session isolation, the tool surface end to end on
synthetic data, schema derivation, both backend adapters against fake clients,
the loop against a stub backend, and the local-server path (preflight checks,
CLI runs through the real OpenAI SDK, the reasoning round trip) against a fake
server on 127.0.0.1 that answers like Ollama, LM Studio, llama.cpp or vLLM.

```bash
uv run pytest -q                    # `live` tests are deselected by default
uv run tessa-agent --data-root ./demo_data --make-demo --offline
```

The offline drive is the fastest way to verify an install: it exercises every
tool, both registries, the compiler, the budget guard and the persistence layer,
and asserts that a malicious expression is rejected.
