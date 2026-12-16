# Changelog

## Unreleased

**When upgrading:** results change for tables with missing values, and `separability` is
stricter: some earlier "separable" verdicts become "not separable" or "undecided".

### Added
- **Missing values are treated as each analysis needs, and every result says how.**
  Dropping each row with a gap left nothing on a fleet whose machines have different
  sensors. Now forests keep gaps, tests of one feature use the rows that have it, and
  analyses that need complete rows take the largest complete table when dropping rows would
  cost more than 20%. `missing_values` says what was done, `assets_left_out` which machines
  were lost. `NullPolicy` takes `"auto"` (the new default), `"keep"` and `"largest_block"`
  as well, and can be given for one analysis: `run.run("anomaly",
  null_policy="impute_median")`. The agent can choose it too.
- **`separability` can answer "undecided"**, with the reason under `why`: too few assets, or
  a shortcut (event length, missing values) that does about as well as the features. On ten
  kinds of oil well events it said "separable", when the length alone scored the same.
- `deviations` says when its findings are not to be trusted (`reliable`, `note`): when the
  typical asset is unusual in more than 10% of its windows, or most windows had no other
  assets to compare with.
- `run_analysis` passes on what tessa warns about. It went to the server's stderr.
- **Exploring data without labels.**
  - `Dataset.windows("1w")` cuts every recording into windows; the agent does the same
    with `build_events(every="1w")`.
  - `make_residual` takes out of a channel what load, speed or weather explain, fitted per
    asset and without looking at labels. The agent's tool is `create_residuals`.
  - `deviations` finds which asset changed, when and in what, beyond chance, by comparing
    it with its own usual values and with the other assets at the same time.
  - `tessa-agent` without `--labels` follows its own playbook, and `--prepare` works.
  - `tessa-eval hidden` hides a change in real wind-turbine data and asks for the turbine,
    the weeks and the channel.
- Tables know what their rows are (`AnalysisContext.rows`) and analyses say what they need
  (`needs_rows`). Those that follow channels over time are skipped on scattered events,
  and a skipped analysis says why.
- **You can tell the agent what you know about the data.** `tessa-agent --context
  FILE` reads a TOML file with a description, units, what channels and classes mean
  (or an existing channel list as CSV), and channels that must not be used. Those are
  never loaded. For MCP clients, set `TESSA_CONTEXT`.
- **The agent can look at the signals**, not only at one row per event:
  `profile_channels`, `view_series`, `relate_channels` and `search_features`, which
  tries every ratio and lagged product of two channels and returns those that hold up
  on other assets. `--prepare` includes the profile.
- `try_features` creates features, builds a table with them and scores it in one call.
- `exclude_channels` removes a channel that gives the answer away, with every feature
  and table built on it, and redoes the table in use.
- The agent is told how many turns are left when it nears the cap.
- `tessa-eval` checks what the reports say: numbers that occur in nothing the model was
  shown and, with `tessa-eval judge MODEL`, explanations of channels that are noise.
- `tessa-eval run --first-seed N`, to test on other datasets than those used for tuning.
- **`tessa-mcp` gives MCP clients the playbook.** It reached `tessa-agent` only, so a model
  driving the tools from Claude Desktop or Claude Code never saw the honesty requirements.
  The server's instructions now carry those and the operating rules, in under 4,096
  characters; the full playbooks are the resources `tessa://playbook/labelled` and
  `tessa://playbook/unlabelled`; and the prompt `explore` starts an exploration as
  `tessa-agent --goal` does. The system prompt of `tessa-agent` is unchanged.

### Fixed
- **`tessa-mcp` lists the tools as `tessa-agent` sends them.** It took the raw docstrings
  as descriptions and built argument schemas of its own, which left each argument's
  description inside that text, so `tessa-eval` measured another tool surface than MCP
  clients get. The
  descriptions and argument schemas now come from `tessa.ai.schemas` for both.
- **`separability` no longer calls noise separable when class and asset go together.** With
  one class per asset it did in 29% of simulated datasets, as events of one asset are alike.
  Labels now move between assets as a set, and it is 4%. `holdout_test` does the same.
- `correlation_structure` no longer reports 0 for features that have no rows in common, and
  an empty table is an error that says what emptied it, not "needs at least 2 classes".
- `anomaly(baseline_filter=...)` works on a table with missing values.
- **Large fleets.** `deviations` compared every asset with every other one; it now takes
  0.6 s for 3,000 assets. `separability` caps the rows per tree on tables with more than
  4,000 rows, and tool answers and the `deviations` chart no longer list every asset.
- **`separability` no longer calls random labels separable on a table of windows.** It
  shuffled labels row by row, although windows of one event are alike. With 24 windows
  per event and random labels, 25 of 40 datasets came out "separable"; it is 2 of 40
  now that labels are shuffled one per event. Tables with one row per event give the
  same results as before.
- The analyses whose p-values or intervals count rows (`distributions`, `pairwise`,
  `cluster_validation`, `importance_stability`) warn on a table with several rows per
  event, and the agent is told.
- **`lagged_relations` no longer mistakes a difference between assets for a relation.**
  All rows were correlated as one series, so two independent channels that both run
  higher on one asset scored 0.998. Rows are now paired within an event (or asset), with
  its own level taken off, and only over lags below a third of its length.
- **`lagged_relations` names the right channel as `leading`.** It kept the order of the
  pair, with a negative `best_lag` when the other one led, and the figure ignored the
  sign. `best_lag` is now never negative, so the reference can be under `following`.
- `clustering` and `cluster_validation` run without labels, as the README said. They
  were skipped.
- `changepoint` and `lagged_relations` use `Config.asset_col` and leave out numeric
  label columns. With another asset column, `changepoint` ran all assets together as
  one series. They warn about a table without timestamps, and `changepoint` counts the
  series that were too short to examine.
- `Run.run_all()` works on labelled data: it failed because `pu_learning` has no
  default for the positive class, and now leaves it out unless given one.
- `figures_for_run` draws the charts of raw results too; it returned none.
- Agent tools:
  - The agent was told to build a `per_sample` table for `changepoint` and
    `lagged_relations`, which `materialize` refuses. It is now told to use windows, and
    running them on one row per event is an error instead of "no change found".
  - A session without labels no longer promises analyses it cannot run, and says what to
    pass instead. A label table with an empty class column now works, and tools that
    compare classes say so when there are none.
  - Events without a class next to labelled ones no longer break `profile_channels`.
  - `build_events` counts events per asset correctly for names with an underscore.
  - `materialize` no longer counts timestamps and label columns as features.
  - `create_feature` refuses the name of a channel or label column, which the feature
    silently replaced.

### Changed
- **The `ai` extra needs `mcp` 1.22 or later** (was 1.2). Earlier releases import a
  private name that pydantic 2.14 removed, and do not rule that pydantic out, so a fresh
  install could pair them and fail when the server starts.
- Tables carry `event_start` and `event_end` next to `event_id` and `asset_id`.
- `separability` averages the accuracy over 10 ways of splitting the assets into folds
  (`n_repeats`) and reports the lowest and highest. One split could be 5 points off.
  `permutation_null` is now `between_assets`, `within_asset` or `events` (was `global`).
- Model runs of `tessa-eval` made before this version no longer count, since the
  prompt and the tools changed.
- The fixed prompt is about 8k tokens, measured with the tokenizers of three open
  models. The estimate for local servers was too high for this part, and now fits it.

## 0.4.0 — 2026-12-12

**When upgrading:**
- Results can shift slightly for tables with derived features. They used to depend
  on the process; they are reproducible from this version on.
- In the agent tools, `confirm_on_holdout` reports under `holdout` (was
  `separability`), and files can only be written below the working directory unless
  `TESSA_OUTPUT_ROOT` is set.
- `--provider groq`, `openrouter` and `local` have new default models. OpenRouter's
  is free, and its provider logs what it is sent.

### Fixed
- **Results are reproducible again when a table has derived features.** Features
  were materialized in the order of a Python set, which changes from one process to
  the next. The table's column order changed with it, and so did every random
  forest despite a fixed `random_state`: the same analysis gave a cross-validated
  accuracy of 0.5625 in one run and 0.575 in the next. Features now keep the order
  in which they were registered or requested.
- **`characterize_classes` no longer misreads its own evidence.** It told the agent
  that no single feature separates the weakest pair, and to invent more, even when
  one separated it perfectly.
- `score_features` reports an analysis that failed under `skipped`, like
  `characterize_classes`, instead of returning an empty result without a reason.
- **A feature expression can no longer hang the process with constants.** Python
  computed `9**9**9` or `"a" * 10**10` while building the expression, before the
  preview or any budget applied. Such constants are now rejected.
- **The `materialize` tool keeps requested features when `sources` is given.**
  With both `sources` and `feature_names`, the features were left out of the
  table without a warning while the ledger listed them as included, so an agent
  could conclude that its feature did not help.
- **`confirm_on_holdout` now tests whether the finding carries over.** It
  cross-validated *within* the held-out assets, refitting on them, so it could
  pass even when the classes looked the opposite way round there. It also used
  every registered feature instead of the chosen table's. It now trains on the
  explored assets, rebuilds that table's exact columns for the held-out ones and
  scores them once. The result is under `holdout` (was `separability`), with a
  `confirmed` / `not confirmed` verdict. Also available as
  `tessa.analysis.holdout_test`.
- **Agent tools accept a list sent as text.** Open-weight models often send
  `'["a", "b"]'` or `'a'` where a tool takes a list. `materialize` and others
  read that one character at a time and reported unknown features such as `'['`,
  costing the model several turns. Every list parameter now reads all three forms.
- **Numeric label-sheet columns no longer leak into the features.** Label
  columns were told apart from signals by dtype, so a numeric extra column of
  the label table (a severity score, an operator confidence, an integer
  work-order ID) was aggregated like a sensor (`severity__mean`, ...) and fed
  to the analyses. Being constant per event and often correlated with the
  class, it could make `SeparabilityTest` / `FeatureImportance` look better
  than the sensor data justifies. Label columns are now identified by where
  they came from:
  - `build()` / `Dataset.events()` return an `EventFrames`, a
    `{event_id: LazyFrame}` dict whose `label_cols` lists the columns
    attached from the label table (`event_id`, `asset_id`, the class and
    every extra column). `EventFrames.subset(ids)` keeps it; a plain dict
    comprehension does not. `Event.label_cols` gives the same per event.
  - `to_period`, `to_windowed` and `materialize` read `label_cols` from an
    `EventFrames` input, or take it explicitly as a new `label_cols`
    argument (for frames built by hand). Those columns are excluded from
    automatic source selection and carried through as first-value label
    columns, keeping their dtype. The dtype heuristic (non-numeric columns
    are labels) still applies on top, so plain dicts keep working as before.
  - `Run(..., label_cols=...)` / `AnalysisContext.label_cols`: columns kept in
    the table for filtering and stratifying but never used as features by
    `prepare_xy`. Pass `label_cols=events.label_cols`; without it a numeric
    label column carried through by `to_period` is still read as a feature.
    `Stratified` passes it on to each stratum.
  - The AI tools pass the session's label columns to `materialize`, to
    `seed_builtin_features` source selection and to every `Run` they build.
- The analysis template no longer casts the extra label columns to strings; it
  passes `label_cols=events.label_cols` to `Run` instead.
- **Per-sample features on multi-rate stores.** Sources are outer-joined on the
  timestamp, so a 5-minute signal next to a 1-minute one is null on 4 of every 5
  rows. `make_first_difference`, `make_rolling_mean`, `make_rolling_std`,
  `make_zscore` and `make_constant_counter` evaluated row by row, so their output
  (and every period aggregate of it) was null for every event. They now run on
  the non-null samples of their source column (a window partitioned by the null
  mask, exposed as `tessa.features.builtins.on_own_samples`) and stay null on
  the rows the source was not sampled at. `diff1` is the step between the
  signal's own consecutive samples, and `window` counts the signal's own samples:
  `make_rolling_std("pressure", 10)` spans 50 minutes at a 5-minute rate.
  Columns without nulls give the same values as before. A genuine gap inside a
  single source is now skipped, not propagated through the window; for the
  constant counter a gap neither breaks nor extends a run, and gap rows get a
  null counter instead of 0.
- **`prepare_xy` never empties the table because of one empty feature.** Under
  every `NullPolicy`, feature columns that are null on every row are dropped
  first, with a `UserWarning` naming them, and listed in
  `PreparationReport.dropped_features`. Before, a single all-null column made the
  default `drop_rows` policy discard every event.
- **Memory no longer grows with the number of events.** `to_period`, windowed
  `materialize` and the `check="rows"` availability scan handed every event's
  query to one `pl.collect_all`, which let polars hold many events' per-sample
  frames at once: on a benchmark of 600 events (12 h at 1 Hz, 16 signals, 48
  derived features) peak memory reached 3.6 GB and kept rising with each event
  added. Events are now collected in batches (`tessa.features.batching`), with
  identical results: the same benchmark peaks at 1.1 GB with 150 events and
  1.2 GB with 600, in about the same time.
- `FeatureImportance`: a constant feature got an infinite Kruskal-Wallis
  statistic (scipy divides by a zero tie correction), ranking it first on that
  test and lifting its composite score. Constant features now get NaN, like the
  ANOVA, and rank last; the warnings sklearn and scipy raise for them are
  silenced.
- The importance figure's signal legend sits outside the axes, so it no longer
  covers bars when every composite score is high.

### Added
- **`tessa-agent --prepare`** runs the setup and a first analysis before the model
  starts and tells it the turn limit, which saves about 6 turns. `tessa-eval` does
  this by default (`--own-setup` turns it off), so a run takes 9 turns, not 15.
- **`tessa-eval`: does the agent beat pipelines without AI?** Six synthetic tasks
  with known answers, scored in code on hidden assets; four contenders that need no
  model (raw aggregates, stock features, a brute-force feature search, the known
  answer) and any model the agent can run on. Runs resume, so a free daily quota
  is enough. See "Evals" in `AI_INTEGRATION.md`.
- **Langfuse tracing of agent runs: `tessa-agent --trace`** (new `observability`
  extra). Records each model call with its prompt, reasoning, tokens and cost, and
  each tool call with its arguments, result and errors. Off by default, even with
  credentials set; `TESSA_TRACE=1` turns it on for the MCP server and notebooks.
- **Real example data: `tessa.examples.fetch_wind_farm_a`.** Downloads Wind
  Farm A of the CARE to Compare wind-turbine benchmark (5 turbines, 10-minute
  SCADA data, 22 labelled fault run-ups and normal periods; CC BY-SA 4.0) from
  Zenodo, about 160 MB read out of the 5.5 GB archive with HTTP range requests,
  and writes it as a tessa store: monthly parquet files per turbine, an Excel
  label sheet, and `signals.csv` describing every column. The per-event CSVs of
  a turbine are merged into one timeline (refused if their overlaps disagree),
  two datasets stamped one day late are realigned, and sensor columns get
  readable names. `archive=` reads a local copy of the zip instead. The
  synthetic generator moved to `tessa.examples.synthetic`;
  `from tessa.examples import make_example_dataset` still works.
- **Memory controls.** `Config.events_per_batch` (default: the polars thread
  pool size) caps how many events are read and reduced at once, and
  `Config.memory_budget` (default `"auto"`, half the physical memory; bytes or
  `"8GB"`; `None` for no cap) caps a batch's estimated working set. Events are
  sized from file names and parquet footers before anything is read (rows in
  the window x columns reduced x 32 bytes); an event above the budget on its own
  runs alone, with a warning. `tessa.features.batching` exposes the sizing
  (`estimate_event_rows`, `estimate_event_bytes`) and planning
  (`plan_batches`, `collect_batched`) helpers.
- `EventFrames.windows`: each event's `(asset_id, start, end)`, recorded by
  `build()` / `Dataset.events()` and kept by `subset()`.
- `asset_loader` (`merge="asof"`): the joined sources are pre-filtered to the
  rows an anchor timestamp in the window can match (window widened by
  `asof_tolerance` on the matching side), so they are no longer read and sorted
  whole for every event. Results are unchanged; the step is logged as
  `prefilter` in the provenance.
- **Local models for the agent loop.** `tessa-agent --provider ollama`,
  `lmstudio`, `llamacpp` or `vllm` drives the tools with a model on your own
  machine: no API key, and no data leaves it. Setup instructions for each server
  are in AI_INTEGRATION.md, "Running with a local model".
  - `tessa.ai.local.probe` checks the server before the first turn: that it
    answers, that it has the model (naming the command to get it), that the
    model can call tools (Ollama), and that the context window can hold the
    system prompt and tool definitions (about 8k tokens). Ollama's default
    window below 24 GiB of VRAM is 4k, so the most common setup is refused with
    the fix instead of running in a window that cannot work. It also reads the
    window for the loop, and warns about CPU offload and Ollama cloud models.
    `--skip-check` turns it off.
  - `run_loop(context_tokens=...)` / `--context-length` keeps the conversation
    inside a bounded window: the oldest tool results are replaced by a note
    telling the model to call the tool again, and each result is capped at
    half the room left. Both backends implement the `result_slots` hook
    this needs.
  - The OpenAI-compatible backend can recover tool calls a server left in the
    message text (`<tool_call>` blocks, bare JSON), with a warning; local
    presets turn this on.
  - New CLI options: `--context-length`, `--max-tokens`, `--temperature`,
    `--timeout`, `--skip-check`.
  - `TESSA_LIVE_LOCAL=<server>` runs the opt-in live test against a local server.
  - A reasoning model's reasoning is sent back with its turn on local servers,
    under the field name the server used (`reasoning` for Ollama and vLLM,
    `reasoning_content` for llama.cpp), as Qwen3 and gpt-oss expect during a
    chain of tool calls. Context compaction drops older turns' reasoning
    before it elides any tool result (`reasoning_slots` backend hook).
    `--no-reasoning-echo` turns it off; `-v` prints the reasoning.
  - LM Studio's context window is read from its `/api/v1/models` REST API
    (LM Studio 0.4+), including instances loaded under a custom
    `--identifier`, with `/api/v0` as the fallback for older versions. The
    check warns about a model LM Studio marks as not trained for tool use, the
    `lmstudio` preset sends `LM_API_TOKEN` when it is set, and LM Studio's
    `[TOOL_REQUEST]...[END_TOOL_REQUEST]` call format is recovered from text.
  - The Qwen3-Coder XML call format (`<function=name><parameter=key>value
    </parameter></function>`, also used by Qwen3.5 and Qwen3.6) is recovered
    from text, with parameter values typed by the tool's schema.
  - The `llamacpp` preset expects port 9931, llama-server's current default
    (it assumed 8080, the default of older builds, so a server started
    without `--port` was reported as not running).
- A model call that raises now ends `run_loop` with
  `stopped_because="backend_error"` and the message in `AgentResult.error`,
  keeping the turns already done; `tessa-agent` exits with code 1.
- `tessa.dataset.builder.build` and `Dataset.events` accept the loader's
  `merge`, `on_duplicate`, `source_order`, `asof_strategy` and `asof_tolerance`
  options (keyword-only, same defaults as `asset_loader.load_event`), e.g.
  `ds.events(labels, merge="asof", source_order=["sensor"], asof_tolerance="5m")`
  to put slower sources onto the fast grid.

### Changed
- `SeparabilityTest` takes about 20% less time and `FeatureImportance` about half,
  with identical results: the forest no longer competes for the cores with the
  permutations that run it.
- **The agent's tools only write below the working directory.** `write_report` and
  `save_run` took any path, so a model could overwrite an unrelated file. An
  `output_dir` elsewhere now needs the `TESSA_OUTPUT_ROOT` environment variable,
  and a report's name must end in `.html`.
- The agent's prompt asks for several tool calls per turn, and says that they run
  in order. It used to ask for one at a time, against what the loop is built for.
  How far a model follows this varies: `gpt-oss-120b` still sends one.
- **New default agent models.** Groq no longer serves `llama-3.3-70b-versatile`,
  so `--provider groq` failed; it now uses `openai/gpt-oss-120b`. OpenRouter's
  default is the free `nvidia/nemotron-3-ultra-550b-a55b:free` instead of a paid
  model. NVIDIA logs what that model is sent: pass `--model` for private data.
- `--provider local` is now an alias of `ollama`: its default model is
  `qwen3:14b` (was `qwen2.5:14b`), and like every local preset it samples at
  temperature 0.6 (was 0), allows 30 minutes per model call and does not retry.
  Greedy decoding sends small models into repetition loops, and Ollama's OpenAI
  endpoint uses 1.0 when no temperature is sent.
- The template notebook no longer drops all-null feature columns by hand nor
  switches to `NullPolicy("drop_features")`; with the fixes above the defaults
  keep every event of the example data.
- **The analysis template runs on real data.** `notebooks/01_tp_vs_fp.ipynb` is
  now `notebooks/01_anomaly_vs_normal.ipynb`: fault run-ups vs normal operation
  on CARE to Compare Wind Farm A. Beyond the first verdict it shows the checks
  that keep one honest: a column that leaks the label (`status_type_id`, derived
  from the fault logbook), a seasonal confounder (ambient temperature alone
  separates the classes almost as well as every signal), and a corrected
  representation (component temperatures relative to ambient, via `@feature`),
  after which the classes are no longer separable. Its settings cell gains
  `NOT_SIGNALS`, `EVENTS_PER_BATCH` and `MEMORY_BUDGET`.

## 0.3.0 — 2026-09-29

### Added
- **Figures that lead with the finding.** Each analysis's plots now open with
  the answer it exists to give, and titles state that answer when the numbers
  support one ("5 of 6 class pairs separable; not FN–TN", "96% of errors are
  FN ↔ TN"):
  - `pairwise`: a class-pair separability matrix. Each cell is the best
    single-feature AUC among features surviving BH-FDR, with the count of such
    features; a pair where none survives sits at chance, because the best raw
    AUC over many noise features is inflated by selection. It is backed by a new
    `pair_summary` frame (`analysis.pairwise.summarize_pairs`), computed before
    any `top_n` cut. The volcano / AUC-CI drill-down now shows the hardest pair
    that still separates.
  - `distributions`: small multiples of the top features' per-class quantiles
    (median, IQR, 5–95%), with each source signal's best feature included,
    drawn from `per_feature_class`.
  - `classifier` / `cv_classifier`: confusion matrices as row percentages,
    titled with the accuracy and the class pair holding most errors.
    `cv_classifier` adds a pooled out-of-fold confusion matrix and, for binary
    targets, a calibration curve; it now returns `y_true`, row-aligned with
    `oof_pred` / `oof_proba`.
  - `cluster_validation`: the ARI permutation null. The analysis now returns
    `ari_null` / `v_measure_null`.
  - `headline_metrics`: a "Separable pairs" KPI.
- **One visual system for every plot** (`io/stat_plots.py`): `theme()`, a
  colour-blind-safe categorical order, `class_colors` (a class keeps its colour
  in every figure of a run), `signal_colors`, a single-hue `SEQUENTIAL` ramp and
  a red↔blue `DIVERGING` ramp. New plots `pair_separability_matrix`,
  `confusion_matrix_plot`, `class_quantile_panel` and `embedding_scatter`, and
  helpers `pair_separability_headline`, `dominant_confusion`,
  `confusion_headline` and `metric_chance_level`.
- `demo.py` writes `demo_outputs/overview.png`, the demo's conclusion on one
  page (raw events per class, the pair matrix, the out-of-fold confusion
  matrix), plus every curated figure under `demo_outputs/figures/`, from the
  same factory as the report and dashboard.
- **`asset_loader` 0.2.0 — merge strategies, duplicate columns, provenance.**
  `load_event` / `load_asset` gained three options, all defaulting to the
  previous behaviour:
  - `merge=` chooses how sources covering the same period are combined —
    `"outer"` (the old hard-coded full outer join), `"left"` and `"inner"`
    joins, `"vertical"` row stacking, or `"asof"` (with `asof_strategy` /
    `asof_tolerance`) to carry a slow source onto a fast source's grid.
    `source_order=` sets the anchor of a `left`/`asof` merge, the priority
    used for duplicates, and the output column order.
  - `on_duplicate=` handles a column name shared by several sources
    instead of always raising: `"rename"` suffixes each copy with its
    source, `"coalesce"` folds them into one column by priority, and
    `"first"` / `"last"` keep a single source's copy. `"error"` remains
    the default.
  - `with_metadata=True` returns a `LoadResult` (a `(frame, metadata)`
    NamedTuple) whose dict records the files read per source, their
    periods and columns, the merge and duplicate resolution applied, the
    resulting schema, and an ordered `operations` log of every step.
- **AI layer restored and rebuilt** (`src/tessa/ai/`, `[ai]` / `[ai-anthropic]`
  extras, `tessa-agent` and `tessa-mcp` entry points). The layer stripped in
  0.2.0 (see its *Removed* section) is back, rewritten against the current
  architecture rather than reverted: it targets `tessa` rather than
  `ml_analysis`, reaches all 16 registered analyses through `Run.run`'s generic
  dispatcher instead of the 4 the old tools exposed, and drives the `Run` /
  `AnalysisResult` / `ResultStore` layer that did not exist before.
- **The AI can author its own features.** `create_feature` / `create_aggregator`
  accept a Polars expression as a string, validated by an AST allowlist and
  compiled into an ordinary `FeatureSpec`. Registration targets a session-scoped
  registry cloned from the process-wide one, injected through the
  `feature_registry=` parameter the materializers already accepted — so an
  invented feature flows through the whole pipeline, and can never leak into the
  global registry or another session.
- `preview_feature` compiles and tries an expression on one event without
  registering it, so a broken expression never enters the registry.
- A **feature ledger** records every invented feature with its expression,
  rationale, preview statistics and measured contribution, and `save_run` writes
  it into the run manifest — a saved run explains its own columns.
- `holdout_assets` / `confirm_on_holdout` reserve assets that the exploration
  never sees, the only real answer to selecting features on the data you then
  measure on.
- A **column budget** on `materialize`, because derived features multiply by
  aggregators; and `feature_names` now defaults to *none* rather than *all*, with
  `"__all__"` as the explicit opt-in.
- `tessa-agent --offline` drives the whole tool surface with no model and no
  credential — the fastest way to verify an install.
- `tessa.ai.demo_data.generate` builds a synthetic dataset whose two classes
  share every marginal statistic by construction, so period aggregates provably
  cannot separate them and a derived feature can.

- **Label/data availability** (`tessa.dataset.availability`). Label sheets name
  assets that were never exported and periods outside the export, and `build`
  raised on the first such event. `data_availability(labels, cfg)` annotates
  every label row with the files overlapping its window, their sources, the
  fraction of the window they cover, and why an event cannot be loaded;
  `filter_available(labels, cfg, min_coverage=...)` keeps the loadable rows and
  warns with the count dropped per reason. Both decide from file names by
  default; `check="rows"` also scans the timestamp column, catching gaps inside
  files. `Dataset.availability()` / `Dataset.available()` wrap them.
- **`asset_loader.file_catalog(root, assets=None)`**: every parquet file the
  loader can see, as a frame of `asset_id, source, path, start, end` parsed from
  file names, without reading file contents.
- **Analysis-project template** (`templates/analysis-project/`): a uv project
  that pins tessa to a release tag, a `.gitignore` keeping data and outputs out
  of git, and `notebooks/01_tp_vs_fp.ipynb`, which takes an Excel label sheet
  and a parquet store to a separability verdict, feature ranking and HTML
  report. Every placeholder is in one settings cell; as shipped it runs end to
  end on generated data.
- `tessa.examples.make_example_dataset`: a two-source, multi-rate store in
  monthly files plus a label sheet with spreadsheet-style headers and rows the
  store cannot serve, used by the template.
- **`tessa-dashboard [root]`** entry point, so the dashboard runs from any
  installed environment instead of a path into a clone.

### Changed
- The `[ai]` extra now means the OpenAI-compatible drivers (Groq, OpenRouter,
  OpenAI, local) plus the MCP server — the paths needing no Anthropic key —
  while `[ai-anthropic]` adds the Claude driver. In 0.2.0 the removed `[ai]`
  extra meant the Anthropic path; the names now split along credential lines.
- Tool schemas are derived once from each function's signature and docstring and
  adapted per provider, and one provider-neutral loop serves both backends. The
  previous layer hand-wrote Anthropic schemas, re-serialized them for the Groq
  path, and duplicated the loop.
- `cv_metric_boxplot` draws each fold as a dot below 8 folds, and marks each
  metric's own chance level (pass `n_classes`) instead of one line at 0.5, which
  was wrong for multi-class accuracy and for MCC / Cohen's kappa.
- `calibration_plot` defaults to equal-count bins, about one per 20 predictions
  (3 to 10), and reports the ECE in its title.
- `volcano_plot` greys out features below the thresholds and labels the top 3
  in a column with leader lines instead of 6 overlapping labels. A p-value that
  underflowed to 0 is pinned to the smallest observed one instead of dropped.
- The clustering elbow plot uses two stacked panels instead of two y-scales on
  one axis.
- `cluster_class_heatmap_panel` names algorithms that found fewer than two
  clusters in its title instead of drawing empty panels.
- `demo.py` and `demo_notebook.ipynb` use the library plots instead of
  hand-rolled ones: the ARI null is read from `ClusterValidation` instead of
  recomputed, and the demo's `PairwiseSeparability` no longer cuts to
  `top_n=15`, which had left the volcano plot without its non-significant cloud.

### Fixed
- **`Dataset.lazy(asset)` without a window failed on any asset with more than
  one source** (it scanned every file in the folder as one schema), and
  `Dataset.channels()` listed only the first file's columns. Both now go through
  `load_event`, so a whole-asset frame is assembled exactly like an event.
  `Config.assume_sorted` is therefore not applied anywhere at the moment, and is
  documented as reserved.
- README: the quick start called `ExcelLabelSource.load()` without its `cfg` and
  `to_period` with arguments it does not take; the dashboard command passed the
  results root positionally, which the app ignored; the install section
  suggested `pip install -e .`, which cannot resolve `asset_loader`.
- The dashboard's missing-dependency message named the old `ml-analysis` package.
- **`permutation_null_plot` drew the null invisibly** when the observed value
  sat far from it: 40 narrow bars with white edges washed out to nothing, so
  the plot showed only the observed line. Bins now span the null alone, drawn as
  one filled shape.
- **Bar charts indexed by feature were labelled 0, 1, 2, … under pandas 3**,
  whose string index dtype is `str`, not `object`. This hit the importance and
  Kruskal–Wallis charts in the HTML report and the dashboard.
- `figures_for_result` left open the figures a failing builder had created
  before raising, and those beyond `max_figures`.
- **`FeatureRegistry.resolve([])` returned every registered feature instead of
  none.** The guard read `set(names) if names else set(self._specs)`, and `[]` is
  falsy. Every materializer docstring documents the opposite ("``[]`` skips
  them"), so there was no way to request no features at all — which also made
  the derived-feature explosion unavoidable. `None` now means all, `[]` means
  none.
- `FeatureRegistry` and `AggregatorRegistry` gained `copy`/`unregister`/
  `__contains__`/`specs` (and `merge` on the former). `register` deliberately
  refuses to overwrite, so revising a feature needs an explicit unregister, and
  a private registry previously meant reaching into `_specs`.
- The five `make_*` builtins hardcoded the process-wide registry, so they could
  not populate a private one and raised on a second call for the same
  `(source, window)`. They now accept an optional `registry=`.
- **Asset leakage in cross-validation.** `cv_classifier` and `separability`
  used `StratifiedKFold(shuffle=True)` with no grouping, so events of the
  same asset landed in both train and test folds. With several events per
  asset — the norm — the reported metrics described unseen *events* of
  known assets, not unseen assets, and were optimistic. Both now default to
  `StratifiedGroupKFold` grouped on the asset id via the new
  `base.make_cv` / `base.CVPlan` helpers, which cap `n_splits` at the group
  count and fall back to ungrouped folds **with a warning** when no asset
  column is present. Opt out per analysis with `group_by_asset=False`.
  Results carry `cv_scheme` / `cv_grouped` / `cv_reason` so a number can
  always be traced to how it was validated.
- `separability` no longer delegates to `permutation_test_score`, which
  couples fold grouping to the permutation null (passing `groups` also
  restricts shuffling to within a group, degenerating the p-value to 1.0
  when each asset carries one label). Folds are grouped while the null
  stays global; `permute_within_assets=True` opts into the within-asset
  null and falls back with a warning when the data can't support it.
- `prepare_xy` excluded the literal `"asset_id"` instead of
  `cfg.asset_col`. A numeric asset identifier under a custom name
  (`Config(asset_col="vin")`) entered the feature matrix. Both names are
  now excluded via `base.id_cols_for`, and `asset_groups` resolves either
  as the grouping key.
- `cv_classifier` reports `n_rows_used` / `n_rows_dropped` from the
  `prepare_xy` report, so null-driven row loss is visible in the result.

## 0.2.0 — 2026-06-28

### Added
- UI-independent figure factory (`results/figures.py`):
  `figures_for_result` / `figures_for_run` / `headline_metrics`, shared by
  the Streamlit dashboard (now a thin renderer), the static HTML report,
  and `Run.figures()`. Analyses also emit flattened top-level frames
  (clustering `embedding`/`k_values`, pairwise `pairs_long`, classifier
  `confusion_long`) so iconic plots survive a `ResultStore` round trip.
- `make_constant_counter` built-in feature (+ tests).

### Removed
- Optional Groq/Claude AI integration layer (`agent_workflow.py`,
  `agent_workflow_groq.py`, `demo_agent.py`, `mcp_server.py`,
  `AI_INTEGRATION.md`) and the `[ai]`/`[ai-groq]` extras. The core
  polars-first library, demo, and tests are unaffected.

## 0.1.0 — 2026-06-09

Evolution of the toolkit along `ARCHITECTURE.md` §10 (see `PROGRESS.md`
for per-step verification evidence).

### Added
- **Unsupervised mode**: `AnalysisContext.target_col` optional; analyses
  declare `needs_labels` and the DAG runner skips (with warnings) what the
  data can't support.
- `AnomalyDetection` — IsolationForest + LOF + robust Mahalanobis ensemble
  with healthy-baseline fitting and per-feature robust z-score attribution.
- `SeparabilityTest` — permutation-tested CV balanced accuracy ("are the
  classes distinguishable at all?") with chance level and verdict.
- Semi-supervised: `LabelSpreadingAnalysis` (kNN label propagation) and
  `PULearningAnalysis` (bagging positive-unlabeled scoring).
- `ChangepointDetection` — per-(asset, channel) two-sided CUSUM, robust
  scale from successive differences, Monte-Carlo-calibrated threshold.
- `CorrelationStructure` — |Spearman| clusters, near-duplicate channels,
  suggested keep set.
- Relations (exploratory): `LaggedRelations` (lead/lag association) and
  `MutualInfoNetwork` (nonlinear dependence graph).
- Facades: `Dataset` (lazy asset access), `WindowSpec` + `materialize`,
  notebook-first `Run` with per-analysis shortcuts and caching.
- `AnalysisResult` (typed view), `ResultStore` (parquet/npy/json runs with
  config + version + data-fingerprint manifest), static HTML report,
  Streamlit dashboard (`dashboard` extra).
- `prepare_xy`: null policies (`drop_rows`/`drop_features`/`impute_median`)
  with an always-attached `PreparationReport`; prepared matrices cached on
  the context; `ids`/`row_index` for traceability.
- `Config.assume_sorted` to skip per-event sorts on chronological files.

### Changed
- Importance composite is rank-based (mean of per-method ranks) instead of
  min-max averaging of incomparable scales.
- `to_period` collects all events in parallel (`pl.collect_all`) with one
  schema resolution instead of a sequential per-event loop (~3× faster).
- Estimator seeds come from `Config.random_state` (explicit params still
  win); `mutual_info_classif` no longer hardcodes its seed.

### Fixed
- Hopkins statistic used power-`d` distances and overflowed at ~100
  features; now power-1.
- `bootstrap_ci` no longer silently swallows resample errors.
- `ClusterAnalysis._best_k` no longer crashes with < 3 candidate k values.
- Listwise null deletion in `prepare_xy` is reported and warned about
  instead of silent.

### Removed
- `legacy/ml_analysis.py` (superseded; `pyproject` readme now points to
  `README.md`).
