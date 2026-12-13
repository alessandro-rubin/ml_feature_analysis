# TESSA — Time-series Event Statistics and Separability Analysis

A modular, polars-first toolkit for analyzing time-series anomaly-detection
labels across many assets.

Given labeled events of the form `(asset_id, start, end, class, *extras)`,
the library answers generic questions like:

- *Which feature(s) discriminate class A from class B?*
- *Do strata (e.g. replacement type) behave differently?*
- *Are the classes separable at all, and via which representation?*

Class labels are deliberately abstract — the same pipeline works for
TP/FP/TN/FN, replacement-type subclasses, or any categorical label the
caller supplies.

## Requirements

- Python 3.11+
- Raw data laid out as `data/{asset_id}/{dataname}_{start}_{end}.parquet`
  (one asset per folder, dates as `YYMMDD` or `YYYYMMDD`). An asset may hold
  several data sets: files sharing a `dataname` prefix have identical columns
  and cover different periods (concatenated across time); different prefixes
  carry different variables, possibly at different sampling rates, and are
  full-outer-joined on the timestamp at load time (pass `merge="asof"` to
  `Dataset.events()` to put slower sources onto the fast grid instead). The
  stock per-sample features (`diff1`, rolling mean / std, z-score) skip the
  nulls this join leaves, so they run on each signal's own samples.
- A label table with at least `(asset_id, start, end, class)` — the default
  source is an Excel sheet, but any `LabelSource` implementation works.

## Install

tessa is a library: analyses live in their **own project** (a folder or repo
of notebooks) that installs tessa as a dependency, pinned to a release tag.
Notebooks inside this repository are demos only.

**Start an analysis from the template** (recommended):

```bash
cp -r templates/analysis-project ~/analyses/my-analysis   # from a clone of this repo
cd ~/analyses/my-analysis
uv sync                  # .venv with tessa + Jupyter, pinned by uv.lock
uv run jupyter lab       # or open notebooks/ in VS Code and pick .venv as kernel
```

`notebooks/01_anomaly_vs_normal.ipynb` runs end to end on real data: fault
run-ups vs normal operation in wind-turbine SCADA data (Wind Farm A of the
[CARE to Compare](https://doi.org/10.3390/data9120138) benchmark, downloaded
from Zenodo on the first run). Besides the verdict it walks through the checks
that keep one honest: a label leak, a seasonal confounder, a corrected
representation. Fill in its settings cell (data root, label sheet, column
names) to point it at yours. See `templates/analysis-project/README.md`.

**Add tessa to an existing project:**

```bash
uv add "tessa[dashboard] @ git+ssh://git@github.com/alessandro-rubin/ml_feature_analysis@v0.4.0"
uv add --editable ../ml_feature_analysis   # instead, to develop tessa alongside
```

uv resolves the `asset_loader` dependency from the same tag automatically (it
is a workspace member of this repository). **Plain pip cannot**: it ignores
`[tool.uv.sources]` and looks for `asset_loader` on PyPI, where it does not
exist. With pip, install both explicitly:

```bash
pip install "asset_loader @ git+ssh://git@github.com/alessandro-rubin/ml_feature_analysis@v0.4.0#subdirectory=packages/asset_loader" \
            "tessa @ git+ssh://git@github.com/alessandro-rubin/ml_feature_analysis@v0.4.0"
```

**Develop tessa itself:** clone the repository and run `uv sync --all-extras`.

Optional extras: `boosting` (lightgbm, xgboost), `clustering` (hdbscan,
umap-learn), `dashboard` (streamlit), `jupyter`, `dev` (pytest, ruff),
`ai` (OpenAI-compatible agent drivers + MCP server), `ai-anthropic`
(Claude driver), `observability` (Langfuse tracing), `all` (everything but the
dashboard, Jupyter and tracing).

## Package layout

The repo is a uv workspace with two packages: **`asset_loader`**, the standalone
data loader (only dependency: polars — reusable in other projects on the
same data sources, see `packages/asset_loader/README.md`), and **`tessa`**,
the analysis pipeline that depends on it.

```
packages/asset_loader/
  src/asset_loader/
    config.py        # LoaderConfig (data root, filename pattern, timestamp col)
    loader.py        # multi-source discovery + lazy loading (load_asset/load_event),
                     # file_catalog (what exists, from file names alone)
src/tessa/
  config.py          # Config dataclass (extends asset_loader.LoaderConfig)
  labels/            # LabelSource protocol + Excel implementation
  dataset/           # per-event builder, Dataset facade, label/data availability
                     # (loader re-exported from asset_loader)
  features/          # FeatureSpec / AggSpec registries + materializers
  analysis/          # supervised (importance, classifier, pairwise,
                     # distributions, stratified), separability,
                     # unsupervised (deviations, anomaly, clustering, changepoint,
                     # correlation), semi-supervised (label spreading, PU),
                     # relations (lagged, MI network), plus DAG runner
  io/                # writers for figures, tables, parquet outputs
  results/           # AnalysisResult, ResultStore, UI-independent figures,
                     # static HTML report
  dashboard/         # streamlit run browser over a ResultStore (tessa-dashboard)
  examples/          # example stores + label sheets: real wind-turbine data
                     # (fetch_wind_farm_a, CARE to Compare) and a synthetic one
  ai/                # optional: LLM agent that can invent features
                     # (tools, expression sandbox, agent loop, local-server
                     # checks, MCP server, CLI)
templates/
  analysis-project/  # starting point for an analysis that uses tessa
```

One-line data access without the pipeline:

```python
from asset_loader import load_asset

df = load_asset("A1", "path/to/data")                  # entire history, all sources
df = load_asset("A1", "path/to/data", columns=["x"])   # subset, still one line
```

### Data flow

```
LabelSource -> label_table
                    |
                    v
            dataset.builder   <-- dataset.loader (lazy per-event scan)
                    |
                    v  dict[event_id -> LazyFrame]
            features.materialize
              |         |            |
              v         v            v
         per_sample  windowed   period_aggregate
                                     |
                                     v
                                 analysis.*
```

Everything stays on polars `LazyFrame` until the analysis boundary. Pandas
only appears at the sklearn handoff.

### Default analysis input

Period-aggregate (one row per event) is the default input for analyses.
Windowed and per-sample are opt-in when an analysis needs dynamics.

### Label handling

`Run` (and the `AnalysisContext` below it) takes:

- `target_col` — which label column is the class. Without it the data counts as
  unlabelled.
- `label_filter` — restrict rows to a subset, e.g. `{"class": ["TP", "FP"]}`.

To run an analysis per stratum value (e.g. `replacement_type`), wrap it:
`Stratified(inner=PairwiseSeparability(), by="replacement_type")`.

"TP vs FP", "TN vs FN vs nominal", and "behavior by replacement type" are
configuration, not new code paths.

## Quick start

```python
from tessa import Config, Dataset
from tessa.features import FeatureRegistry, to_period
from tessa.features.builtins import make_first_difference
from tessa.labels import ExcelLabelSource

cfg = Config(data_root="data/")
ds = Dataset(cfg)

labels = ExcelLabelSource(
    "labels.xlsx", column_map={"Asset": "asset_id", "Label": "class"}
).load(cfg)
labels = ds.available(labels)            # drop events the store has no data for
events = ds.events(labels)               # dict[event_id -> LazyFrame], nothing read yet

features = FeatureRegistry()
make_first_difference("temperature", registry=features)
period = to_period(events, cfg, aggregators=["mean", "std", "p95"], feature_registry=features)

# period is one row per event, ready to feed analyses.
```

Label sheets and data exports rarely match exactly. `ds.availability(labels)`
(or `tessa.dataset.data_availability`) annotates every label row with the files
found for its window, the fraction of the window they cover, and why an event
cannot be loaded; `ds.available(labels)` keeps the loadable rows and warns
about the rest. Both work from file names alone (`asset_loader.file_catalog`);
`check="rows"` also scans the timestamp column to catch gaps inside files.

### Large stores: memory

The materialisers (`to_period`, `materialize`) read and reduce events in
batches, so peak memory follows the batch, not the number of events: hundreds
of assets need not fit in memory together. Two `Config` settings bound a batch:

```python
cfg = Config(
    data_root="data/",
    events_per_batch=8,      # events at once; default: the polars thread pool size
    memory_budget="8GB",     # estimated working set per batch; default "auto"
)                            # (half the physical memory), None for no cap
```

Before reading anything, each event is sized from file names and parquet
footers: rows in its window x numeric columns reduced (signals plus derived
features) x 32 bytes, the measured working set of loading, joining, sorting and
window features. Long windows, high sampling rates or many derived features
therefore mean fewer events per batch; an event above the budget on its own is
collected alone, with a warning. Reading only the analysed signals
(`ds.events(labels, columns=[...])`) shrinks every event further. See
`tessa.features.batching`.

### Notebook-first API (`Run`)

`Run` is the primary interface: one object from analysis table to saved
results, with shared `prepare_xy` caching across analyses.

```python
from tessa import Config, Run

run = Run(period, target_col="class", cfg=Config(random_state=7))

run.separability().summary()       # "are the classes distinguishable at all?"
run.importance().frames["table"]   # blended feature ranking
run.anomaly().summary()            # unsupervised ensemble; target_col optional
run.figures()                      # curated matplotlib figures per analysis

run.save("outputs/runs")           # parquet + manifest, dashboard-ready
run.report("outputs/report.html")  # self-contained static HTML
```

Leave `target_col=None` for fully unsupervised data: label-requiring
analyses are skipped (with a warning) while anomaly, clustering,
changepoint, correlation, and relations still run.

Every analysis says what its rows have to be, and tables know what theirs are
(`AnalysisContext.rows`). Changepoint, deviations and lagged relations follow channels
over time: they take windows (`WindowSpec.tumbling("1h")`) or events cut at regular
times, and are skipped on other events. The per-feature p-values (distributions,
pairwise) count rows, so they need one row per event, and warn otherwise.

### Without labels: which machine changed, when, and in what?

```python
import polars as pl
from tessa import Config, Dataset, Run
from tessa.features import FeatureRegistry, make_residual, to_period

cfg = Config(data_root="data/")
ds = Dataset(cfg)
events = ds.events(ds.windows("1w"))         # every recording cut into calendar weeks

features = FeatureRegistry()                 # what load and weather do not explain
fit = make_residual(events, cfg, "bearing_temp", ["power", "ambient_temp"],
                    where=pl.col("power") > 50, registry=features)
fit.explained                                # checked on weeks left out of the fit

table = to_period(events, cfg, aggregators=["mean"], feature_registry=features)
Run(table, cfg=cfg).deviations(features=["bearing_temp__residual__mean"]).frames["findings"]
```

`deviations` compares every week with the same machine's usual value and with the other
machines in the same week, which takes out season and weather, and reports what is
beyond chance. On data in which nothing happens it finds something in 0 to 13% of cases
(5% is the aim), also when signals are smooth, where `changepoint` always raises an
alarm. With 2 degrees added to a gearbox bearing of a real wind turbine for three weeks,
it found 19 of 20 changes after `make_residual`, and 1 of 20 in the plain weekly means.

Mind its limits:

- It finds changes, not faults: a replaced part looks the same.
- It did not announce the real faults of that wind farm. 3 of the 12 in the logbook have
  an unusual week nearby, which is what chance gives.
- It needs at least three machines of a kind, and a change that lasts for most of the
  recording counts as usual.
- It needs machines with one usual state. On oil wells recorded a few hours at a time, at
  another level each time, it did no better than chance. The result says when that is the
  case (`reliable`).

### Saved runs

Browse a saved run with the dashboard:

```bash
tessa-dashboard outputs/runs        # needs the `dashboard` extra
```

`demo.py` runs the whole pipeline end-to-end on synthetic data and writes
`demo_outputs/overview.png`, its conclusion on one page, plus every curated
figure under `demo_outputs/figures/`; see `tests/` for runnable examples of
each analysis.

## AI agent (optional)

The pipeline can be driven by a language model that decides what to measure and
— the point of the layer — **writes new features** when the stock aggregates
cannot see what distinguishes the classes. Feature expressions are ordinary
Polars, supplied as strings and checked against an AST allowlist before they run:

```python
create_feature("vibration__jerk", 'pl.col("vibration").diff().abs()',
               rationale="the classes differ in ordering, not in level")
```

Ways to drive it, of which only the Claude driver (`--provider anthropic`)
needs an Anthropic key:

```bash
uv run tessa-agent --data-root ./demo_data --make-demo --offline   # no model at all
uv run tessa-agent --data-root data --labels labels.xlsx \
  --goal "What separates TP from FP?" --provider groq             # Groq/OpenRouter/OpenAI
uv run tessa-agent --data-root data --labels labels.xlsx \
  --goal "What separates TP from FP?" --provider ollama           # a model on your machine
uv run tessa-mcp                                                   # any MCP client
```

A local model (`--provider ollama`, `lmstudio`, `llamacpp` or `vllm`) needs no
key and keeps your data on the machine. The server is checked before the first
turn, notably for a context window large enough for the prompt, which Ollama's
default is not; see
[Running with a local model](AI_INTEGRATION.md#running-with-a-local-model) for
the setup.

`tessa-mcp` exposes the same tools over the Model Context Protocol, so Claude
Desktop, Claude Code, Cline or Zed can drive them using their own model — no API
key of yours involved. The tool functions are plain Python and import no SDK, so
they are equally usable directly from a notebook.

Every invented feature is recorded with its expression, rationale and measured
contribution, and the ledger is written into the run manifest so a saved run
explains its own columns. Because features are selected by measuring them on the
same data, `holdout_assets` + `confirm_on_holdout` reserve assets that the
exploration never sees.

See [AI_INTEGRATION.md](AI_INTEGRATION.md) for the tool reference, the expression
language, and the sandbox's threat model.

## Statistical tests and corroboration

The analyses ship with a layered statistical-testing toolkit: multiple-
testing correction (Bonferroni / Holm / BH-FDR), effect sizes
(Cohen's d, Hedges' g, Cliff's delta, Wasserstein, Jensen-Shannon),
bootstrap CIs, cross-validated classifier metrics
(MCC / balanced accuracy / Brier / ECE), importance stability
(bootstrap CIs + Spearman method agreement), and cluster validation
(Hopkins statistic + permutation p-values for ARI / V-measure).

See [STATISTICAL_TESTS.md](STATISTICAL_TESTS.md) for what each test
does, when to use it, and how to interpret the output.

## Status

v0.4. The toolkit covers the full mission scope:

- **Foundation** — `Config`, per-event lazy loader + builder, pluggable
  label sources (Excel), feature/aggregator registries, per-sample /
  windowed / period materializers (parallel, memory-bounded batches), pluggable
  analysis module with a DAG runner.
- **Supervised** — importance (rank-blended), distributions, pairwise,
  classifier / cross-validated classifier (grouped CV), importance
  stability, stratified runs.
- **Separability** — permutation-tested "are the classes distinguishable
  at all?", checked against shortcuts such as event length, with effect sizes and a
  plain-language verdict, which can be "undecided".
- **Missing values** — every analysis does what suits it and reports it: gaps are kept,
  judged per feature, or the largest complete table is used.
- **Unsupervised** — deviations from a machine's own past and from its peers, anomaly
  ensemble (IsolationForest + LOF + robust Mahalanobis) with per-feature attribution,
  clustering + validation, changepoint (CUSUM), correlation structure.
- **Semi-supervised** — label spreading, PU learning.
- **Relations** (exploratory) — lagged relations, MI network.
- **Consumption** — `Run` notebook facade, `ResultStore` with a
  reproducibility manifest, UI-independent figures shared by a static HTML
  report and a Streamlit dashboard.

See [CHANGELOG.md](CHANGELOG.md) for the release history,
[ARCHITECTURE.md](ARCHITECTURE.md) for the design, build order, and the
original phased plan (§11 appendix), and
[STATISTICAL_TESTS.md](STATISTICAL_TESTS.md) for the statistical-rigor
layer. [AUDIT.md](AUDIT.md) is kept as a historical record of the audit
that drove the evolution.

## Development

```bash
pytest            # run test suite
ruff check .      # lint
```

GitHub Actions (`.github/workflows/ci.yml`) runs `uv sync --all-extras`,
`ruff check`, `ruff format --check`, and `pytest` on pushes to `master` and on pull
requests. Tests marked
`live` call a real model API and are deselected by default, so CI never spends
money; run them with `pytest -m live`.
