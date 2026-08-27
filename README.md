# AutoResearchOps

**Embedding research in automated MLOps pipelines**

**Category:** Taskmaster
**Built for:** All Things Agentic Hackathon (Aug 3–31, 2026)

An autonomous agent that turns a raw CSV and a prediction objective into
validated, ready-to-use features — with no human in the loop between "here's
my data" and "here are the features, and here's proof each one is safe and
temporally sound." It researches domain best practices, filters them against
the dataset's real columns, screens every candidate through a deterministic
AST safety gate *and* a chain-of-thought leakage review, then generates,
executes, and retries failed features against a run-wide blacklist — all
resumable, and drivable either from the command line or from a chat message.

## Mandatory tech checklist

| Requirement | This project |
|---|---|
| Gemini 3.5+ via Gemini API / Vertex AI | `gemini-3.7-flash` (leakage/safety reasoning), `gemini-3.6-flash` (research, planning), `gemini-3.5-flash-lite` (high-frequency utility calls) — all confirmed available via Vertex AI at `locations/global` |
| Google Agent Framework | Google **ADK 2.0** (`google-adk`, graph-based `Workflow` + a dynamic-workflow retry loop) |
| GCP infrastructure service | **Cloud Run** (the agent itself) + **Cloud Storage** (input/output CSVs) |

## Five layers of protection for feature generation

Every feature goes through all five before it reaches the output CSV.

**1. Syntax Safety Check** — before any code executes
`tools/ast_validator.py`
- Blocks shell access & imports (`exec`, `eval`, `open`, `__import__`)
- Blocks dunder attribute access
- Rejects negative shift, including obscured expressions like `shift(-1*3)`

**2. Semantic Validator** — the LLM reviews its own output
`validate_plan` agent, `gemini-3.7-flash`, chain-of-thought
- Checks the feature uses only past data (explicit leakage_check field)
- Verifies the formula matches the stated description (math correctness rule)
- Flags column combinations too sparse to learn from

**3. Target Leakage Guard** — three checkpoints across the pipeline
- Excluded at the research stage (target columns never proposed)
- Checked again against column requirements before planning
- Hard block before any code runs (`screen_names`, deterministic)

**4. Statistical Validator** — after the feature is computed
`validate_feature`, `tools/executor.py`
- Rejects features with too many nulls (>50%)
- Rejects features with no variation (zero variance)
- Rejects mismatched output types (e.g. raw timedelta instead of a numeric)

**5. Auto-Fix Layer** — corrects common LLM mistakes
`tools/codefix.py`
- Fixes groupby/aggregation errors (missing `.transform()`)
- Fixes string-matching edge cases (missing `na=False`)
- Fixes case-sensitivity mismatches against real column values
- Fixes type mismatches in string concatenation silently

On top of these five, four **deterministic overrides** sit between layers 2
and 3 (`apply_verdicts`) and correct the semantic validator's own verdict
when a cheap, exact check disagrees with it — target-column leakage,
string-concat cardinality, cohort statistics mistaken for noise, and
positive shifts mistaken for leakage. Code overrides the LLM, never the
reverse.

## What this actually automates

A data scientist doing this by hand spends real time on things a spec sheet
doesn't capture: remembering which formulas were already tried and rejected
three features ago, catching that `revenue_per_user` and
`avg_revenue_by_user` are the exact same computation under two different
names, knowing that `shift(3)` is safe but `shift(-3)` leaks the future,
checking that a groupby aggregation didn't just fill every row with `NaN`
because `.transform()` was forgotten, and noticing that a feature computed
on a categorical column silently returned garbage. Each of those specific,
easy-to-miss checks is encoded here as code — not as a single "review your
work" instruction handed to an LLM:

- **Duplicate features are caught at two separate points, on two separate
  axes.** Within one planning batch, an exact-formula-string dedup removes
  duplicates before they're even queued (`capture_plans`) — this is what
  catches "different name, identical computation." Separately, a run-wide
  blacklist blocks a formula from being reused under *any* name, even by
  the revision agent several retries later (`feature_loop`'s `seen` set,
  checked in Python — not just handed to the LLM as context it could
  ignore). A third, unrelated check rejects a *name* collision with an
  *existing* column (`screen_names`) — name collision and formula
  duplication are different failure modes, checked independently.
  (Honest limitation: the batch-level dedup matches on the exact formula
  string, so two textually different formulas that are mathematically
  equivalent — different whitespace, or `a/b` vs. `b**-1 * a` — are not
  currently caught as duplicates.)
- **The LLM's own leakage verdict is not trusted by default.** Four
  deterministic overrides re-check it against exact facts: does the
  formula literally contain a target-column string, what's the real
  cardinality product behind a string concatenation, is a "low
  cardinality" complaint actually a legitimate cohort statistic, and is a
  flagged `shift()` actually a harmless positive lookback rather than a
  leak (`apply_verdicts`).
- **Five categories of mechanical mistakes an LLM reliably makes are
  repaired automatically** before execution — missing `.transform()`,
  missing `na=False` on string matches, wrong case against real column
  values, silent type mismatches in concatenation (`codefix.py`) — instead
  of burning a retry on something a regex could have fixed.
- **Every produced column is checked post-execution** for null rate, zero
  variance, and dtype sanity before it's allowed anywhere near the output
  file (`validate_feature`).

None of this replaces the judgment call of *which* features are worth
trying — the LLM still does that part, and it can still be wrong about
domain relevance. What it replaces is the tedious, error-prone bookkeeping
around each attempt: remembering what's already been tried, catching
silent duplicates, and not trusting a single pass of "does this look okay?"
reasoning for something as consequential as target leakage.

## Test coverage

70 pytest unit tests, no API calls, no cost, `tests/`. They're not
smoke tests — most exist specifically to *break* a claim made elsewhere in
this README before trusting it:

- **`test_ast_validator.py`** — every blocked pattern (`open`, `exec`,
  dunder access, negative shift including `shift(-1*3)`) and every allowed
  pattern, to catch both false negatives and false positives in the safety
  gate.
- **`test_codefix.py`** — each of the five auto-fixers, plus one test that
  documents a known limitation on purpose rather than hiding it (double
  `.astype(str)` on already-fixed code).
- **`test_executor.py`** — `screen_code`/`screen_names` reject exactly the
  cases they claim to (target leakage, name collision, non-numeric
  aggregation), and `validate_feature` catches null-heavy and
  zero-variance columns.
- **`test_apply_verdicts.py`** — each of the four deterministic overrides,
  proven by deliberately feeding the LLM verdict the *wrong* answer and
  checking the override corrects it — plus a test proving a genuinely
  negative shift is *not* incorrectly rescued by the positive-shift
  override.
- **`test_routing_nodes.py` / `test_feature_loop.py`** — dedup logic, the
  retry loop (mocked LLM calls, real control flow), and a regression test
  for the exact state-key bug described below (#1) so it can't silently
  come back.

One of the five bugs listed below (#5, the case-sensitivity fixer) was
caught specifically *while writing* these tests — a function that "ran
without error" but silently did nothing. The other four were found through
live testing (chat UI, deployment, a hung process debugged with
`faulthandler`) rather than the automated suite, which is itself a useful
data point: unit tests catch logic bugs a human reading the code would
miss, but they don't substitute for actually running the thing against
real infrastructure.

## Architecture

```mermaid
flowchart TD
    U[User message<br/>chat or CLI] --> PCR[parse_chat_request<br/>FunctionNode · deterministic]
    PCR -->|input/output/objective<br/>exclude/max_features/hint| LOAD[load_csv]
    LOAD --> SCHEMA[schema_analyzer<br/>deterministic profiling]
    SCHEMA --> PREP[prepare_context]
    PREP --> RESEARCH[research_features<br/>LlmAgent · gemini-3.6-flash<br/>tool: google_search]
    RESEARCH --> EXTRACT[extract_candidates<br/>LlmAgent]
    EXTRACT --> EVAL[evaluate_research<br/>LlmAgent]
    EVAL --> MAP[map_to_columns<br/>LlmAgent]
    MAP --> GATE{gate_candidates<br/>router}

    GATE -- empty --> REC[generate_recommendations<br/>LlmAgent]
    GATE -- continue --> RANK[rank_features<br/>LlmAgent · gemini-3.5-flash-lite]
    RANK --> RESOLVE[resolve_ranked_features<br/>re-attach full specs]
    RESOLVE --> PLAN[feature_planner<br/>LlmAgent · gemini-3.6-flash]
    PLAN --> CAPTURE[capture_plans<br/>dedup + cap]
    CAPTURE --> VALIDATE[validate_plan<br/>LlmAgent · gemini-3.7-flash<br/>chain-of-thought leakage review]
    VALIDATE --> OVERRIDE[apply_verdicts<br/>deterministic overrides:<br/>target leakage · cardinality ·<br/>cohort stats · positive shift]
    OVERRIDE --> LOOP{{feature_loop<br/>dynamic @node<br/>generate → execute → validate<br/>retry ≤3, run-wide blacklist}}
    LOOP --> SAVE[save_csv]
    SAVE --> REC

    LOAD -.-> IO[(read_csv_smart /<br/>write_csv_smart)]
    SAVE -.-> IO
    IO -.-> GCS[(Cloud Storage<br/>gs://bucket/...)]
    IO -.-> LOCALFS[(local /tmp<br/>bundled sample CSV)]

    LOOP -.-> CACHE[(local parquet cache<br/>/tmp/df_store<br/>never touches GCS)]
```

**Design principle:** deterministic control flow (graph edges, the AST
check, dedup, the retry/blacklist bookkeeping, the four verdict overrides)
is plain Python; only steps that need judgment (research, filtering,
planning, leakage reasoning) are LLM agents. This keeps the expensive,
non-deterministic part of the system small and auditable.

## How it works

1. **Parse the request** — `parse_chat_request` reads the user's message
   (from ADK's chat UI *or* pre-seeded state from the CLI) and extracts
   `input`, `output`, `objective`, `exclude`, `max_features`, and an
   optional `hint`. Both `input`/`output` accept local paths or
   `gs://bucket/path.csv`. If `output` is omitted, it's derived
   automatically next to `input` (`gs://bucket/data.csv` →
   `gs://bucket/output/data_new_features.csv`).
2. **Research** — an `LlmAgent` with the built-in `google_search` tool (or
   Serper, if `SERPER_API_KEY` is set) looks up feature-engineering
   practices for the objective.
3. **Filter** — candidates are checked against the CSV's actual columns;
   only computable ones survive.
4. **Rank & plan** — feasible features are ranked, then a planner writes
   concrete pandas expressions.
5. **Validate (safety)** — a deterministic `FunctionNode` walks the
   generated code's AST and blocks `open()`, `exec()`, dunder access, and
   negative-shift patterns (including obscured ones like `shift(-1*3)`) —
   no LLM can talk its way past this.
6. **Validate (leakage)** — a chain-of-thought `LlmAgent` reviews each
   feature for temporal leakage and hint compliance; four deterministic
   overrides then correct the verdict where a cheap, exact check disagrees
   with the LLM (target-column leakage, string-concat cardinality, cohort
   statistics being mistaken for low-cardinality noise, and positive shifts
   being mistaken for leakage).
7. **Generate → execute → validate** — each feature runs against the real
   data; null-rate and zero-variance checks decide pass/fail. Failures are
   blacklisted for the rest of the run and fed back into the next revision
   prompt; up to 3 retries per feature.
8. **Save** — the enriched CSV is written back to `output`, and up to 5
   data-hungry feature ideas that needed columns outside the dataset are
   returned as recommendations.

## Repo structure
```
autoresearchops/
├── __init__.py
├── agent.py             # root_agent — the Workflow graph, required ADK entry point
├── agents.py             # LlmAgent definitions (research, planning, validation, ...)
├── prompts.py             # agent instructions
├── schemas.py             # Pydantic I/O schemas
├── config.py              # models, default paths, env vars
├── main.py                # CLI entry point (bypasses chat parsing, sets state directly)
├── nodes/
│   ├── ingestion.py       # load_csv, schema_analyzer (deterministic)
│   ├── feature_loop.py    # the retry/blacklist loop (dynamic workflow)
│   └── routing.py         # parse_chat_request, gate_candidates, apply_verdicts, save_csv
├── tools/
│   ├── ast_validator.py   # deterministic AST safety gate
│   ├── codefix.py         # deterministic pandas code auto-fixers
│   ├── executor.py        # screening + sandboxed execution
│   ├── storage.py         # read_csv_smart / write_csv_smart (see note below)
│   └── search.py          # google_search / Serper / arXiv MCP wiring
└── datasets/
    └── MultiJetRun2010B.csv   # bundled sample dataset (physics data, used as default)
tests/                      # 70 pytest unit tests
requirements.txt
Dockerfile / .dockerignore  # only needed for a manual (non-`adk deploy`) build
.env.example
```

## Test dataset

The bundled sample (`autoresearchops/datasets/MultiJetRun2010B.csv`) is a
public particle physics dataset, not synthetic data. Used deliberately: if
the agent can produce meaningful, physically sensible features on data this
technical without any domain-specific prompting, that's a stronger signal
of quality than a toy dataset would give.

Source: [MultiJet Primary Dataset](https://www.kaggle.com/datasets/fedesoriano/multijet-primary-dataset) (Kaggle).

## Spin-up instructions

### Prerequisites
- Python 3.11+
- A GCP project with the Vertex AI, Cloud Run, Artifact Registry, and Cloud
  Build APIs enabled
- `gcloud` CLI authenticated (`gcloud auth login` and
  `gcloud auth application-default login`)

### 1. Local setup
```bash
git clone <this-repo-url>
cd autoresearchops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env — at minimum:
#   GOOGLE_GENAI_USE_VERTEXAI=TRUE
#   GOOGLE_CLOUD_PROJECT=<your-project-id>
#   GOOGLE_CLOUD_LOCATION=global   # NOT a region — see note below
```

> **Why `GOOGLE_CLOUD_LOCATION=global`, not a region:** as of this writing,
> Gemini 3.5+ models are only confirmed reachable via Vertex AI's `global`
> endpoint (`aiplatform.googleapis.com/v1/.../locations/global/...`), not a
> regional one like `us-central1`. Verify with:
> ```bash
> curl -s -o /dev/null -w "%{http_code}\n" -X POST \
>   -H "Authorization: Bearer $(gcloud auth application-default print-access-token)" \
>   -H "Content-Type: application/json" \
>   "https://aiplatform.googleapis.com/v1/projects/$(gcloud config get-value project)/locations/global/publishers/google/models/gemini-3.7-flash:generateContent" \
>   -d '{"contents":{"role":"user","parts":[{"text":"hi"}]}}'
> ```
> A `200` confirms it.

### 2. Run the tests
```bash
python -m pytest tests/ -v
```
70 tests, no API calls, no cost.

### 3. Run locally — CLI
```bash
python -m autoresearchops.main \
  --input ./autoresearchops/datasets/MultiJetRun2010B.csv \
  --output output/test_out.csv \
  --objective "predict jet multiplicity" \
  --exclude-columns "Event,Run,Lumi" \
  --max-features 3
```

### 4. Run locally — chat UI
```bash
cp .env autoresearchops/.env   # ADK reads .env from inside the agent package
adk web autoresearchops
```
Open `http://127.0.0.1:8000`. In the chat box:
```
input: gs://your-bucket/data.csv
output: gs://your-bucket/output/results.csv
objective: predict jet multiplicity
exclude: Event, Run, Lumi
max_features: 3
hint: focus on momentum-derived features
```
All fields are optional except that the message can't be empty; a bare
line like `predict churn` also works and is treated as the objective.

> If testing through Cloud Shell's Web Preview (not plain `localhost`), add
> `--allow_origins "regex:https://.*\.cloudshell\.dev"` — ADK's dev server
> rejects requests whose Origin doesn't match its bind host otherwise.

### 5. Deploy to Cloud Run
```bash
cd autoresearchops   # repo root
cp .env autoresearchops/.env
cp requirements.txt autoresearchops/requirements.txt

gcloud services enable run.googleapis.com aiplatform.googleapis.com \
  artifactregistry.googleapis.com cloudbuild.googleapis.com

PROJECT_ID=$(gcloud config get-value project)
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')

# Vertex AI access for the Cloud Run service account
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
  --role="roles/aiplatform.user"

# Read/write on whichever bucket you'll use for input/output CSVs
gcloud storage buckets add-iam-policy-binding gs://YOUR_BUCKET \
  --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
  --role="roles/storage.objectAdmin"

adk deploy cloud_run \
  --project="$PROJECT_ID" \
  --region=us-central1 \
  --service_name=autoresearchops \
  --with_ui \
  ./autoresearchops \
  -- --set-env-vars=GOOGLE_CLOUD_LOCATION=global
```

> **Why the trailing `--set-env-vars`:** `adk deploy cloud_run` bakes
> `ENV GOOGLE_CLOUD_LOCATION={--region}` directly into its generated
> Dockerfile — silently overriding `.env`'s `global` setting with whatever
> `--region` you passed (it even logs "Ignoring GOOGLE_CLOUD_LOCATION in
> .env"). Passing `--set-env-vars` after `--` forwards the flag straight to
> `gcloud run deploy`, which takes precedence over the image's baked-in
> `ENV` and restores `global` for model calls, while the Cloud Run service
> itself still physically runs in `us-central1`.

The service deploys **without** public access
(`allow-unauthenticated=false` by default) — useful while developing, since
only you can invoke it. Test it with:
```bash
gcloud run services proxy autoresearchops --region=us-central1 --port=8080
```
then open `http://localhost:8080`.

### Granting judge access

The contest rules require the hosted Project be available "free of charge
and without any restriction" for testing by judges until the Judging
Period ends. Make the service public:
```bash
gcloud run services add-iam-policy-binding autoresearchops \
  --region=us-central1 --member="allUsers" --role="roles/run.invoker"
```
The URL then opens directly in any browser — no login, no need to collect
judges' email addresses in advance. It shows ADK's own generic chat UI
(not a custom front-end); interact with it using the same `key: value`
message format documented in step 4 above.

Public access doesn't cost anything by itself — Cloud Run bills per
request, not for being reachable — but cap the blast radius against
unexpected traffic:
```bash
gcloud run services update autoresearchops --region=us-central1 --max-instances=3
```

To revoke public access after the Judging Period ends:
```bash
gcloud run services remove-iam-policy-binding autoresearchops \
  --region=us-central1 --member="allUsers" --role="roles/run.invoker"
```

### 6. Verify a GCS round trip
```bash
gcloud storage ls gs://YOUR_BUCKET/output/
```
should show the generated CSV after a run that used a `gs://` `input`.

## Known issues found and fixed during development

Documented here deliberately — these were real bugs, each confirmed with a
traceback or an isolated test before being fixed, not assumptions:

1. **`gcsfs`'s async range-read prefetcher hangs indefinitely** on at least
   one real bucket (confirmed via a `faulthandler.dump_traceback_later`
   stack dump showing it stuck in `fsspec.asyn.sync()`), specifically on
   buckets with Hierarchical Namespace enabled, which routes reads through
   an experimental gRPC path. `gcsfs.GCSFileSystem().ls()` worked fine —
   only range-based reads hung. **Fix:** `tools/storage.py`'s
   `read_csv_smart`/`write_csv_smart` bypass `gcsfs` entirely for `gs://`
   paths, using `google-cloud-storage` directly with a
   download-to-local-temp-file → process → upload-from-local-temp-file
   pattern (cleaned up in a `finally` block, even on error).
2. **Cloud Run's filesystem is read-only outside `/tmp`.** `PARQUET_DIR`
   and `OUTPUT_DIR` must point under `/tmp` in `.env` when deployed (local
   development can use plain relative paths).
3. **`node_input` for a chat-triggered run is a `google.genai.types.Content`
   object, not a plain string** (confirmed in `google.adk.runners`:
   `node_input = new_message`). An earlier version of `parse_chat_request`
   called `str()` on it, which stringified the object's Python repr instead
   of the actual message text — so no `key:` line ever matched, and every
   chat-driven run silently fell back to defaults. Fixed with a proper
   `_extract_text()` helper that reads `.parts[*].text`.
4. **`adk deploy cloud_run --region` silently overrides `GOOGLE_CLOUD_LOCATION`
   in `.env`** — see the deploy note above.
5. A subtle f-string bug in the case-sensitivity fixer: doubled braces
   (`{{col_escaped}}`) render as a literal string rather than interpolating
   the variable — the fixer had silently done nothing since it was written.
   Caught only by writing a unit test for it.

## Design intent: a pipeline stage, not a chat product

The chat interface exists because ADK provides it for free and it's
convenient for a demo — it is not the point of this project. The actual
design goal is a **headless pipeline stage** that a larger MLOps system can
call with zero human in the loop, the same way a Dataflow transform or an
Airflow/Composer task would call any other step.

Three things were deliberately built to make that possible, not just to
pass a demo:

1. **The entry point is state, not a chat box.** `parse_chat_request` is
   only *one* way to populate `input_path` / `output_path` / `objective` /
   `target_columns` / `max_features` / `hint` in session state — it exists
   to make the ADK chat UI usable for people. Anything that can call
   `session_service.create_session(state={...})` and trigger a run — a
   Cloud Function, an Eventarc trigger, a Dataflow pipeline's final
   transform, an Airflow/Cloud Composer task — can drive the exact same
   graph the same way `main.py`'s CLI already does, with no UI involved at
   all.
2. **All GCS I/O is isolated behind two functions.** `read_csv_smart` /
   `write_csv_smart` (`tools/storage.py`) are the *only* place the pipeline
   talks to external storage. Swapping the input format (Parquet, a
   BigQuery export, a materialized streaming window) or the source
   (Dataflow output, a Pub/Sub-triggered batch, a Cloud Storage
   Transfer job) means changing this one module, not the graph.
3. **Every run is resumable by session, not by UI session.** ADK's session
   service (currently `memory://`, see below) checkpoints after every node.
   A pipeline orchestrator can kill and retry a run by session ID exactly
   like a human clicking "resume" would — this was built for unattended
   retries, not for a person watching a screen.

## Next steps toward full MLOps integration

- **Streaming and batch sources via Dataflow.** The natural next step is an
  Apache Beam/Dataflow pipeline that windows or batches incoming data,
  writes it to GCS, and then calls this agent's entry point directly
  (bypassing `parse_chat_request` and populating state programmatically) as
  the feature-engineering step of a larger pipeline — with the validated
  output feeding straight into training or a feature store, no person
  reading a chat transcript at any point.
- **Event-driven triggering.** A GCS `object.finalize` event → Eventarc →
  Cloud Run trigger would let a new file landing in a bucket kick off a run
  automatically, closing the loop from "new raw data arrived" to
  "validated features are ready" with no manual step.
- **Recommendation-driven re-runs at scale.** The pipeline already surfaces
  features that would be predictive but can't be built yet because the
  required columns don't exist in the current dataset
  (`generate_recommendations`) — these aren't discarded, they're a standing
  list of "build this the moment the data shows up." Wired into the
  event-driven trigger above, a new data source landing (a new column in a
  warehouse table, a new stream joined into the pipeline) can be checked
  against every previously-recommended-but-blocked feature across every
  dataset this agent has touched, and only the ones that just became
  buildable get built and validated automatically. The real leverage shows
  up at scale: once dozens or hundreds of production models share
  overlapping upstream data, nobody has to remember to go back and manually
  re-engineer features for each one when new fields become available — the
  agent already knows what it wanted to build and why, and can hand the
  result straight into feature selection, validation, and retraining
  without a person deciding to go look.
- **Persistent session state.** Move off `memory://` onto Cloud SQL or
  Firestore so a pipeline orchestrator can query run status, resume after a
  container restart, and keep a durable audit trail of every
  feature/verdict/override decision — important once this runs unattended
  and nobody is watching the chat UI to notice a failure.
- **A feature store / training hand-off.** Write directly to a feature
  store (Vertex AI Feature Store, or a BigQuery table) instead of a CSV, so
  the pipeline's output is immediately consumable by downstream training
  jobs without a human opening the file.
- **Batch-of-datasets mode.** Accept a manifest (a list of `input`/
  `objective` pairs, or a BigQuery query defining which datasets need
  features this run) so one invocation processes many datasets
  unattended, rather than one chat message per dataset.

None of this requires touching the graph itself — the deterministic control
flow, the safety/leakage checks, and the retry/blacklist logic are already
decoupled from *how* a run gets triggered or *where* the CSV lives. That
decoupling was the actual design goal; the chat UI is just the version of
"trigger a run" that happens to be visible in a browser.

## License
`<your license>`

## Development History

The core idea behind this project predates the hackathon. I had previously
explored the concept in a separate prototype using LangGraph. Everything in
this submission, the orchestration layer, the agents, the prompts, the
safety-override architecture, the GCS integration, and the deployment, was
built from zero during the hackathon Submission Period using Google ADK 2.0
and the required Google technologies, except for two small deterministic
utilities, the AST-based code safety check and a set of pandas auto-fix
helpers, which were adapted from the earlier prototype.
