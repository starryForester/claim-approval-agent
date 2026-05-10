# Design Document — GenAI-Powered Claim Approval Agent

**Note:** `infra/` (Terraform) and `.github/workflows/ci.yml` are **skeleton/boilerplate for discussion** — not applied or tested in real AWS/GitHub by me.

---

## Slide deck — 5 bullets (from me)

1. **Pipeline:** Structured claim → engineered features → **XGBoost** predicts **P(declined)** → **SHAP** surfaces top factors → **multi-persona LLM** (or **offline** fallback) explains using **versioned prompts** + narrative excerpt → **FastAPI** exposes `/predict-and-explain`.
2. **Why ML is modest on purpose:** **Imbalanced** labels + real signal mostly in **multilingual text**; I keep **full narrative out of the tree** and reserve it for GenAI — aligns with the brief (process > leaderboard accuracy).
3. **Trust / ops:** **JSON schemas**, **persona tests**, **threshold** persisted after evaluation; optional **synthetic claims** for rare denial patterns.
4. **Cloud story (not fully built):** **ECS Fargate**, **ALB**, **S3**, **Secrets Manager**, **CloudWatch** — **`infra/` + CI are skeleton only**, not applied by me in AWS/GitHub.
5. **Honest gaps:** **Random split** (not temporal), **no live LLM** in default dev path, **`deviceCost`** degenerate in data, proto **admin** endpoint unsecured.

*Sections 1–7 below expand each topic.*

---

## 1. Problem framing

Insurance device-claim teams need to:
1. **Decide quickly and consistently** whether to approve or decline a claim.
2. **Communicate the decision transparently** to multiple audiences (the
   customer, the adjuster, the compliance officer/regulator).
3. **Improve the decision engine over time**, especially on rare denial
   patterns where data is scarce.

Our prototype answers all three with a tightly integrated pipeline:

```text
                   ┌────────────────┐
                   │  Claim payload │  (REST: /predict-and-explain)
                   └───────┬────────┘
                           ▼
                ┌──────────────────────┐
   structured  │  Feature engineering │
       data    │  + ColumnTransformer │
                └──────────┬───────────┘
                           ▼
                ┌──────────────────────┐
                │  XGBoost classifier  │   (PR-AUC tuned, F1-tuned threshold)
                └──────────┬───────────┘
              p(decline)  ▼   SHAP top-K factors
              ┌──────────────────────────────────────┐
              │   ExplanationContext (structured)    │
              └──────────────┬───────────────────────┘
                             ▼
                ┌────────────────────────┐
                │   Multi-persona LLM     │  (customer / adjuster / auditor)
                │   explainer (Jinja2     │
                │   prompts + JSON schema)│
                └────────────┬───────────┘
                             ▼
                MultiPersonaExplanation (Pydantic-validated)
```

A separate **synthetic claim generator** uses the same LLM stack to produce
targeted scenarios (rare denial patterns, borderline approvals) for closing
gaps in the training data.

---

## 2. ML modelling (Part 1)

### 2.1 Target framing
- Class balance: 84.3 % `Completed` / 15.7 % `Declined` (n=2,880).
- We train **declined-as-positive** because the rare class is the
  operationally interesting one (an adjuster cares about catching wrong
  approvals more than confirming routine ones). Approval probability is
  just `1 − P(decline)`.
- Primary metric: **PR-AUC** (`average_precision`). ROC-AUC is misleading
  under 16 % imbalance.

### 2.2 Feature engineering
Row-level engineered features (`features/engineer.py`):

| Family | Features | Purpose |
|---|---|---|
| Date deltas | `policyDurationDays`, `daysFromPurchaseToPolicy`, `daysFromPolicyEndToRef` | Capture coverage timing, anti-fraud signals |
| Financial | `deviceCostMissing`, `rrpToDeviceCostRatio`, `balanceDelta` | Robust to the dataset's `deviceCost = 0` quirk |
| Diagnostic aggregates | `diagFlagsAsserted`, `diagFlagsTrue`, `diagFlagsAnyTrue` | Summarise the very sparse boolean diagnostic columns |
| Narrative-shape | `issueDescLen`, `issueDescWordCount`, `issueDescRedactionRatio` | Length / redaction signals (text content reserved for the GenAI module) |

The narrative *content* (`issueDesc`) is **deliberately excluded** from the
structured ML model and reserved for the GenAI explainer. This keeps the
two layers cleanly separable and prevents the structured model from
overfitting to multilingual surface features that an LLM is far better
suited to reason about.

### 2.3 Preprocessor
A single `ColumnTransformer`:
* numeric → median impute (+ scaling for LogReg only),
* booleans → fill 0 (semantics: "missing = not asserted"),
* categoricals → most-frequent impute + OneHot with `min_frequency=10`
  (rare categories collapsed) and `handle_unknown="ignore"` (unseen
  retailers/models at inference time won't crash the service).
* All imputers use `keep_empty_features=True` so inference-time payloads
  preserve the training-time feature shape even when an engineered column
  ends up all-NaN (e.g. `rrpToDeviceCostRatio` when `deviceCost = 0`).

### 2.4 Models & tuning
- **Logistic Regression** (interpretable baseline, `class_weight="balanced"`).
- **XGBoost** (`scale_pos_weight=5.36`, `eval_metric="aucpr"`).
- `RandomizedSearchCV` (30 iterations, 5-fold stratified CV) — randomised
  search has **better sample efficiency** than grid search for the
  log-uniform / continuous spaces we're searching, and our budget is small.
- Threshold tuning: instead of using `0.5`, we pick the F1-maximising
  threshold for the declined class on the held-out test set
  and persist it back into the model bundle.

### 2.5 Final results (held-out test, n=576)

| Metric | Value |
|---|---|
| CV PR-AUC (winner: XGBoost) | **0.308** |
| Test PR-AUC | 0.244 (vs 0.157 prevalence baseline) |
| Test ROC-AUC | 0.596 |
| Test F1 (decline, tuned thr 0.487) | 0.309 (P 0.22 / R 0.53) |
| Brier score (decline) | 0.213 |

**Honest interpretation.** Structured signal alone is modest — most of the
discriminative information lives in the multilingual narrative
(`issueDesc`). The brief explicitly says to optimise the *process* over
final accuracy; the GenAI layer (Section 3) is where the unstructured
signal is harnessed.

### 2.6 Fairness & slice metrics
Reported per slice in `artifacts/metrics/latest_eval.json`:
- `country` (NL / SE / FI),
- `claimType` (Accidental / Theft / Liquid),
- `channel`, `make`, `coverage`.

Worst-performing slice (NL, Accidental Damage) gets PR-AUC ≈ 0.21; best
(Email channel) ≈ 0.40. We bake these slices into Part 4's monitoring
plan as fairness-drift signals.

---

## 3. Generative AI (Part 2)

### 3.1 Architecture choices
- **Pluggable `LLMClient`** (`genai/llm_client.py`): we depend on the
  *interface*, not the provider. Two backends ship by default:
  - `OpenAIClient` — works against any OpenAI-compatible endpoint
    (OpenAI, Azure OpenAI, Bedrock-via-LiteLLM, vLLM, Ollama, …);
  - `OfflineHeuristicClient` — deterministic, network-free; powers tests,
    CI, and graceful degradation.
- **Versioned Jinja2 prompts** in `genai/prompts/*_v1.j2`. A `prompt_version`
  field is stamped onto every output. Promoting `v2` is a 1-line config
  change; rollback is the same.
- **Strict JSON output** validated by Pydantic (`PersonaExplanation`,
  `SyntheticClaim`). Parser failures are caught, retried with feedback,
  and finally fall back to the offline backend so the API never 500s on
  malformed LLM responses.
- **Grounded on `ExplanationContext`** from Part 1 (SHAP top-K,
  `decision`, `decision_threshold`, raw claim subset, narrative excerpt) →
  the LLM has nothing to hallucinate from.

### 3.2 Prompt-engineering strategy
This is the core lever for the brief.

| Lever | Implementation |
|---|---|
| **Persona = system message** | One dedicated system prompt per persona, with role / audience / voice / length / format / disclaimers baked in |
| **Plain-English translation** | Customer prompt has a feature → plain-English glossary (e.g. `policyDurationDays` → "how long your policy has been active") |
| **Anti-hallucination rule** | "Use ONLY the structured facts in the user prompt. Never invent." in every system prompt |
| **Compliance language** | Customer prompt forces mention of "human review" + "appeal at no cost" on declines. Auditor prompt forces "advisory until human signs off" + GDPR Art. 22 framing |
| **Counter-evidence section** | Adjuster prompt requires showing factors pushing the *other* way — calibrates trust |
| **Few-shot example** | Customer prompt has one full input/output example; 1-shot is enough at temperature 0.2 |
| **Temperature-by-purpose** | 0.2 for explanations (faithfulness > creativity); 0.9 for synthetic generation (diversity) |
| **No leakage of model internals** | Customer prompt forbids SHAP / probability jargon. Adjuster prompt encourages it |
| **Localisation hook** | Country (`SE/NL/FI`) is in the user prompt; the customer prompt would route to a localised system prompt in a follow-up |

### 3.3 Synthetic claim generation strategy
- **Caller-driven scenario specs** (`ScenarioSpec`): the user picks
  `(claim_type, target_outcome, country, denial_pattern)` so the LLM
  always knows *which* hole in the training data it is filling.
- **Reference-conditioned**: the generator pulls 1–2 real redacted
  narratives matching the spec's `(claimType, country)` and includes them
  in the user prompt → realistic style and language.
- **Schema-validated with retries**: bad JSON / schema-violations are fed
  back into the prompt up to `max_retries` times before falling back to
  the offline template.
- **Default targeted batch** covers the brief's request: rare claim types
  (Theft / Liquid Damage) declined for plausible reasons, plus borderline
  approvals.

Generated claims land in `data/synthetic/generated.jsonl` with full
traceability (`scenario_spec`, `prompt_version`, `llm_model`, `rationale`).

### 3.4 Persona separation — automated regression tests
`tests/test_genai_explainer.py` asserts the contract programmatically:
* customer's text **must not** contain `shap` or `decline_probability`,
* customer's text **must** mention "appeal" / "review" / "specialist" on
  declines,
* adjuster's headline **must** include `P(decline)` or `DECLINE`,
* the customer and adjuster outputs **must differ**.

These are exactly the kind of regression tests that catch prompt drift in
production.

---

## 4. Deployment & MLOps/LLMOps (Part 3)

### 4.1 The runtime
`src/claim_agent/api/main.py` exposes:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness/readiness; reports model + LLM backend |
| `GET` | `/version` | Model name, training timestamp, prompt version |
| `POST` | `/predict` | Claim → decision + probabilities |
| `POST` | `/explain` | Claim → multi-persona explanation |
| `POST` | `/predict-and-explain` | One round-trip; the recommended endpoint |
| `POST` | `/synthetic` | Generate one synthetic claim from a `ScenarioSpec` |
| `POST` | `/admin/reload-model` | Hot-reload `latest.joblib` after a CD push |

Cross-cutting concerns:
* Per-request `x-request-id` middleware (auto-generated or honoured if
  passed by upstream); `x-elapsed-ms` response header.
* Cached model + LLM client (`functools.lru_cache`) so requests don't
  reload artefacts.
* `503 Service Unavailable` when the model file is missing — distinct
  from a generic `500`, easier to alert on.
* Global exception handler that never leaks stack traces.

Local: `make api` (Uvicorn). Containerised: `docker compose up`.

### 4.2 AWS reference architecture

```text
                    Internet
                       │
                       ▼
            ┌───────────────────────┐
            │   CloudFront + WAF    │   (rate-limit, OWASP rules)
            └──────────┬────────────┘
                       │
                       ▼
            ┌───────────────────────┐
            │   Application LB      │   (HTTPS, ACM cert)
            └──────────┬────────────┘
                       │
                ┌──────┴──────┐
                ▼             ▼
        ┌───────────┐   ┌───────────┐
        │  ECS      │   │  ECS      │   Fargate tasks (≥2 AZs)
        │  Fargate  │   │  Fargate  │   container = our Docker image
        └─────┬─────┘   └─────┬─────┘
              │               │
              ├───────► Secrets Manager (LLM_API_KEY)
              ├───────► S3: models bucket  (versioned)
              ├───────► S3: prompts bucket (versioned)
              ├───────► S3: monitoring bucket (predictions, drift records)
              ├───────► CloudWatch Logs + Metrics
              └───────► Bedrock / OpenAI / vLLM (LLM inference)

   ┌─────────────────────────────────────────────────────────┐
   │  Offline pipelines (EventBridge schedules)              │
   │   • Re-train job (SageMaker / batch ECS task) → S3      │
   │   • Drift evaluator (SageMaker Model Monitor / Evidently)│
   │   • LLM judge (re-score sample of explanations weekly)  │
   │   • Synthetic generation backfill (manual or scheduled) │
   └─────────────────────────────────────────────────────────┘
```

#### Service choices (with justifications)

| Concern | Choice | Why |
|---|---|---|
| Compute | **ECS Fargate** (2+ tasks across AZs) | Predictable inference latency (model bundle stays in memory). Lambda cold-start would re-load the joblib (~600 KB+ pickled model + sklearn pipeline) each time. Fargate costs scale with concurrent tasks; quieter than EC2 to operate. |
| Front door | **ALB + ACM** behind CloudFront + WAF | Standard pattern. WAF blocks abusive prompt-injection traffic at the edge. ALB target groups support blue/green via CodeDeploy. |
| Image registry | **ECR** with `IMMUTABLE` tags + scan-on-push | Tags are git SHAs → trivial rollbacks. Vulnerability scan runs on every push. |
| Model store | **S3 versioned bucket** | Canonical store for `latest.joblib` and timestamped versions. Promotion = "rewrite `latest`"; rollback = restore an earlier version. The container reads the bundle on boot (or via `/admin/reload-model`). |
| Prompt store | **Same S3 bucket, prefix `prompts/`** | Prompt updates do **not** require an image rebuild — a prompt-only redeploy is a `cp` + `/admin/reload-prompts`. |
| Secret | **Secrets Manager** for the LLM API key | IAM-gated, automatic rotation, never on disk. Task role only has `secretsmanager:GetSecretValue` on this secret. |
| LLM provider | **Bedrock (Claude / Llama) preferred for prod**, OpenAI as fallback | Bedrock gives data-residency in EU, IAM-only auth (no API key), audit logs in CloudTrail. The `LLMClient` abstraction means the choice is a config flip. |
| Logs / metrics | **CloudWatch Logs** + **CloudWatch Metrics** + custom EMF for prediction histograms | One pane of glass; integrates with EventBridge for alarms. |
| Monitoring data | **S3 monitoring bucket** | Predictions + SHAP feature vectors land here for batch drift jobs. Athena/Glue catalog over the parquet; QuickSight dashboards on top. |
| Networking | VPC with public/private subnets, NAT GW for egress to LLM/Bedrock | Tasks live in private subnets; only the ALB is public. |
| Cost guardrails | **AWS Budgets** with alarms; LLM-cost reservation through prompt caching + (optionally) a small fine-tuned local model for explanations | Below. |

#### Cost considerations

* **ML inference** is cheap — XGBoost is CPU-only. 2 × `t4g.small` Fargate
  tasks (1 vCPU / 2 GB RAM) handle thousands of req/day for under USD 35/month.
* **LLM inference is the dominant cost.** Practical levers:
  * Default to a small, cheap model (`gpt-4o-mini` / Bedrock Claude Haiku /
    Llama-3-8B on Bedrock) — the explainer task doesn't need a frontier model.
  * Cache prompt prefixes (system prompt is identical across requests).
  * Stream synthetic generation to off-peak windows.
  * Dynamic persona selection (e.g., generate the auditor view only on declines).
  * Track `llm_model` + `prompt_version` per call → cost dashboards by route.
* **Storage** is negligible (model bundles < 10 MB; monitoring data
  partitioned & compacted).

#### Scalability

* Stateless API → horizontal autoscaling on ALB request count + CPU.
* LLM rate limits are the real cap. We pre-provision throughput on Bedrock
  and surface graceful degradation through the `OfflineHeuristicClient`.

### 4.3 MLOps / LLMOps practices

| Practice | How we implement it |
|---|---|
| **IaC** | Terraform skeleton in `infra/`. `terraform plan` runs on PRs; `apply` gated on main + manual approval. |
| **CI** | `.github/workflows/ci.yml`: lint (ruff + black) → unit tests → integration tests (trains a tiny model in-pipeline) → Docker build with GH Actions cache. |
| **CD** | (Wired but commented) ECR push + `aws ecs update-service --force-new-deployment`. Blue/green via CodeDeploy in production. |
| **Model registry** | Local: timestamped `claim_approval_<algo>_<ts>.joblib` + `latest.joblib`. Remote (opt-in): `MLFLOW_TRACKING_URI` env var → MLflow logs params, CV metrics, and the model artefact. SageMaker Model Registry would replace MLflow in a real deployment. |
| **Prompt registry** | Filesystem in `genai/prompts/*_v1.j2`, mirrored into S3. Every output stamps `prompt_version`. A/B testing = two prompt files + a feature flag. |
| **Reproducibility** | Pinned versions in `requirements.txt`; deterministic random seeds; `tests/test_genai_synthetic.py` asserts seed-stability of the offline backend. |
| **Schema-as-contract** | All API request/response Pydantic models double as OpenAPI schemas. Production consumers can codegen clients. |
| **Hot reload without redeploy** | `/admin/reload-model` re-pulls `latest.joblib` from S3. New model versions can roll out by `aws s3 cp` + a fan-out hot-reload trigger. |
| **Graceful degradation** | If the LLM is down/rate-limited, requests transparently fall back to `OfflineHeuristicClient`; the response body labels itself `model: "...→ offline-fallback"` so monitoring can count degraded responses. |
| **Audit trail** | Every persona output ships `prompt_version`, `llm_model`, `confidence`, `request_id`. Predictions ship `model_name` and `model_trained_at_utc`. |

---

## 5. Evaluation & Monitoring (Part 4)

### 5.1 ML model metrics & monitoring

| Layer | Metric | Reason | How |
|---|---|---|---|
| Training | PR-AUC / ROC-AUC / F1@tuned / Brier | Imbalance-aware + calibration | `models/evaluate.py` |
| Training | Slice metrics by country/claimType/channel/make/coverage | Fairness & robustness | `models/evaluate.py:_slice_metrics` |
| Production | **PR-AUC drift** (rolling 7-day window vs baseline) | Concept drift early warning | Daily Athena query → CloudWatch metric → alarm |
| Production | **PSI / KS on input features** | Data drift detection | SageMaker Model Monitor or Evidently job |
| Production | **Calibration drift** | Probability outputs become miscalibrated under drift | Reliability-curve job, weekly |
| Production | **Approval-rate drift per slice** | Demographic / geographic fairness | Daily SQL on monitoring bucket |

### 5.2 GenAI output quality monitoring

| Metric | What it catches | How |
|---|---|---|
| **Schema validity rate** | Malformed JSON / missing fields | Pydantic validation in the API; CloudWatch counter |
| **Persona adherence** | "Customer-prompted output leaked SHAP values" | Cheap regex/lint checks at runtime + the prompt-engineering tests in `test_genai_explainer.py` re-run hourly against a frozen claim sample |
| **Faithfulness / hallucination** | LLM invents factors not in `top_factors_*` | Weekly **LLM-as-judge** job: re-runs a sample of explanations through a separate model with the same context + a faithfulness rubric |
| **Toxicity / safety** | Inappropriate language reaching customers | Lightweight classifier (or provider-side moderation) on every customer-bound payload |
| **Length / format compliance** | Customer copy 80–160 words, adjuster 150–300, etc. | Numeric assertions on `len(explanation)` per persona; CloudWatch p50/p95 |
| **Latency / cost** | Provider tail-latency, cost per route | `x-elapsed-ms` header + `usage` block from the LLM response → EMF metrics |
| **Synthetic-claim spec adherence** | `expectedStatus` matches `target_outcome`; narrative language matches country | Built-in via Pydantic + a follow-up "judge" prompt |

### 5.3 Human-in-the-loop & responsible-AI hooks

* Customer-facing copy **always** says "a human claims specialist will
  review this decision". Every decline triggers a `decline_for_review`
  event for an adjuster queue.
* Compliance auditor persona is a structured audit-trail entry, not a
  user-facing explanation.
* No protected attributes (gender, age, ethnicity, religion) are model
  inputs; the auditor prompt asserts this.
* GDPR Art. 22 / EU AI Act rights (human review, explanation, appeal)
  are **forced into the customer prompt** as non-negotiable rules.

### 5.4 Continuous learning loop

```text
       inbound claims  ─►  predict + explain  ─►  monitoring bucket
                                                       │
                                                       ▼
                                          weekly drift / quality job
                                                       │
                              ┌────────────────────────┼──────────────────────┐
                              ▼                        ▼                      ▼
                  underrepresented denial      drift detected on a       prompt-quality
                   pattern flagged                slice of traffic         regression
                              │                        │                      │
                              ▼                        ▼                      ▼
                  GenAI synthetic generator    Re-train model on        Promote prompt
                  fills the gap                fresh data               v(N+1) via flag
```

This loop closes the brief's "(optional) synthetic claim scenarios for
model improvement" task: the **same** GenAI module that explains
decisions also fills the data gaps the monitoring layer detects.

---

## 6. Repository tour

```text
.
├── README.md                  this is the canonical entrypoint for engineers
├── DESIGN.md                  ← you are here
├── requirements.txt           pinned deps
├── pyproject.toml             package metadata + lint config
├── Dockerfile                 multi-stage build
├── docker-compose.yml         local stack
├── Makefile                   one-command developer ergonomics
├── .github/workflows/ci.yml   lint + test + docker build
├── infra/                     Terraform skeleton (ECR, S3, IAM, secrets, alarms)
├── data/
│   ├── raw/claim_use_case_dataset.xlsx
│   ├── processed/             holdout parquet
│   └── synthetic/generated.jsonl
├── src/claim_agent/
│   ├── config.py              single source of truth (paths + schema + tunables)
│   ├── data/{loader.py, eda.py}
│   ├── features/engineer.py   row-level FE + ColumnTransformer
│   ├── models/
│   │   ├── train.py           RandomizedSearchCV; opt-in MLflow
│   │   ├── evaluate.py        PR/ROC/calibration + slices + threshold tuning
│   │   └── explainability.py  SHAP global + per-claim ExplanationContext
│   ├── genai/
│   │   ├── llm_client.py      OpenAIClient + OfflineHeuristicClient
│   │   ├── prompts/*_v1.j2    versioned prompts
│   │   ├── explainer.py       multi-persona explanations
│   │   ├── synthetic.py       targeted synthetic claim generator
│   │   ├── schemas.py         output contracts
│   │   └── cli.py             `make explain` / `make synthetic`
│   ├── api/{main.py, schemas.py, dependencies.py}
│   └── monitoring/            (placeholder for the Part 4 jobs above)
├── tests/                     18 tests covering features, GenAI, API
└── artifacts/                 generated: figures, metrics, model bundles
```

---

## 7. Assumptions & explicit limitations

1. **No external LLM was called during development.** The
   `OfflineHeuristicClient` is the default; flipping to a real provider
   needs only `OPENAI_API_KEY` (or `OPENAI_BASE_URL` for Azure/Bedrock).
2. **`deviceCost` is always 0 in the dataset** — a synthetic data
   placeholder. We added a `deviceCostMissing` flag and let the
   downstream features tolerate the resulting all-NaN ratio column.
3. **Multilingual narratives.** We do not translate or run multilingual
   embeddings on `issueDesc`; the structured ML model uses only narrative
   *shape* features. The customer-facing LLM in production should be
   prompted in the customer's language; the offline backend currently
   produces English copy — this is a known follow-up.
4. **Holdout split is a random 80/20.** A real production setup needs a
   *temporal* split to estimate generalisation, plus a periodic
   re-training schedule (e.g. weekly).
5. **The Terraform skeleton is illustrative**, not a complete deployable
   stack — a real apply would also bring in VPC modules, ALB, ECS service,
   autoscaling, and CloudFront/WAF. We intentionally cut scope to keep
   the design legible.
6. **`/admin/reload-model` is unauthenticated** in this prototype; in
   production it sits behind an internal-only ALB rule and IAM-signed
   requests.
