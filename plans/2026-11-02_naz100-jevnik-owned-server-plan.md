# Nasdaq 100 Jevinik Owned-Server Implementation Plan

## Date and Context

- Date: 2026-11-02.
- Status: proposed; no implementation, account creation, paid requests, or
  deployment is authorized by this document alone.
- Target: [run_naz100_jevnik.py](../run_naz100_jevnik.py).
- Existing regression tests:
  [tests/test_run_naz100_jevnik.py](../tests/test_run_naz100_jevnik.py).
- Local hardware: existing Mac mini, Apple M4, 24 GB unified memory.
- Workload: 100 stocks, one evaluation per stock once each month, for
  12 consecutive months. That is 1,200 stock evaluations across the study.
  The current symbol file contains 101 tickers; budget actual runs from
  the loaded universe, not a hard-coded count of 100.
- User preference: compare direct paid Jev, Gateway paid Jev, and
  open-source local alternatives on equal terms. Use local application
  hosting as the baseline and compare an owned paid deployment.
- Budget: no confirmed accounts, credits, or spending ceiling. Report
  costs in USD per month, distinguish consumption from actual payments,
  and do not assume signup credits fund ongoing production.
- Format guides:
  [August 26 HMA ranking plan](2026-08-26_hma-ranking-plan.md),
  [August 30 reversible refactor plan](
  2026-08-30_autonomous-reversible-refactor-plan.md), and
  [August 3 rank-table mismatch plan](
  2026-08-03_sp500-hma-rank-table-mismatch-plan.md).
  This plan follows their diagnosis, scope guards, behavior-preservation
  rules, phased validation gates, and reversible implementation approach.

## Goal

Produce a working, auditable monthly stock-ranking workflow that does
not depend on somebody else's Railway credentials. The workflow must:

1. Retrieve relevant evidence for each requested ticker.
2. Construct and record the stock-specific state and evaluation questions.
3. Evaluate that state with an explicitly selected decision engine.
4. Validate results before ranking stocks.
5. Preserve the existing CSV, top-seven ranking, equal-dollar allocation,
   whole-share rounding, and residual-CASH holdings format.
6. Expose retrieval failures, model failures, and actual upstream costs.
7. Run on the M4 Mac or an authenticated, user-controlled paid server.

Operational success is not proof of profitable trading. Treat the
probabilities and holdings output as research/advisory results until
prospective forecast validation is complete.

## Problem Statement and Evidence

The existing client posts `{"ticker": "AAPL"}` to:

```text
https://jevinik.up.railway.app/api/analyze
```

The observed server response is HTTP 500 with an AI Gateway
authentication error. Improving the client's error message did not
restore model inference. Changing the URL to another path on that same
deployment will not repair the operator's missing or invalid credential.

[awesome-jev](https://github.com/yibie/awesome-jev) is a directory of
projects, not a runnable server. It identifies the actual application:
[unicodeveloper/jevocks](https://github.com/unicodeveloper/jevocks).
That repository declares the failing Railway site as its homepage.

The published application:

- Runs five Valyu searches per ticker, with up to three results each.
- Summarizes price history and clips evidence excerpts.
- Builds a state containing ticker, UTC as-of date, 30-day horizon,
  and categorized evidence.
- Asks eight questions: price-up probability, overall outlook,
  evidence quality, and five category signals.
- Calls `typesafe-ai/jev` through Vercel AI Gateway.
- Returns `classification.probabilityUp`.
- Logs failed Valyu categories but replaces them with empty lists.
  It proceeds if any evidence exists. Therefore a Gateway error does
  not prove all five searches, including stock prices, succeeded.

See the upstream
[API route](https://github.com/unicodeveloper/jevocks/blob/main/src/app/api/analyze/route.ts),
[retrieval code](https://github.com/unicodeveloper/jevocks/blob/main/src/lib/evidence.ts),
and [classification code](https://github.com/unicodeveloper/jevocks/blob/main/src/lib/classify.ts).
These establish source behavior, not the exact revision on Railway.

## Scope Guard and Required Behavior to Preserve

In scope:

- Configurable client endpoint, timeout, and private-server authentication.
- An owned copy of the Jevinik application outside the PyTAAA worktree.
- Explicit Gateway, direct-TypeSafe, and local decision-provider selection.
- Evidence validation, safe diagnostics, bounded retries, preflight,
  reproducibility metadata, and monthly execution instructions.
- Focused client/server tests and directly related documentation.

Preserve:

- Existing symbol normalization and deduplication.
- CSV columns `date,ticker,probability`; add provenance as a sidecar,
  rather than silently changing the existing CSV contract.
- Descending probability order and ticker-based tie breaking.
- Default capital of $100,000 and top-seven selection.
- Latest available unadjusted closing prices for holdings calculations.
- Whole-share allocation, remaining dollars as CASH, and holdings text.
- No holdings entry after any unresolved ticker failure.
- Existing command remains usable after an explicitly documented
  migration to the owned endpoint.

Out of scope:

- Changing Abacus, HMA, or existing backtest selection/weight logic.
- Wiring this into the daily workflow or modifying
  [run_pytaaa_daily.sh](../run_pytaaa_daily.sh) without separate approval.
- Automatically placing trades or writing holdings into live portfolios.
- Silently substituting a different model, data source, or stale result.
- Claiming local open-source models are TypeSafe's actual Jev.
- Training a new model, renting a GPU, or buying new hardware initially.

## Architecture and Provider Comparison

```text
PyTAAA monthly client
  -> owned /api/analyze application
       -> Valyu: stock prices, company news, industry news,
                 analyst views, and macro risks
       -> validated evidence + fixed as-of date + typed questions
       -> exactly one selected decision provider:
            A. Vercel AI Gateway -> TypeSafe Jev
            B. TypeSafe direct API -> TypeSafe Jev
            C. local /v1/systemone -> independent open-source model
       -> validated classification + evidence/provenance + cost metadata
  -> probability CSV + research sidecar + ranking + advisory holdings
```

The ticker-only `/api/analyze` endpoint and the evidence-based
`/v1/systemone` model endpoint are not interchangeable. Pointing the
Python client's current payload directly at TypeSafe or a local model
server would omit the evidence and questions.

| Route | Model identity | Application location | Model location | Trade-off |
| --- | --- | --- | --- | --- |
| A: Gateway | Actual TypeSafe Jev | Mac or owned host | Paid cloud | Smallest upstream change; extra account and credit layer |
| B: direct | Actual TypeSafe Jev | Mac or owned host | Paid TypeSafe cloud | Avoids Gateway; requires provider integration and tests |
| C1: jevos | Independent model | Mac | Local CPU | Lowest inference expense; API/quality limits need validation |
| C2: Open-Jev 2B | Independent model | Mac | Local CPU or opt-in MPS | More runtime complexity; custom loader and memory checks |

Implement one shared evidence/state path and a small provider switch
inside the upstream classification module. Do not create a generalized
plugin framework or duplicate evidence retrieval for each provider.
Record the actual provider and model version in every result.

### Compatibility and licensing gates

- The Jevinik repository did not advertise a license in the GitHub
  metadata inspected on this date. Confirm its current license and
  permissions before redistributing a fork or operating a shared/public
  service. If permissions are insufficient, build an independently
  authored adapter using documented APIs; do not assume public code
  grants unrestricted reuse rights.
- TypeSafe's Python SDK is MIT licensed. Open-source clients do not
  imply open-source TypeSafe model weights.
- jevos advertises MIT licensing. Review Open-Jev's code, base-model,
  adapter, and data licenses separately.
- Upstream Jevinik uses `experimental_evaluate`; current AI SDK docs
  use `experimental_decide`. Pin the upstream commit and lockfile.
  Test a compatible direct-provider version before changing imports,
  question shapes, or response mapping. Do not combine snippets from
  incompatible SDK releases.
- No verified TypeSafe weight release was found for local inference.
  OpenRouter's Jev Router is a routing product, not established as a
  drop-in typed stock evaluator, and is not a deployment target here.

## Accounts, Subscriptions, and Credentials

### Account matrix

| Account/service | Gateway route | Direct route | Local-model route |
| --- | --- | --- | --- |
| GitHub account for source access/private remote | Useful; free account sufficient | Same | Same |
| Valyu account and stock-source entitlement | Required | Required | Required |
| Vercel account and paid Gateway credits | Required for sustained model access | Not required | Not required |
| TypeSafe account/API credential | Not normally needed with Gateway-managed credentials | Required | Not required |
| Railway account | Only for paid application hosting | Same | Not needed for local baseline |
| Hugging Face account/token | Not required | Not required | Public downloads may work anonymously; account useful for access/rate limits |
| GitHub Copilot subscription | Optional coding assistance only | Same | Same |

Copilot does not pay for Valyu, TypeSafe, Gateway, or rented hardware.
It also does not execute locally downloaded model weights on GitHub's
servers as part of the user's existing subscription. No incremental
Copilot subscription is required for this workflow.

### Valyu signup and stock-source access

1. Create an account at [platform.valyu.ai](https://platform.valyu.ai/).
2. Inspect billing and
   [the data-source catalogue](https://platform.valyu.ai/data-sources).
3. Create a dedicated server API key. Store it as `VALYU_API_KEY`;
   never expose it through a `NEXT_PUBLIC_` variable.
4. Confirm `valyu/valyu-stocks` access, plus `news` and `web` searches.
   Run one small stock-source query and inspect actual prices, dates,
   result identity, transaction ID, and cost.
5. Use free credits for the pilot only. Current docs advertise
   $10 signup credit, or $20 with a company email, expiring after
   12 months. These are one-time amounts, not monthly allowances.
6. For sustained original-source operation, select the $29/month
   "Ridiculously Cheap" plan, which lists market-price access.
   Do not assume the no-subscription web/news tier includes stock prices.
7. Initially leave auto-top-up disabled. Set a key spend cap and
   monthly usage limit in the dashboard. Check that the cap comfortably
   permits the measured batch; insufficient balance returns HTTP 402.
8. Confirm source-specific entitlements in the actual account before
   enabling the full batch. If the stock dataset requires different
   commercial terms, revise the budget and stop for approval.

The published $99/month plan adds SEC filings and economic datasets.
The original application does not require those proprietary sources:
its macro evidence is web search and SEC filings are disabled.
The $499/month plan and enterprise agreements are unnecessary initially.

### Vercel AI Gateway signup

1. Create a Vercel account and select the intended team/workspace.
2. Open AI Gateway in its dashboard; create a dedicated API key.
3. Confirm that `typesafe-ai/jev` is available to the account.
4. Store the key as `AI_GATEWAY_API_KEY` on the owned application.
5. Inspect Gateway credits, smallest permitted purchase, credit expiry,
   and payment-processing fees before paying. Current public pricing
   does not establish a minimum top-up amount; record it from checkout.
6. Buy only the required credit balance after approval. Do not count
   free-tier credit as guaranteed Jev access: free models are a subset
   of the full catalogue, and buying credits removes the free allowance.
7. Set a project/key budget; leave auto-top-up and paid observability
   add-ons off initially.
8. Keep the selected engine Jev. The upstream optional `llm` engine
   uses a generative model such as GPT-5 and is excluded from this budget.
   No GPT-5 call or GPT-5 entitlement is necessary for the Jev-only path.

A paid Vercel application-hosting subscription is not needed merely
to call Gateway from the Mac or a separate hosting provider. Do not buy
Vercel Pro just to obtain this model without checking account requirements.

### TypeSafe direct signup

1. Create an account at [console.typesafe.ai](https://console.typesafe.ai/).
2. Create a dedicated key under
   [API keys](https://console.typesafe.ai/keys).
3. Verify billing activation, minimum payment/top-up, any account fee,
   credit expiry, and rate limits in the account. Those minimums were
   not established by the public model-pricing page.
4. Confirm accessible models with the authenticated model-list API.
5. Use a pinned version such as `jev-1.14.0` if supported by the chosen
   integration; otherwise log the version resolved by `jev-latest`.
6. With the direct JavaScript provider, use `TYPESAFE_AI_API_KEY`.
   With the official Python SDK, use `TYPESAFE_API_KEY`.
   These are distinct library environment-variable conventions,
   not two different subscriptions.
7. Set spending/rate controls where available and perform one typed
   evaluation with a deliberately bounded state.

### Credential storage and separation

Keep model and Valyu secrets in the application's ignored `.env.local`
for local operation, and in the hosting provider's secret variables
for paid operation. Production start scripts must actually load these
variables; do not assume a terminal export reaches macOS launchd.

The Python client needs only the application endpoint and, for an
authenticated server, a separate `JEVNIK_API_TOKEN`. It does not need
the upstream Valyu or model keys. Define that token in Phase 2; it is
not an existing upstream feature.

Use one provider at a time:

```text
Gateway: VALYU_API_KEY + AI_GATEWAY_API_KEY
Direct:  VALYU_API_KEY + TYPESAFE_AI_API_KEY
Local:   VALYU_API_KEY + local model base URL
Hosted:  the selected combination above + JEVNIK_API_TOKEN
```

Do not put keys in CLI arguments, JSON committed to Git, diagnostics,
CSV files, or request logs. Redact upstream errors before recording or
returning them. Rotate/revoke keys if exposed.

## Hardware and Server Setup

### Local application with paid model inference

The existing M4/24 GB Mac is ample for a Node application plus this
Python client. No local GPU inference or extra hardware is required.
Planning allowance, not measured usage: 1-2 GB application/runtime RAM
and 5-10 GB free disk for source, dependencies, build output, and logs.
Allow additional disk for evidence snapshots according to provider terms.

Use an upstream-supported current Node LTS, at least Node 20.9, npm,
Git, and the project's existing uv-managed Python 3.11+ environment.

Initial setup, to execute only during implementation:

```bash
cd /Users/donaldpg/PyProjects
git clone https://github.com/unicodeveloper/jevocks.git jevocks-owned
cd jevocks-owned
git rev-parse HEAD
npm ci
cp .env.example .env.local
```

Pin the reviewed commit before installing. Edit `.env.local` with the
chosen keys; never commit it. Route A can first smoke-test the upstream
application without provider changes:

```bash
npm run dev -- --hostname 127.0.0.1 --port 3000
```

For recurring use, build and start a production process:

```bash
npm run build
npm run start -- --hostname 127.0.0.1 --port 3000
```

Development and production commands are alternatives, not simultaneous
servers on the same port. Check readiness and a real ticker before
running the full universe. Local replacement URL:

```text
http://127.0.0.1:3000/api/analyze
```

Phase 2 adds an inexpensive readiness/preflight endpoint. The existing
homepage alone does not prove upstream credentials are valid.
The direct and local provider routes require Phase 2 changes before
they can use this production command.

### Local model alternatives on M4/24 GB

| Candidate | Published implementation | M4 planning envelope | Required validation |
| --- | --- | --- | --- |
| jevos-v5 | macOS arm64 binary, OpenVINO INT8; GGUF also available | Published runtime about 1-1.4 GB; reserve 2-4 GB RAM and 3 GB disk | All eight typed questions, context handling, real evidence, probability validity |
| Open-Jev 2B | Custom Python loader, scalar head, adapter; CPU or opt-in MPS | Reserve 12-16 GB unified-memory headroom and 15-25 GB disk; estimate, not measured M4 requirement | Actual Metal engagement, peak memory, no hidden CPU fallback, numerical/task checks |
| Open-Jev 9B | Larger adapter/base model with a GPU-oriented recipe | Not a default target on a 24 GB Mac; float32 weights alone would exceed memory | Separate feasibility study, not required to deliver this plan |

The jevos release inspected now is v5; the previously discussed v4
model card is older. Pin matching binaries and model files and verify
the published SHA-256 values. Use the Mac arm64 archive, not the Linux
example command. Its published latency benchmarks are not M4 benchmarks.
Readiness is available at `/health`; model service defaults to:

```text
http://127.0.0.1:8017/v1/systemone
```

For Open-Jev, start with the released 2B package, not 9B. Use a separate
uv environment outside PyTAAA, pin loader/base/adapter revisions, and
install only after reviewing its manifest. Follow the
[deployment guide](https://github.com/Zefan-Cai/Open-Jev/blob/main/docs/deployment.md),
adapting its Python commands to `uv run python` and its dependency
installation to uv; do not install Linux CUDA wheels on macOS.

The documented MPS path uses `JEV_TORCH_DTYPE=float32`, `--device mps`,
batch size 1, max length 4096, and no prefix cache. MPS 4/8-bit
bitsandbytes loading is not supported by that recipe. Leave
`PYTORCH_ENABLE_MPS_FALLBACK` unset so unsupported operations are explicit.
Run the project's MPS engagement checker and memory measurements.
Documented model endpoint:

```text
http://127.0.0.1:8791/v1/systemone
```

These services supply decisions, not stock retrieval. Keep the owned
Jevinik application in front of them. Validate TypeSafe-compatible
response mapping, especially choice and score outputs; yes/no
compatibility alone is insufficient for the application's eight questions.

Open-Jev's 4096-token per-candidate limit can be smaller than the
original evidence state. Reject overlength input rather than silently
truncating it. For cross-provider comparison, create one documented
compact-state variant that fits every selected engine, including
question/candidate overhead, and replay that same variant everywhere.
Keep full-evidence paid runs labeled separately. Local-model calibration
and predictive quality are not inherited from the commercial Jev.

### Owned paid application server

Use a new user-controlled Railway project as the initial hosted
comparison. This replaces the other operator's URL even though the
hosting company remains Railway. If a different company is required,
obtain a current small-VM quote and carry over the same HTTPS,
authentication, process, and upstream-access requirements.

1. Create a Railway account; review trial and Hobby billing.
2. Use a private remote for permitted modifications, or the licensing
   alternative described above. Connect only the intended repository.
3. Deploy the reviewed Node application with `npm ci`, `npm run build`,
   and a start command that listens on the platform's `PORT` and
   `0.0.0.0`. Local loopback-only binding is not correct inside the
   hosted service.
4. Configure Valyu and the selected model credential as server secrets.
   Set the dedicated application bearer token.
5. Create a generated HTTPS domain; no custom domain purchase is needed.
6. Confirm `/health` readiness, then use authenticated `/api/analyze`
   for one ticker. The domain in the client must be the newly created
   service's domain, not the original `jevinik` domain.
7. Configure resource limits, spend alerts, persisted logs, and an
   application request limit. Verify any sleep/cold-start behavior
   against the client's startup timeout.
8. Keep evidence/run records on the Mac for the baseline. Hosted
   container disk is not durable; if server-side persistence is needed,
   configure a volume or object store and budget it explicitly.
9. Record the deployment revision and rollback procedure.

Initial sizing estimate: one replica, 0.5-1 GB actual resident memory,
small average active CPU consumption, no GPU. Measure build/runtime
memory before enforcing limits. Do not attempt to put Open-Jev 2B on
this small hosted application service. The hosted comparison budget
below is for paid cloud inference, not hosted local-model weights.

A cloud application cannot call `127.0.0.1` on the Mac. For local-model
routes, keep the application on the Mac; do not open the home network
or expose a model server simply to connect it to Railway.

## Monthly Cost Model

### Assumptions and pricing boundary

All estimates below are USD per month for the same once-monthly
100-stock workload repeated for 12 months. No annual dollar totals
are used. Prices were checked on 2026-11-02 and require confirmation
at account activation.

- 100 ticker requests/month.
- Five Valyu Search calls/ticker: 500 calls/month before retries.
- Up to three results/call: 300 stock-price results plus 1,200
  web/news results/month.
- One model request/ticker, with eight questions in that request.
  Do not multiply the model-call count by eight.
- Paid Jev input-token scenarios: 5,000 or 15,000 billed tokens/ticker.
  These are planning estimates; measure the provider-reported usage.
- Budget 25% extra consumed credits/tokens for bounded retries and
  incidental smoke tests. Provider-specific billing may differ on
  failures; count reported charges, not attempted calls alone.
- Paid model pricing: $0.042/million input tokens; output tokens free.
- Exclude taxes, unknown account minimums, payment fees, labor, existing
  internet service, and existing hardware acquisition from known totals.
- Existing Copilot expenditure is outside the incremental budget.

### Valyu consumption versus subscription payment

Current [Valyu pricing](https://docs.valyu.ai/pricing.md) charges per
returned result, not a flat per-query fee:

| Evidence | Results/month | Credits/result | Credits/month |
| --- | ---: | ---: | ---: |
| Stock prices | 300 | 0.96 | 288 |
| Company and industry news | 600 | 0.10 | 60 |
| Analyst and macro web evidence | 600 | 0.10 | 60 |
| Total before allowance | 1,500 | Mixed | 408 |
| Total with 25% allowance | 1,875 equivalent | Mixed | 510 |

PAYG converts $10 to 1,600 credits:

```text
408 credits/month / 1600 * $10 = $2.55/month consumed-value equivalent
510 credits/month / 1600 * $10 = $3.19/month with allowance
```

Those are NOT the ongoing invoice for the original stock-source
workflow. Stock-price access is listed on the $29/month plan:

| Valyu option | Actual subscription/payment basis | Relevant access |
| --- | --- | --- |
| No subscription | $0/month recurring; $10 minimum top-up when needed | Web/news, not guaranteed ongoing stock-price access |
| Ridiculously Cheap | $29/month, includes 5,000 monthly credits | Original stock-price workflow; expected 510 credits is 10.2% of allowance |
| Comfortably Pro | $99/month, includes 18,000 credits | Only if SEC/economic proprietary sources are intentionally added |
| Serious Business | $499/month, includes 100,000 credits | Not required |

Do not add the $3.19 consumption equivalent to the $29 subscription.
Consumption is covered by its allowance. At the $29 plan's included
credit ratio, 510 credits represent about $2.96/month of included value,
but the actual subscription still costs $29/month.

Monthly credits reset rather than accumulating. Subscribe in every
month that needs ongoing stock-source access; a single subscription
month does not grant a year's source access. Across 12 runs the base
workload uses 4,896 credits, but that count does not override monthly
plan/access rules. Signup credits may reduce initial payments; do not
rely on them in steady-state estimates.

### Paid Jev inference consumption

| Token scenario | Tokens/month | Model usage/month | With 25% allowance/month |
| --- | ---: | ---: | ---: |
| Compact paid state | 500,000 | $0.021 | $0.02625 |
| Larger paid state | 1,500,000 | $0.063 | $0.07875 |

Round the allowance-inclusive inference budget to $0.03-$0.08/month.
Gateway's public catalogue and TypeSafe's direct pricing list the
same token rate. Gateway reports no token markup/platform fee.

These are consumption estimates, not a promise of a three-cent
monthly invoice. Let `P` be the minimum actual model-credit purchase
and `F` any recurring account fee confirmed at signup:

```text
normalized monthly cash requirement =
  F + (credit purchases needed across the 12-month schedule / 12)
    + monthly-normalized payment fees
```

Confirm expiry and whether unused balances survive the 12-month study.
Do not invent `P` or assume TypeSafe/Gateway has no minimum. In the
purchase month, cash outlay may exceed consumed usage substantially.
No extra GPT-5 generation cost is included.

### Application hosting and electricity

| Component | Monthly estimate | Basis |
| --- | ---: | --- |
| Local application hosting | $0 incremental hosting fee | Existing M4 Mac |
| Local electricity | $0.01-$0.10 | Assumption: 25-100 W incremental draw for 1-4 hours/month, electricity $0.25/kWh; measure actual draw/runtime |
| Owned Railway Hobby floor | $5 | Includes $5 monthly resource usage |
| Owned Railway example | About $6.02 | 0.5 GB RAM * $10 + 0.05 average active vCPU * $20 + 0.4 GB egress * $0.05 |
| Owned Railway planning range | $5-$12.05 | Floor through approximately 1 GB RAM and 0.1 average active vCPU, plus small egress; estimate, not a quoted fixed tier |
| Railway Pro | $20 minimum | Not needed for this single-user baseline |

Railway RAM and CPU rates above are monthly-equivalent rates for
actual metered use, not provisioned CPU limits. Hobby bills the larger
of $5 and metered usage after its included allowance, not $5 plus the
full resource example. Recheck the invoice formula in the account.
Volumes, if used, are currently $0.15/GB-month; optional object storage
is $0.015/GB-month. Neither is included in the no-persistence baseline.

The electricity estimate assumes starting/stopping the process around
the batch. An always-on Mac purchased or kept awake solely for this
project would require a different monthly electricity estimate.

### Compared monthly totals

These are known recurring charges plus estimated consumption, before
tax, unconfirmed model minimums/fees, and optional storage:

| Deployment/model route | Valyu/month | Model consumption/month | Application hosting/month | Known subtotal/month |
| --- | ---: | ---: | ---: | ---: |
| Local app + Gateway Jev | $29 | $0.03-$0.08 | $0 | $29.03-$29.08 |
| Local app + direct Jev | $29 | $0.03-$0.08 | $0 | $29.03-$29.08 |
| Local app + jevos | $29 | $0 hosted inference | $0 | $29 |
| Local app + Open-Jev 2B | $29 | $0 hosted inference | $0 | $29 |
| Owned Railway + Gateway Jev | $29 | $0.03-$0.08 | $5-$12.05 | $34.03-$41.13 |
| Owned Railway + direct Jev | $29 | $0.03-$0.08 | $5-$12.05 | $34.03-$41.13 |

Add estimated $0.01-$0.10/month electricity to local routes.
For paid hosted routes, the current resource example yields about
$35.05-$35.10/month before unknown model payment constraints.

The local models save little money at this workload because Valyu's
source-access subscription dominates. Their main benefits are local
inference control and independence, not a large reduction from
$29/month. Local alternatives are not completely offline while Valyu
retrieval is still used.

### Explicit lower-cost data-source variant

If the $29 subscription is unacceptable, a separate, clearly flagged
variant can use existing HDF5/yfinance prices instead of proprietary
Valyu stock prices, retaining the four web/news categories:

- 400 searches/month, up to 1,200 web/news results.
- 120 credits/month, or 150 with the 25% allowance.
- PAYG consumption: $0.75/month base or about $0.94/month with allowance.
- A single 1,600-credit top-up covers 1,440 base credits over the study,
  but not 1,800 allowance-inclusive credits. Ignoring signup credits,
  normalized top-up cash is about $0.83/month base or $1.67/month if
  two minimum top-ups are needed within the schedule.
- Paid model usage, if selected, adds $0.03-$0.08/month, subject to its
  own unconfirmed purchase minimums. Local model usage adds no cloud fee.
- Top-up timing and 12-month expiry must be checked.

This is not original-source parity. It changes price evidence,
coverage, adjustment semantics, licensing, and reliability. Obtain
approval and validate it separately; never activate it automatically
when Valyu stock access fails. Do not assume yfinance offers a
production SLA or unrestricted data redistribution rights.

For 101 actual tickers, multiply variable result/token consumption
by 1.01. Fixed subscriptions remain unchanged while usage fits
their allowances.

## Phased Implementation and Validation Gates

### Phase 0 - Baseline, licensing, and account feasibility

Prerequisites: none.

Tasks:

- Preserve current client/tests and unrelated worktree changes.
- Record upstream application commit, lockfile, and license status.
- Confirm Valyu stock entitlement and all account minimums.
- Select one engine for each batch; prepare all comparison engines
  without silently routing between them.
- Capture current CSV/ranking/holdings behavior with existing tests
  and deterministic fixtures. Do not run a daily production workflow
  merely to validate this isolated adapter.
- Define a non-secret run record: run ID, UTC as-of date, ordered
  symbol list/hash, source settings, prompt/state schema version,
  provider/model revision, and output directory.

Gate:

- [ ] Permission and source-entitlement questions resolved.
- [ ] Actual monthly subscriptions and minimum purchase terms recorded.
- [ ] User approves any purchases and the initial production engine.
- [ ] Baseline behavior and fixtures preserved.

### Phase 1 - Local upstream smoke test and configurable client

Prerequisite: Phase 0; Gateway account required for unmodified smoke test.
If the initial approved route is direct/local, perform its model smoke
test in Phase 2 instead of buying Gateway credits solely for this phase.

Client changes planned:

- Add `--api-url` with `JEVNIK_API_URL` environment fallback.
- Explicit precedence: CLI, environment, local default.
- Intentionally migrate the default to
  `http://127.0.0.1:3000/api/analyze`; document the behavior change.
  Retain the old URL only as an explicit opt-in, not a fallback.
- Add a finite positive request-timeout setting and an optional
  application bearer token read from the environment.
- Validate HTTP/HTTPS scheme; permit plaintext HTTP only for local
  loopback. Avoid sending credentials across redirects.
- Retain upstream error context while redacting secrets.
- Update the test that currently asserts the original Railway default.
- Keep model/provider selection on the server; do not spread upstream
  account secrets into Python.

Run a single-ticker smoke test:

```bash
curl --fail-with-body http://127.0.0.1:3000/api/analyze \
  -H "Content-Type: application/json" \
  --data '{"ticker":"AAPL","decisionEngine":"jev"}'
```

Future client invocation, after implementing the new option:

```bash
cd /Users/donaldpg/PyProjects/worktree2/PyTAAA
PYTHONPATH=$(pwd) uv run python run_naz100_jevnik.py \
  --api-url http://127.0.0.1:3000/api/analyze
```

Gate:

- [ ] Valid ticker yields a finite probability in [0, 1].
- [ ] Response ticker matches request, not another result.
- [ ] CLI/environment precedence, timeout, and bearer auth tested.
- [ ] Missing/invalid model key remains a visible failure.
- [ ] Existing ranking/holdings fixtures remain unchanged.

### Phase 2 - Provider integration and evidence integrity

Prerequisite: Phase 1 client plumbing and Phase 0 account/license gate.

Owned-server changes:

- Keep one retrieval function and one state/question builder.
- Add a server environment setting selecting `gateway`, `typesafe`,
  or `local`; validate only that provider's required credentials.
- Preserve Gateway's original call initially.
- Implement direct TypeSafe with a model instance, not a Gateway model
  string. Pin/test the compatible provider package and API version.
- Implement local TypeSafe-compatible access with an explicit trusted
  base URL and actual model-version logging.
- Disable the optional generative `llm` route for the initial deployment
  or return a clear unsupported-engine error. Do not let it bypass cost
  controls or substitute a different model.
- Normalize answers into the existing classification shape. Validate
  finite probabilities, score ranges, expected question keys, and
  complete category signal dictionaries.
- Add `/health` for local process readiness, selected provider,
  revision, and required-variable presence, without returning secrets.
- Add a deliberate protected upstream preflight: provider credentials
  first, then small Valyu stock/news/web probes. Health itself must
  not make billable calls on every check.
- Return structured stage/error codes and appropriate HTTP errors for
  missing keys, invalid keys, source access, insufficient credit,
  rate limits, empty evidence, and bad model output.

Evidence policy, proposed production default:

- No failed search category may silently count as success.
- Require usable stock-price evidence before inference and verify the
  requested security, price series ordering, and coverage.
- Treat an empty successful news search differently from a failed
  search; record it explicitly. Require at least one usable non-price
  evidence item overall and label empty categories.
- Require latest price evidence within seven calendar days of the
  fixed run date; flag exchange-calendar/holiday exceptions rather
  than quietly accepting older data.
- Apply a 30-day publication window to news/web queries as in upstream
  behavior. Flag missing publication dates as unknown, not recent.
- Verify returned content relevance, especially ambiguous tickers.
  Use approved company-name/exchange metadata if ticker-only queries
  are ambiguous; log that query-template version change.
- Persist per-category query, result count, source, retrieval status,
  time, `tx_id`, and `total_deduction_dollars`.
- Persist compact state and all stock-specific questions where source
  terms allow; otherwise preserve metadata/hashes and document limits
  on exact replay. Do not publish licensed snippets.

Gate:

- [ ] AAPL and ABNB produce distinct, correctly labeled states/questions.
- [ ] Failing stock access or a failed category stops that ticker.
- [ ] Empty-but-successful news categories are visible, never invented.
- [ ] All eight question types map correctly for each selected engine.
- [ ] Direct/local operation does not depend on a Gateway credential.
- [ ] No authentication test proceeds to 100 billable retrievals.

### Phase 3 - Local-model feasibility and fair comparison

Prerequisite: Phase 2 shared state and typed contract.

Tasks:

- Pin and verify jevos Mac arm64 binary/model assets.
- Pin Open-Jev 2B loader, adapter, and exact base revision.
- Use one loopback model process at a time; close heavy competing
  applications during memory measurements.
- Check health, actual inference, context overflow behavior, memory,
  wall-clock time, and typed probability validity on the M4.
- Validate MPS explicitly; a successful import is not proof of Metal
  execution or adequate memory.
- Replay the same saved compact evidence for all candidate engines.
  Do not query Valyu again per model for the comparison.
- Label model variants and state compression changes independently.
  Report probability/ranking differences rather than imposing equality
  between independent models.

Gate:

- [ ] Both feasible local candidates tested on actual hardware or
  explicitly marked blocked with concrete runtime evidence.
- [ ] No silent truncation or execution-backend fallback.
- [ ] Output contracts pass for yes/no, all choices, and both scores.
- [ ] Pilot cost, latency, memory, and engine identity recorded.
- [ ] Production engine chosen explicitly; no automatic local fallback.

Paid-route delivery must not be blocked indefinitely by optional MPS
issues. A blocked local candidate remains a documented comparison
result, not a reason to claim it works.

### Phase 4 - Complete monthly batch and failure containment

Prerequisite: Phase 2 and a selected validated engine; Phase 3 only
required when that engine is local.

Tasks:

- Begin with three tickers, then ten, then the complete actual universe.
- Perform credential/source preflight before the large batch.
- Keep ticker requests sequential initially; five searches inside one
  ticker remain parallel. Respect rate limits and bounded timeouts.
- Abort the batch on global credential, billing, or entitlement failure.
  Do not repeat that failure against all 101 tickers.
- Retry only transient failures, respecting `Retry-After`, with at
  most one application-level retry. Audit SDK retry defaults to avoid
  multiplicative retries and duplicated charges.
- Save accepted results incrementally and atomically in a run sidecar.
  Keep failure details so a interrupted run is diagnosable.
- Allow explicit same-run resume only when as-of date, ticker universe,
  state/prompt version, source policy, and provider/model match.
  Reuse compatible saved evidence to avoid unnecessary paid searches.
- Never silently merge a different month's run or provider's results.
- Write the existing CSV even after a partial run, mark it incomplete
  in its sidecar, return a failure exit code, and suppress holdings.
- Confirm price failures during the final holdings step also prevent
  a success exit. Keep advisory output, not automated execution.

Gate:

- [ ] Exactly one accepted result per requested unique ticker.
- [ ] Full successful batch generates expected CSV and top-seven text.
- [ ] Any unresolved ticker prevents holdings.
- [ ] Global auth failure aborts before full-universe retrieval.
- [ ] Interrupted/resumed fixtures prove no duplicate accepted results.
- [ ] Measured credits/tokens and elapsed time replace budget assumptions.

### Phase 5 - Optional owned hosted deployment

Prerequisites: Phase 4 working locally, permission gate, and approved
hosting charges. This phase is independent of local model feasibility.

Tasks:

- Deploy the selected paid route using the owned-server instructions.
- Enforce bearer authentication before upstream queries.
- Require HTTPS and refuse unauthenticated analysis requests.
- Apply a single-user concurrency limit and request/spend controls.
- Protect diagnostics; do not expose full evidence or key state publicly.
- Test cold start, client timeout, production env loading, and persistence.
- Set the client URL through config/environment rather than source edits.
- Replay a fixed fixture locally and on the hosted adapter, then perform
  one authenticated live ticker with the approved spending allowance.

Gate:

- [ ] Unauthorized request triggers zero Valyu/model calls.
- [ ] TLS/domain/readiness and authenticated live analysis verified.
- [ ] Same fixture yields equivalent normalized application output.
- [ ] Actual resource bill forecast fits the approved monthly budget.
- [ ] Rollback revision and secret rotation procedure recorded.

### Phase 6 - Monthly operations and forecast validation

Prerequisite: Phase 4, plus Phase 5 only if hosting remotely.

Tasks:

- Run once on an agreed monthly trading-calendar date after the latest
  daily close is available. Save explicit UTC as-of and price timestamps.
- Freeze the study's horizon semantics: 30 calendar days, not silently
  30 trading sessions. Choose the first available market close on/after
  the target date for measuring the future outcome.
- Preflight, capture the universe, execute, reconcile charged usage,
  and review completeness before using the holdings suggestion.
- Use a lock to prevent duplicate scheduled batches. Optional macOS
  launchd scheduling must load endpoint/token variables explicitly and
  account for sleep/wake. Do not reuse the existing daily script.
- Keep monthly manifest, CSV, permitted evidence snapshots, errors,
  provider/model revision, and cost ledger.
- Reconcile account spend and remaining balance each month; check
  subscription renewal, source access, and any credit expiry.
- Stop local services after a batch unless explicitly kept running.
- Collect subsequent realized outcomes without future leakage.
  Document split/dividend adjustment policy and benchmark baselines.
- Track Brier score, calibration bins, ranking performance, and a
  simple benchmark using identical dates. Include turnover and
  transaction-cost assumptions for any portfolio comparison.

The 1,200 forecasts have cross-stock and overlapping-date dependence.
Twelve monthly batches are not 1,200 independent experiments and may
not establish stable calibration. Historical searches also do not
guarantee point-in-time market evidence. Do not backfill modern news
into an old forecast and call it a valid backtest.

Gate:

- [ ] Twelve monthly manifests and completeness/cost reviews retained.
- [ ] Every forecast tied to its model, evidence policy, and timestamps.
- [ ] No unexplained repeated batch, live trade, or hidden provider change.
- [ ] Research results separated from operational success claims.

## Test and Verification Plan

Start with existing focused Python tests:

```bash
PYTHONPATH=$(pwd) uv run pytest tests/test_run_naz100_jevnik.py
```

Extend that file for:

- Endpoint precedence and intentional local default.
- Timeout validation, loopback/HTTPS restrictions, and auth headers.
- Missing/malformed probability, booleans, NaN/infinity, and bounds.
- Wrong response ticker, malformed JSON, and non-object responses.
- Structured upstream errors, redaction, global fail-fast, and retries.
- Partial batch, atomic save, compatible/incompatible resume.
- Existing ranking, cash, share rounding, and output contract.

In the owned application, use its existing build/lint tooling and add
the smallest suitable focused test runner only if none is configured:

- Assert exact stock-specific Valyu queries and model questions.
- Mock each category's success, empty, denied, stale, and transient cases.
- Assert auth/preflight failures happen before expensive retrieval.
- Assert provider mapping for all eight questions.
- Ensure protected routes reject unauthenticated calls before upstream use.
- Confirm secrets never appear in logs or saved output.

Use fixture replay for deterministic regression. Live model answers
can change and should not be asserted equal to a hard-coded probability.
Paid integration tests are opt-in, not ordinary pytest fixtures.

Before a production engine is accepted, verify the exact workflow:
real evidence for multiple tickers, actual model inference, valid
classification, complete CSV, and unchanged holdings formatting.
Build success, health success, and a mock probability are insufficient.

## Files to Change During Implementation

| Location | Planned change |
| --- | --- |
| [run_naz100_jevnik.py](../run_naz100_jevnik.py) | Configurable owned endpoint, safe auth/timeout, validation, fail-fast and run bookkeeping |
| [tests/test_run_naz100_jevnik.py](../tests/test_run_naz100_jevnik.py) | Focused regression and batch failure tests |
| Owned Jevinik `src/lib/classify.ts` | Small explicit provider selection and normalized outputs |
| Owned Jevinik `src/lib/evidence.ts` | Category status, freshness/identity validation, charge metadata |
| Owned Jevinik `src/app/api/analyze/route.ts` | Auth, preflight integration, stage-specific errors |
| Owned Jevinik health/preflight routes | Minimal readiness and protected upstream verification |
| Owned Jevinik package manifest/lockfile | Compatible direct-provider dependency and focused tests |
| Owned Jevinik ignored env file and tracked example | Secret values only in ignored file; placeholders/settings in example |
| Related usage documentation | Migration, startup, accounts, costs, recovery and monthly runbook |

Do not copy the whole Node application into PyTAAA or alter its Python
dependencies simply to host a JavaScript service. If implementing a
Python-only adapter later, use existing shared configuration/logging
patterns and uv-managed manifest changes; do not maintain two competing
retrieval implementations.

## Reversible Implementation and Rollback

- Work on a dedicated implementation branch after checking the dirty
  worktree. Never discard unrelated user changes.
- Keep client, owned-server, and provider integrations as small coherent
  changes with focused passing gates.
- Record upstream and local commits, model assets, and lockfiles.
- Roll back only this task's commits/configuration with explicit approval;
  no destructive reset or broad directory cleanup.
- Keep the previous working owned deployment revision available.
- Switching engines requires an explicit new run, not silent mid-batch
  fallback. A known-broken public endpoint is not a safe rollback.
- If paid account/source access is unavailable, stop before the batch
  and leave a clear blocked status; never fabricate a probability.

## Decision Checklist and Follow-up Items

- [ ] Confirm the upstream application license or choose independent code.
- [ ] Confirm actual Valyu stock entitlement and $29/month access.
- [ ] Confirm direct-TypeSafe and Gateway minimum payment/expiry terms.
- [ ] Approve trial purchases and a monthly budget before execution.
- [ ] Select the initial production engine after shared-state comparison.
- [ ] Decide whether the alternative HDF5/yfinance price path is in scope.
- [ ] Choose local-only operation or approve owned paid hosting.
- [ ] Agree on monthly date, holiday behavior, and evidence-retention rules.
- [ ] Measure actual M4 memory, inference duration, tokens, and Valyu costs.
- [ ] Update budget assumptions after the ten-stock pilot.

Recommended first operational milestone: a local owned application,
real Jev through either approved paid route, and three verified ticker
results. Compare both paid routes and both feasible local alternatives
on the same saved evidence before selecting the monthly production
engine. Source access, not model tokens, is the main budget decision.

## Sources and Verification Boundaries

Sources accessed 2026-11-02:

1. [Actual Jevinik source and setup](https://github.com/unicodeveloper/jevocks):
   account requirements, API contract, source pipeline and optional LLM.
2. [Valyu pricing and plans](https://docs.valyu.ai/pricing.md):
   subscriptions, source access, credits/result, top-up minimum and expiry.
3. [Valyu signup/first query](https://docs.valyu.ai/quickstart.md):
   credentials, actual cost/transaction fields and HTTP errors.
4. [Valyu data sources](https://docs.valyu.ai/data-sources.md):
   dataset IDs and requirement to confirm live catalogue entitlements.
5. [Valyu public pricing](https://www.valyu.ai/pricing):
   source CPM explanation; detailed credit-plan docs govern this estimate.
6. [TypeSafe models and pricing](https://docs.typesafe.ai/models.md):
   version IDs, $0.042/million tokens, context and rate-limit semantics.
7. [TypeSafe direct signup](https://docs.typesafe.ai/introduction/quickstart.md)
   and [Python SDK](https://docs.typesafe.ai/sdk/python.md):
   direct credentials and open-source client access.
8. [Direct TypeSafe AI SDK provider](https://ai-sdk.dev/providers/ai-sdk-providers/typesafe-ai):
   direct model instances, key/base-URL conventions and current API.
9. [Gateway Jev catalogue](https://vercel.com/ai-gateway/models/jev):
   Gateway model identifier and token price.
10. [Gateway pricing](https://vercel.com/docs/ai-gateway/pricing):
    credit purchase, free-tier caveats, no token markup and payment fees.
11. [Railway pricing](https://railway.com/pricing):
    Hobby included usage, resource rates and storage charges.
12. [jevos source](https://github.com/feder-cr/jev) and
    [v5 release](https://github.com/feder-cr/jev/releases/tag/jevos-v5):
    Mac arm64 assets, health, memory, context and independent-model status.
13. [Open-Jev deployment matrix](https://github.com/Zefan-Cai/Open-Jev/blob/main/docs/deployment.md)
    and [9B model card](https://huggingface.co/ZefanCai/Open-Jev-9B):
    custom loader, CPU/MPS constraints, pinned artifacts and limits.

This document verifies published requirements and computes budgets;
it does not claim accounts are provisioned, local models have run,
commercial minimums are known, or any paid deployment is working.
Those are explicit implementation gates.
