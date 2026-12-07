# Architecture

## Components

| Piece | Role |
|---|---|
| OpenWebUI | Chat UI. Talks only to LiteLLM through the OpenAI-compatible `/v1` API, with a scoped virtual key and forwarded user-identity headers. |
| LiteLLM proxy | The gateway: auth, virtual keys, spend (PostgreSQL), routing, and the guardrail hook. |
| `gateway.guardrails.GatewayGuardrail` | `CustomGuardrail` subclass loaded by LiteLLM (`mode: [pre_call, post_call]`, `default_on: true`). |
| `key-init` (one-shot) | Registers OpenWebUI's `llm_api`-only virtual key using the master key once (`gateway/mint_key.py`). |
| Ollama | Local model (`qwen2.5:0.5b`), the only target for sensitive requests. |
| Cloud models | Optional; `gateway.render_config` drops them when their key is empty. |
| OpenWebUI Filter | Verifies the signed notice at the start of a reply and shows a status banner. |

## Request flow

1. Client calls LiteLLM (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`,
   `/v1/messages`, ...) with a model alias, e.g. `cloud-gpt`.
2. LiteLLM authenticates, then runs the default-on guardrail's `async_pre_call_hook`.
3. `payload.extract(data, call_type)` turns the body into ordered `Item(role, text)` values and
   remembers where each string lives. An unknown call type or unreadable shape raises
   `UnsupportedRequest`, which follows `fail_mode` (closed = HTTP 400).
4. `engine.evaluate_items_async` scans the items in a worker thread: text is normalised
   (NFKC, invisible characters stripped, offsets kept), detectors produce `Finding`s, injection
   findings count per message once that message's own weighted score reaches the threshold
   (current-turn user/tool messages and all assistant messages are in scope; system prompts are
   not), each finding maps to an action through the policy, and the most severe action wins.
   Redaction is applied to the item texts, never to the input.
5. The hook acts on the `Decision`:
   * `block`: raise HTTP 400 (message names categories only; never content).
   * `route_local`: set `data["model"]` to the local alias, `disable_fallbacks=True`, drop
     request-level fallback lists; if the endpoint cannot be served by the local chat model,
     block instead.
   * `redact`: write the redacted texts back in place (`Extraction.apply`).
6. One audit JSON line is emitted (`gateway.audit`) with the decision, rule counts, models,
   sizes, key alias and forwarded end-user id/role/chat id, then LiteLLM's router calls the model.
7. If the caller opted in (request header or key metadata) and the decision was non-trivial,
   the post-call hooks prefix the reply (non-streaming) or the first stream delta with
   `<!--guardrail:v1.<payload>.<hmac>-->`. The OpenWebUI Filter checks the HMAC, strips the
   marker and emits a status event. Other clients never see it.

## Module boundaries

```
gateway/policy.py      pydantic policy model + YAML loader      (no I/O except load)
gateway/detectors.py   normalisation + regex/heuristic detectors (pure)
gateway/payload.py     request body -> Items, write-back        (pure)
gateway/engine.py      items + policy -> Decision               (pure; fail-open/closed)
gateway/classifier.py  optional local-LLM injection arbiter     (litellm imported lazily)
gateway/notice.py      HMAC-signed response notice              (pure)
gateway/audit.py       JSON audit record + logger wiring        (never receives content)
gateway/guardrails.py  LiteLLM adapter                          (only module needing litellm)
gateway/mint_key.py    scoped virtual key init step             (stdlib HTTP)
gateway/render_config.py  prune optional models by env          (container start)
eval/                  cases.json, heldout.json, fakes.py, run_eval.py, baseline.json, results.md
openwebui/             filters/sensitivity_banner.py (self-contained) and install_filter.py
```

Everything except `guardrails.py` is importable without LiteLLM, which keeps the eval fast,
deterministic and offline.

## Failure semantics

* Detector/engine exception, oversize input, unsupported call type, or classifier error:
  follow `fail_mode` (default `closed` = HTTP 400, request never reaches a model).
* Missing or invalid policy, or a missing notice secret when `annotate_responses` is on:
  guardrail construction raises `RuntimeError`, so the proxy does not start. It must not be a
  `ValueError`/`TypeError`: LiteLLM logs those and starts without the guardrail.
* Cosmetic post-call notice failures never fail a request.
* Retries are disabled (`num_retries: 0`) and local routing disables fallbacks, so a local-only
  request cannot be retried on cloud.

## Trust boundaries

* The LiteLLM master key never reaches OpenWebUI. OpenWebUI's virtual key is `llm_api` only,
  has a model allow-list, and has no `disable_global_guardrails` metadata (only an admin can
  set it; request bodies cannot).
* Client-supplied `metadata.gateway_notice` is discarded; notices are signed with
  `GATEWAY_NOTICE_SECRET`.
* Identity headers are accepted for audit only and only characters `[A-Za-z0-9._:@-]`, max 128.

## Evaluation

`eval/run_eval.py` calls the same engine the proxy uses, on two separately reported sets (dev:
informed the rules; held-out: written separately). Per-category precision/recall are
one-vs-rest with Wilson 95% intervals; the confusion table uses a primary label (marking >
secret > pii > injection). `--check` compares each set against `eval/baseline.json`
(per-category recall, benign false positives, cross-category false positives). CI also diffs
the regenerated report against the committed `eval/results.md`.

## Technology choices

* **LiteLLM CustomGuardrail** rather than a sidecar proxy: no extra hop, uses LiteLLM's auth,
  routing and logging, and applies to every client.
* **pydantic** for the policy: typo-proof configuration, typed access in the engine.
* **Plain regex + weights** rather than an ML detector: deterministic, explainable, testable
  offline; the optional classifier covers only the ambiguous band.
