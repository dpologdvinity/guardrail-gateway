# Architecture

## Components

| Piece | Role |
|---|---|
| OpenWebUI | Chat UI. Talks only to LiteLLM through the OpenAI-compatible `/v1` API. |
| LiteLLM proxy | The gateway: auth, virtual keys, spend (PostgreSQL), routing, and the guardrail hook. |
| `gateway.guardrails.GatewayGuardrail` | `CustomGuardrail` subclass loaded by LiteLLM (`mode: [pre_call, post_call]`, `default_on: true`). |
| Ollama | Local model (`qwen2.5:0.5b`), the only target for sensitive requests. |
| Cloud models | Optional; `gateway.render_config` drops them when their key is empty. |
| OpenWebUI Filter | Reads a hidden notice on the reply and shows a status banner. |

## Request flow

1. Client calls LiteLLM `/v1/chat/completions` (model alias, e.g. `cloud-gpt`).
2. LiteLLM authenticates, then runs the default-on guardrail's `async_pre_call_hook`.
3. The hook calls `engine.evaluate_async(messages, policy, classifier)`:
   detectors produce `Finding`s; injection findings count only once the combined weighted
   score reaches the threshold; each finding maps to an action through the policy; the most
   severe action wins; redactions are applied to a deep copy of the messages.
4. The hook acts on the `Decision`:
   * `block`: raise HTTP 400 (message names categories only).
   * `route_local`: set `data["model"]` to the local alias.
   * `redact`: replace `data["messages"]` with the redacted copy.
5. One audit JSON line is emitted (`gateway.audit`), then LiteLLM's router calls the model.
6. For redacted or rerouted requests, the post-call hooks prefix the reply (non-streaming) or
   the first stream delta with `<!--guardrail:{json}-->`. The OpenWebUI Filter strips it and
   emits a status event. Clients without the filter never see it (HTML comment).

## Module boundaries

```
gateway/policy.py      pydantic policy model + YAML loader      (no I/O except load)
gateway/detectors.py   regex/heuristic detectors -> Finding     (pure)
gateway/engine.py      findings + policy -> Decision            (pure; fail-open/closed)
gateway/classifier.py  optional local-LLM injection arbiter     (litellm imported lazily)
gateway/audit.py       JSON audit record + logger wiring        (never receives content)
gateway/guardrails.py  LiteLLM adapter                          (only module needing litellm)
gateway/render_config.py  prune optional models by env          (container start)
eval/                  cases.json, fakes.py, run_eval.py, baseline.json, results.md
openwebui/filters/     self-contained Filter function
```

Everything except `guardrails.py` is importable without LiteLLM, which keeps the eval fast,
deterministic and offline.

## Failure semantics

* Detector/engine exception, oversize input, or classifier error: follow `fail_mode`
  (default `closed` = HTTP 400, request never reaches a model).
* Missing or invalid policy file: guardrail construction fails, so the proxy does not start.
* Cosmetic post-call notice failures never fail a request.
* Retries are disabled (`num_retries: 0`) so a local-only request cannot be retried on cloud.

## Evaluation

`eval/run_eval.py` calls the same engine the proxy uses. Per-category precision/recall are
one-vs-rest; the confusion table uses a primary label (marking > secret > pii > injection).
`--check` compares against `eval/baseline.json` (per-category recall and benign false-positive
count). CI also diffs the regenerated report against the committed `eval/results.md`.

## Technology choices

* **LiteLLM CustomGuardrail** rather than a sidecar proxy: no extra hop, uses LiteLLM's auth,
  routing and logging, and applies to every client.
* **pydantic** for the policy: typo-proof configuration, typed access in the engine.
* **Plain regex + weights** rather than an ML detector: deterministic, explainable, testable
  offline; the optional classifier covers only the ambiguous band.
