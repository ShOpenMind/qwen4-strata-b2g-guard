# Qwen4 · Strata B2G Guard

**English** | [简体中文](README.md)

An **experimental inference-quality controller** for a local Strata Control server. Without changing model weights, quantization, or the inference engine, it patches Strata's serving process in memory to bound runaway thinking, reserve a separate budget for the final answer, reject chain-of-thought leaks, repetition, broken Markdown, and truncated English word fragments, and optionally learn better sampling recipes. It can also inject a noun-first web-search workflow when a search tool is available.

> Unofficial project; not affiliated with Qwen, Strata, or DeepSeek Harness. Validated only against the specified Strata Control version. This is a personal experimental tool, not a production-ready compatibility guarantee.

## What it is — and is not

- **It is** an external guardrail and sampling/budget scheduler written in pure Python. Its hook point is `serve/server.py` from Strata Control 0.1.95. At startup it reads the original server file and applies anchored patches **in memory**; the original file on disk is not modified.
- **It is not** a new model, a LoRA/fine-tune, a quantization trick, a new inference engine, or a DeepSeek Harness plugin.
- **This repository does not contain** model weights, third-party `server.py` source, API keys, personal configuration, real conversations, or runtime logs.

## Problems it targets

| Failure mode | What B2G does |
| --- | --- |
| Thinking spins without producing an answer | Imposes a hard thinking budget, force-closes `</think>`, and gives the final answer a separate generation budget so it can never be starved by reasoning |
| Chain-of-thought leaks, `hmm`, English drafting left in the visible answer | Collects thinking tokens first; generates the final answer in a fresh continuation with cleaner sampling; rejects and retries when leak markers are detected |
| Chinese repetition, invented spliced compounds, semi-classical garbling | Answer guard + fragment/repetition checks; repairs formatting and re-validates; retries or keeps the best salvageable candidate |
| Truncated English words such as `interrupti` mixed into Chinese | Ships a common-English lexicon (top 30k forms from FrequencyWords; see third-party notice) to spot prefix/suffix fragments that are not complete common words |
| Endless tool-calling loops with no final reply | `b2g_loop_guard` detects an unusually long assistant/tool-call history and injects a final-response instruction |
| Model guesses model numbers or proper nouns instead of looking them up | `b2g_search_flow` extracts question nouns/model codes with pure rules. When `web_search` exists, it appends a temporary “verify the nouns first” directive to the request copy without touching persisted history |
| Direct (non-thinking) requests use thinking-mode sampling | Restores the model card's instruct sampling for direct requests; thinking and answer phases use separate budgets and sampling |
| Thinking is cut mid-sentence at the budget, with both reasoning and visible answer left unfinished | When the budget or loop detector fires, the guard first writes a short wrap-up note (`THINK_NOTE` / `THINK_LOOP_NOTE`) and grants up to 512 tokens of grace so the model can close `</think>` itself; only then is thinking force-closed (`end=nudged`) |
| Large English passages appear inside a Chinese answer (proper nouns, translationese) | `_language_mix`: Han ≥ 300, Latin letters × 3 ≥ Han count, and ≥ 30 lowercase English words → `lang-mix`, retried as a cot-leak with a “write in fluent Simplified Chinese” prompt |
| User asks for “3000 字” but the answer is only ~1000 | `_requested_chars` reads the last user message's “N 字/词” and aligns `target_chars` to it; final-answer tokens are capped by `B2G_ANSWER_TOKENS_MAX` (default 8192) |
| “Tell me the history/setting of a work” is treated as pure creation and answered from memory | When `_FACTUAL_TOPIC_RE` matches and a `web_search` tool exists, a “【factual question】first response must be a web_search call only” directive is appended and the pure-creation exemption is narrowed |

## Repository layout

```
start_body.py          Entry point: verify SHA, patch server.py in memory, launch the server
b2g_hardcut.py         Hard thinking cutoff, separate final-answer generation, guard orchestration
b2g_guard.py           Answer checks (CoT leak, repetition, broken tails, half-word fragments), sampling, retry prompts
b2g_loop_guard.py      Final-response instruction for repeated tool-call loops
b2g_lexicon.py         Common English word list (gzip+base64; source in THIRD_PARTY_NOTICES.md)
b2g_reward.py          Reward scoring + contextual Thompson bandit (optional closed loop)
b2g_search_flow.py     Noun extraction + noun-first search injection
b2g_state.py           Resolves B2G_STATE_DIR for logs and persistent state
cn_policy.py           Thinking-budget policy and repetition/degeneration signals
cn_body_guard.py       Chinese prose-repetition analysis (analysis only in B2G; does not apply token penalties)
config/profile.example.json  Sanitized example Strata profile fields (placeholders must be filled in)
test_*.py              Offline unit tests using only synthetic text
```

## Requirements

- **Strata Control 0.1.95** with `serve/server.py` SHA-256 exactly:
  ``
  c6357ef3d91e3a8d1fb7375a4aa45ccb581e951e94d7294e0ad9cb5479e473c8
  ``
  Any other version fails fast instead of launching with misaligned patches. Re-validate the anchors before updating `start_body.py` for a newer server.
- Python 3.11+ (tested on 3.12). **No third-party runtime dependencies**; no `pip install` needed.
- A working Strata text-model profile. Copy `config/profile.example.json` and fill in your real paths, model name, port, local API key, etc.
  Set `reasoning_budget_tokens` to ≥ 6144: `cn_policy.Monitor` uses it as `limit`, and a lower value makes the server-side wrap fire before `THINK_CAP`.

## Quick start (PowerShell)

``@powershell
# 1) Point B2G at your Strata Control directory and your own profile
$env:STRATA_CONTROL_DIR = "C:\Path\To\Strata\control"
$env:STRATA_B2G_PROFILE = "C:\Path\To\Strata\qwen4-256k-profile-B2G.json"
$env:B2G_STATE_DIR = "$env:LOCALAPPDATA\B2G\state"

# 2) Compatibility check only (does not start the server or bind a port)
& "$env:STRATA_CONTROL_DIR\python\python.exe" -B -X utf8 .\start_body.py --check

# 3) Start the server (other arguments such as --host/--port pass through to server.py)
& "$env:STRATA_CONTROL_DIR\python\python.exe" -B -X utf8 .\start_body.py --engine strata --config $env:STRATA_B2G_PROFILE --host 0.0.0.0 --port 18500
```

Notes:

- `STRATA_B2G_PROFILE` must resolve to the same file as `--config`; otherwise the script refuses to start, preventing the patch from being attached to an unintended base profile. If unset, it defaults to `STRATA_CONTROL_DIR/qwen4-256k-profile-B2G.json`.
- Stop any old service using the same port first (for example a desktop Strata instance hosting the same model) to avoid GPU-memory and port conflicts.
- If your Strata Python lives somewhere other than `STRATA_CONTROL_DIR\python\python.exe`, change the interpreter path above; `STRATA_CONTROL_DIR` must still point at the directory containing `serve/server.py`.
- This repository intentionally does not ship `start-B2G.cmd` or another one-click launcher: paths, profile names, and desktop/service setup differ between machines. Point your existing launcher at the command above.
- On Windows, `$env:...` assignments only last for the current PowerShell session. Use persistent system/user environment variables if needed.

## Runtime configuration

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `STRATA_CONTROL_DIR` | Current working directory | Strata Control root containing `serve/server.py` |
| `STRATA_B2G_PROFILE` | `STRATA_CONTROL_DIR/qwen4-256k-profile-B2G.json` | The only profile path B2G is allowed to wrap (safety valve) |
| `B2G_STATE_DIR` | Repository directory | Directory for diagnostic logs and learned state; created if missing |
| `B2G_REWARD_STATE` | `B2G_STATE_DIR/reward-state.json` | Overrides the bandit state file path |
| `B2G_REWARD_DISABLED` | unset | Set to `1/true/yes/on` to disable adaptive sampling (falls back to balanced) |
| `B2G_THINK_CAP` | `5144` | Hard cap on thinking tokens; tiered adaptive budget (simple 256–768 / standard & hard 2048–5144 via `budget-tuning.json`, disable with `B2G_BUDGET_ADAPT=0`), also bounded by `B2G_THINK_RATIO` and `reasoning_budget_tokens` |
| `B2G_MIN_ANSWER` | `768` | Minimum tokens reserved for the final answer |
| `B2G_ANSWER_ATTEMPTS` | `3` | Maximum independent attempts for the final answer |
| `B2G_THINK_RATIO` | `0.55` | Thinking cap as a fraction of `max_tokens` |
| `B2G_ANSWER_TOKENS_MAX` | `8192` | Per-attempt token cap for the final answer; `0` disables the cap |
| `B2G_THINK_GRACE_SHARE` / `B2G_THINK_GRACE_MIN` / `B2G_THINK_GRACE_MAX` | `0.25` / `128` / `512` | Wrap-up grace tokens (share / minimum / maximum) after a budget or loop trigger |
| `B2G_BUDGET_ADAPT` | `1` | `0` disables adaptive thinking-tier budgets (`budget-tuning.json`) |
| `B2G_TARGET_CHARS` | `6000` | Target visible-answer length encouraged in the prompt (not a hard cutoff) |
| `B2G_SHORT_ANSWER_CHARS` | `1600` | Character threshold for classifying a request as a short question |
| `B2G_SHORT_ANSWER_TOKENS` | `2048` | Answer token budget for short questions |
| `B2G_THINK_TUNING_FILE` | `think-tuning.json` in the repo | Optional JSON overriding thinking-phase sampling only; missing file = no change |

Accepted keys for `B2G_THINK_TUNING_FILE`: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `penalty_last_n`. It affects only the thinking stream, never final-answer sampling.

## Runtime flow

1. **Startup.** `start_body.py` reads the original Strata `server.py`, verifies its SHA-256 and text anchors, and inserts wrappers into the engine-call path. The original file is not modified.
2. **Request preflight.** If the request advertises a search-like tool (`web_search` or a name containing “search” but not file/code/grep/repo/local), `b2g_search_flow.apply` extracts up to 10 nouns/model codes/proper names from the latest user question with pure rules (zero model cost). It appends a temporary directive to the message copy: verify nouns first or answer directly if the task needs no lookup, and after search results come back verify each key noun before answering. No search tool means complete no-op.
3. **Thinking budget.** `b2g_hardcut` picks a tiered budget (simple 256–768 / standard and hard 2048–5144; initial 384 / 4096 / 5144) combined with `B2G_THINK_RATIO=0.55`. At the budget it writes `THINK_NOTE` and grants up to 512 tokens of grace so the model closes its own `</think>`; only if it still does not finish is thinking force-closed. Loop detection works the same way with `THINK_LOOP_NOTE`. During hardcut `cn_policy.Monitor` only enforces the budget level (`budget_only=True`, no loop wrap); `cn_body_guard`'s token-bias/penalty escalation stays disabled.
4. **Independent answer.** After thinking ends, the final answer is generated with a separate budget and clean sampling (defaults `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`). Candidates are checked by `b2g_guard` for chain-of-thought markers/interjections, Chinese repetition, language mixing (`lang-mix`), truncated Latin word fragments, broken list/table tails, malformed Markdown and more. Failures trigger a repair-prompt retry. `_requested_chars` aligns the target length to an “N 字” request in the last user message and the answer budget is capped by `B2G_ANSWER_TOKENS_MAX`. After all attempts, the best usable candidate is salvaged or an explicit failure message is returned.
5. **Tool-loop guard.** When the prompt already contains many assistant/tool-call markers, `b2g_loop_guard` injects a temporary system instruction into the last assistant turn: stop calling tools and deliver the final reply.
6. **Optional reward learning.** `b2g_reward` turns each accepted/retried/rejected attempt into a signed reward. Separate contextual Thompson bandits for first attempts and retries choose future sampling/prompt recipes and persist statistics to the state directory. Setting `B2G_REWARD_DISABLED` returns behaviour to fixed balanced sampling without affecting the main path. It only observes; it never writes model weights.
7. **Termination.** The final answer is followed by the server's recognised stop token so Strata does not treat it as an unfinished stream and call the old guard again.

## Diagnostic logs and privacy

By default runtime state is written under `B2G_STATE_DIR` (or the repository directory if unset):

- `b2g-events.jsonl` — per-request routing/diagnostic events (request IDs, phase names, reasons, lengths, timings, extracted terms).
- `b2g-rejected.jsonl` — sampled candidates rejected by quality guards; **may contain user prompts or raw model output**.
- `reward-state.json` — bandit statistics (no raw dialogue, but request IDs and counters).

All of these are covered by `.gitignore`. **Do not commit or share them.** On shared machines, point `B2G_STATE_DIR` at a private directory with restricted permissions and clean it periodically.

## Offline tests

``@powershell
python -m unittest discover -p "test_*.py" -v
```

Tests use synthetic text only and never read real conversations. At import time they redirect logs and reward state into a random temp directory. Coverage includes:

- common English/technical terms not being falsely rejected, plus truncated words, repeated fragments, broken quotes, etc.;
- reward scoring, bandit updates, persistence and learning;
- noun extraction, pre-search directive injection, and staying off when no search tool exists;
- synthetic regression samples for answer fragment and broken-tail detection.

GitHub Actions runs the same suite on Ubuntu and Windows with Python 3.11 and 3.12.

## Tuning advice (conservative)

- **For speed:** lower `B2G_THINK_CAP` or raise `B2G_MIN_ANSWER` first, ensuring the final answer still has enough budget. Do not reduce answer sampling quality.
- **Too many truncated/fragment rejections:** inspect `guard-reject` reasons in `b2g-events.jsonl` and the rejected candidates. If the guard falsely rejects proper names, add whitelist entries or replace the matching rule in the lexicon logic instead of disabling the whole guard.
- **Tool-call loops:** search for `loop-guard` events and adjust the assistant/tool-call threshold in `b2g_loop_guard`.
- **No bandit exploration:** set `B2G_REWARD_DISABLED=1` for fixed sampling first.
- **Temporarily disable search injection:** remove the `web_search` tool definition from the request; the code never guesses or fabricates tool names.

## Known limitations

- **Tightly coupled to the private `server.py` text structure of Strata Control 0.1.95.** An upstream change to the server or arguments will make the SHA check fail; every anchor in `start_body.py` must be re-validated against the new code and tests rerun.
- B2G is a runtime wrapper around decoding, not training, RAG, or LoRA. It cannot raise the model's knowledge ceiling or guarantee factual correctness. Use retrieved sources and review facts yourself.
- Word lists, repetition thresholds and tail checks are heuristics: both false positives (proper nouns, code identifiers, mixed-language text) and false negatives are possible. Tune against your own real tasks.
- This repository is a sanitized copy of validated B2G sources; it may not match every private work-in-progress change on the author's machine.

## Change log

**2026-12-29 (since the first 2026-12-24 release)**

- Support Strata Control **0.1.95** (`server.py` SHA-256 `c6357ef3…`; all anchors revalidated).
- Thinking soft landing: `THINK_NOTE` + grace; loop soft landing: `THINK_LOOP_NOTE` + grace; events `hardcut-think-nudge` / `hardcut-nudged-natural` / `hardcut-think-loop-nudge`.
- Thinking budgets: `THINK_CAP=5144`, initial 384 / 4096 / 5144, floors 2048 (standard/hard), ceiling 5144; `THINK_RATIO=0.55`; removed the automatic downgrade after budget-bound success (upgrades only).
- Language-mix gate `_language_mix` (`lang-mix`), length alignment `_requested_chars`, answer cap `B2G_ANSWER_TOKENS_MAX=8192`, and factual-question forced search in `b2g_search_flow` (`_FACTUAL_TOPIC_RE` / `_FACTUAL_LINE`).
- Added `test_precision_budget.py`, `test_speed_recovery.py`, lang-mix fixtures; 62 offline tests.

## License

[MIT](LICENSE). The embedded English word list is derived from hermitdave/FrequencyWords; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
