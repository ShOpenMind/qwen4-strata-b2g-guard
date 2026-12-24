"""B2G hard-cut: bounded thinking + a separate, cleanly sampled answer budget."""
import os
import re
import json

try:
    import b2g_reward as _Reward
except Exception:
    _Reward = None

_G = None
_ORIG = None
THINK_CAP = int(os.environ.get("B2G_THINK_CAP", "1536"))
MIN_ANSWER = int(os.environ.get("B2G_MIN_ANSWER", "768"))
MAX_ANSWER_ATTEMPTS = int(os.environ.get("B2G_ANSWER_ATTEMPTS", "3"))
THINK_RATIO = float(os.environ.get("B2G_THINK_RATIO", "0.22"))
TARGET_CHARS = int(os.environ.get("B2G_TARGET_CHARS", "6000"))
SHORT_ANSWER_CHARS = int(os.environ.get("B2G_SHORT_ANSWER_CHARS", "1600"))
SHORT_ANSWER_TOKENS = int(os.environ.get("B2G_SHORT_ANSWER_TOKENS", "2048"))
THINK_TUNING_FILE = os.environ.get("B2G_THINK_TUNING_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "think-tuning.json")
_THINK_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n")

try:
    from cn_policy import Monitor as _ThinkMonitor
except Exception:
    _ThinkMonitor = None


def _diag(mod, **fields):
    try:
        mod._diag(**fields)
    except Exception:
        pass


def _think_sampling(base):
    """Plan 3: optional A/B overrides for the thinking stream only.

    The final answer still uses clean_answer_sampling(); this file changes just
    the sampler of the bounded thought phase. Missing/empty file = unchanged.
    """
    applied = {}
    try:
        with open(THINK_TUNING_FILE, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict):
            for k in _THINK_KEYS:
                if k in raw and raw[k] is not None:
                    applied[k] = raw[k]
    except Exception:
        return base, {}
    if not applied:
        return base, {}
    out = dict(base or {})
    out.update(applied)
    return out, applied


def _close(gen):
    try:
        if gen is not None:
            gen.close()
    except Exception:
        pass


def _collect_answer(engine, prompt, budget, sampling, cancel, tok, mod=None):
    """Collect one answer pass, aborting obvious thought-leak drafts early.

    A draft whose prefix already matches the stable `cot-leak` conditions
    would be rejected by the final check anyway.  Stop generating it as soon
    as those conditions become true instead of paying for hundreds of more
    tokens, then let the normal retry/feedback path handle it.  Only monotone
    checks (thinking-meta phrases, filler counts, English-word count) are used
    here; truncation/repetition/end-markup checks still run on the final text.
    """
    buf = []
    early = None
    remaining = int(budget)
    stops = set(getattr(engine, "batch_eos_ids", ()) or ())
    for _chunk in range(16):
        if remaining <= 0 or cancel.is_set():
            break
        gen = engine.generate(list(prompt) + list(buf), remaining, sampling, cancel)
        before = len(buf)
        try:
            for t in gen:
                if t is None:
                    continue
                buf.append(t)
                if mod is not None and early is None and len(buf) % 16 == 0:
                    try:
                        what = mod.cot_leak_reason(tok.decode(buf))
                    except Exception:
                        what = None
                    if what == "cot-leak":
                        early = "cot-leak"
                        break
        finally:
            _close(gen)
        if early is not None:
            break
        if len(buf) == before:
            break
        if buf and buf[-1] in stops:
            break
        remaining = int(budget) - len(buf)
    text = tok.decode(buf) if buf else ""
    return buf, text, early


def _budget_prompt(tok, prompt, thought_ids, max_chars, attempt, reason="", style="standard"):
    """Put a soft, user-invisible length target before the assistant turn."""
    if attempt == 0:
        lead = "请写一份完整、可独立阅读的最终回复。"
    elif style == "concise":
        lead = "上一稿不合格或中途截断。这一次只写一版精炼但完整的回答：先列结论和关键要点，删去次要例子、重复内容与铺垫，务必写完结尾。"
    elif style == "checklist":
        lead = "上一稿不合格或中途截断。这一次请直接输出结构清楚、逐项覆盖的定稿：每个要点独立成段，不重复、不跳项；不要写思考、草稿或对上次失败的说明，确保最后一句完整结束。"
    elif style == "direct":
        lead = "上一稿未被接受。不要再试探或解释原因，直接从第一个要点写起，每条建议和每个章节都写完整，全文结束时必须有完整收尾。"
    elif attempt >= 2:
        lead = "前两次回答不合格或中途截断。这一次只写一版简短、直接的回答：只保留用户最需要的主要内容，不写长篇，务必把结尾写完。"
    else:
        lead = "上一次初稿不合格或中途截断；这一次要求更高：更精炼、不重复，并写完最后一部分。"
    if attempt > 0 and reason:
        if reason.startswith(("latin-fragment", "garbled-text")):
            lead += "上一稿出现英文半截词、拼写残片或乱码字母。请只使用完整、必要的中文词语或通用术语，不写残缺的英文单词和乱码。"
        elif reason.startswith("fragment-markup"):
            lead += "上一稿存在未闭合的标点、引号、加粗或代码标记。请确保所有符号成对闭合，不留下残缺片段。"
        elif reason.startswith("fragment-repeat"):
            lead += "上一稿出现重复的短句或短语片段。请删除重复分句，用不同的说法表达不同意思，保持句子完整。"
    note = (
        "<|im_start|>system\n"
        + lead
        + "如果用户明确要求创建/修改文件、运行命令或使用其他工具，请直接输出完整、合法的工具调用，不要写解释、思考或草稿。"
        + "否则，面向用户的正文请控制在约 %d 字以内（这是上限，内容少时自然收尾即可）。" % max_chars
        + "先保证用户要求的全部要点和章节结构都写完，再补充细节；接近上限时压缩例子和解释，不要重复表格和结论。"
        + "不要写思考过程、草稿、自我纠错、篇幅安排或字数说明。"
        + "最后必须是完整句子或完整表格，不得停在表格行、句子、数字或加粗标记中间。"
        + "<|im_end|>\n"
    )
    try:
        text = tok.decode(list(prompt))
        idx = text.rfind("<|im_start|>assistant")
        if idx >= 0:
            merged = text[:idx] + note + text[idx:]
            return list(tok.encode(merged, parse_special=True)) + list(thought_ids)
    except Exception:
        pass
    return list(prompt) + list(thought_ids)


_REWARD_OUTCOME = {"accept": 1.0, "salvage": 0.55, "reject": 0.0, "error": 0.0}


def _reward_feedback(mod, request_id, context, arm_id, outcome, attempt, reason=""):
    if _Reward is None or not arm_id or arm_id == "default":
        return
    try:
        val = _REWARD_OUTCOME.get(outcome, 0.0)
        _Reward.feedback(context, arm_id, val)
        _diag(mod, event="reward-feedback", id=request_id, attempt=attempt, context=context, arm=arm_id, outcome=outcome, value=val, reason=str(reason or "")[:80])
    except Exception as exc:
        _diag(mod, event="reward-error", id=request_id, where="feedback", error=repr(exc)[:160])


def guarded_run(service, request_id, base_ids, prompt, pass_max, pass_sampling, cancel, first_gen):
    yield from _guarded_run_inner(service, request_id, base_ids, prompt, pass_max, pass_sampling, cancel, first_gen)


_TOOL_CALL_END = re.compile(r"</(?:tool_call|\|tool_call|function)>\s*(?:<\|im_end\|>|<\|endoftext\|>)?\s*$")


def _has_tool_call_markup(text):
    """A complete tool call is structured output, not a prose answer to polish."""
    return bool(_TOOL_CALL_END.search(text or ""))


def _bad_tail(text):
    """Hard-cut answers must end like finished Markdown/Chinese prose."""
    if _has_tool_call_markup(text):
        return False
    # Structured tool calls / JSON / pure code are complete structured outputs.
    mod = _G
    if mod is not None:
        is_structured = getattr(mod, "_is_structured", None)
        if callable(is_structured):
            try:
                if is_structured(text or ""):
                    return False
            except Exception:
                pass
    tail = (text or "").strip()
    for suffix in ("<|im_end|>", "<|endoftext|>"):
        if tail.endswith(suffix):
            tail = tail[:-len(suffix)].rstrip()
    if not tail:
        return True
    # A fenced code block left open is truncated even if the last token looks
    # like ordinary code. Balanced blocks ending in a fence are complete.
    if tail.count("\x60\x60\x60") % 2 == 1:
        return True
    if tail.endswith("**") or tail.endswith("###") or tail.endswith("||"):
        return True
    if tail[-1] in "，,、；;：:（(“‘—-#|/\\>=+*_~&":
        return True
    return False


def _guarded_run_inner(service, request_id, base_ids, prompt, pass_max, pass_sampling, cancel, first_gen):
    mod = _G
    tok = service.tok
    engine = service.engine
    arch = str(getattr(service, "model_arch", "")).lower()
    if mod is None or "qwen4" not in arch:
        yield from _ORIG(service, request_id, base_ids, prompt, pass_max, pass_sampling, cancel, first_gen)
        return
    try:
        phase = "think" if mod._in_thinking(tok, prompt) else "answer"
    except Exception:
        phase = "think"
    if phase != "think":
        yield from _ORIG(service, request_id, base_ids, prompt, pass_max, pass_sampling, cancel, first_gen)
        return

    # Plan 4: sanitize only this request's prompt for the bounded thinking path
    # (the persisted conversation and the client-facing history stay untouched).
    try:
        clean_prompt, removed = mod._sanitize_ids(tok, prompt)
    except Exception:
        clean_prompt, removed = prompt, 0
    if removed:
        prompt = clean_prompt
        _diag(mod, event="hardcut-history-sanitized", id=request_id, removed=removed, chars=len(tok.decode(list(prompt))))

    # Plan 3: optional thinking-sampler A/B. If only history was sanitized, keep
    # the original sampling (pass_sampling) but rebuild the lazy first generator
    # on the cleaned prompt. Otherwise also rebuild it with the tuned sampler.
    tuned_sampling, applied_tuning = _think_sampling(pass_sampling)
    if removed or applied_tuning:
        _close(first_gen)
        try:
            first_gen = engine.generate(prompt, pass_max, tuned_sampling, cancel)
        except Exception as exc:
            _diag(mod, event="hardcut-think-regen-error", id=request_id, error=repr(exc)[:200])
            first_gen = engine.generate(prompt, pass_max, pass_sampling, cancel)
            tuned_sampling, applied_tuning = pass_sampling, {}
        if applied_tuning:
            pass_sampling = tuned_sampling
            _diag(mod, event="hardcut-think-tuning", id=request_id, applied=applied_tuning)
        _diag(mod, event="hardcut-prompt-prep", id=request_id, removed=removed, regenerated=True)

    pmax = int(pass_max or 0)
    if pmax > 0:
        think_limit = min(THINK_CAP, max(64, int(pmax * THINK_RATIO)))
        budget = max(64, min(think_limit, max(64, pmax - max(256, MIN_ANSWER))))
        answer_max = max(256, pmax - budget)
    else:
        budget = THINK_CAP
        answer_max = 2048
    _diag(mod, event="hardcut-start", id=request_id, think_budget=budget, answer_reserve=answer_max, p_max=pmax)
    loop_mon = None
    if _ThinkMonitor is not None:
        try:
            loop_mon = _ThinkMonitor({}, len(prompt), pmax if pmax > 0 else budget, budget)
        except Exception:
            loop_mon = None

    thought_ids = []
    closed_early = False
    first_error = None
    loop_reason = None
    yielded = 0
    try:
        for t in first_gen:
            if t is None:
                yield None
                continue
            thought_ids.append(t)
            yielded += 1
            yield t
            piece = ""
            try:
                piece = mod._piece(tok, t)
            except Exception:
                pass
            hit = "</think>" in piece
            if not hit and yielded % 8 == 0:
                try:
                    hit = "</think>" in tok.decode(thought_ids)
                except Exception:
                    pass
            if hit:
                closed_early = True
                break
            if loop_mon is not None:
                try:
                    if loop_mon.feed(t, piece, yielded, True) and loop_mon.hit:
                        loop_reason = str(loop_mon.hit)
                except Exception:
                    loop_mon = None
            if loop_reason:
                break
            if yielded >= budget:
                break
    except GeneratorExit:
        _close(first_gen)
        raise
    except Exception as exc:
        first_error = repr(exc)[:200]
        _diag(mod, event="hardcut-think-error", id=request_id, error=first_error)
    finally:
        _close(first_gen)

    if loop_reason:
        _diag(mod, event="hardcut-thought-loop", id=request_id, at=yielded, signal=loop_reason, budget=budget)
    if not closed_early:
        close_text = "\n</think>\n\n"
        close_ids = tok.encode(close_text, parse_special=True)
        for cid in close_ids:
            thought_ids.append(cid)
            yield cid
            yielded += 1
        _diag(mod, event="hardcut-cut", id=request_id, at=yielded, reason=("loop:" + loop_reason if loop_reason else "budget"), think_error=first_error)
    else:
        _diag(mod, event="hardcut-natural", id=request_id, at=yielded)

    try:
        base_prompt = list(prompt)
    except Exception:
        base_prompt = list(base_ids)
    answer_max = max(256, pmax - yielded) if pmax > 0 else 2048

    best_text = None
    best_ids = None
    answer_ids = None
    accepted = False
    accepted_via_salvage = False
    fail_reason = None
    final_attempt = -1
    attempts_run = 0
    rejections = []
    actions = []
    for attempt in range(MAX_ANSWER_ATTEMPTS):
        if cancel is not None and callable(getattr(cancel, "is_set", None)) and cancel.is_set():
            break
        try:
            sampling = mod.clean_answer_sampling(pass_sampling, attempt)
        except Exception:
            sampling = dict(pass_sampling or {})
            sampling.update({"temperature": 0.7 if attempt == 0 else 0.6, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
        context = "first" if attempt == 0 else "retry:" + (_Reward.category_for(fail_reason) if _Reward is not None else "other")
        arm_id, arm = ("default", {})
        if _Reward is not None:
            try:
                arm_id, arm = _Reward.choose(context)
            except Exception as exc:
                arm_id, arm = "default", {}
                _diag(mod, event="reward-error", id=request_id, where="choose", error=repr(exc)[:160])
        for k in ("temperature", "top_p", "top_k", "presence_penalty"):
            if isinstance(arm, dict) and k in arm:
                sampling[k] = arm[k]
        attempts_run = attempt + 1
        actions.append({"attempt": attempt, "context": context, "arm": arm_id})
        target_chars = max(480, min(TARGET_CHARS, int(answer_max * 0.85 * (0.75 ** attempt))))
        try:
            target_chars = max(480, int(target_chars * float(arm.get("target_scale", 1.0)))) if arm else target_chars
        except Exception:
            pass
        attempt_budget = answer_max
        if attempt >= 2:
            target_chars = min(target_chars, SHORT_ANSWER_CHARS)
            attempt_budget = max(256, min(answer_max, SHORT_ANSWER_TOKENS))
        answer_prompt = _budget_prompt(tok, base_prompt, thought_ids, target_chars, attempt, fail_reason or "", style=str(arm.get("style", "standard")) if arm else "standard")
        if _Reward is not None:
            _diag(mod, event="reward-pick", id=request_id, attempt=attempt, context=context, arm=arm_id, style=str(arm.get("style", "standard")) if arm else "standard", temperature=sampling.get("temperature"), target_chars=target_chars, answer_max=attempt_budget)
        _diag(mod, event="hardcut-answer-start", id=request_id, attempt=attempt, answer_max=attempt_budget, short=attempt >= 2)
        _diag(mod, event="hardcut-answer-budget", id=request_id, attempt=attempt, target_chars=target_chars, think_at=yielded)
        try:
            buf, text, early_why = _collect_answer(engine, answer_prompt, attempt_budget, sampling, cancel, tok, mod=mod)
        except Exception as exc:
            fail_reason = "error:" + repr(exc)[:120]
            rejections.append(fail_reason)
            _reward_feedback(mod, request_id, context, arm_id, "error", attempt, fail_reason)
            _diag(mod, event="hardcut-answer-error", id=request_id, attempt=attempt, error=(repr(exc)+' @@ '+__import__('traceback').format_exc())[-1500:])
            continue
        _diag(mod, event='hardcut-answer-collected', id=request_id, attempt=attempt, buf_len=len(buf), last_tok=(buf[-1] if buf else -1), answer_max=attempt_budget, early=early_why, tail=text[-10:])
        if not buf or not text or not text.strip():
            fail_reason = "empty"
            rejections.append(fail_reason)
            _reward_feedback(mod, request_id, context, arm_id, "reject", attempt, fail_reason)
            _diag(mod, event="hardcut-answer-reject", id=request_id, attempt=attempt, reason=fail_reason, chars=0)
            continue
        if best_text is None or len(text) > len(best_text):
            best_text = text
            best_ids = buf
        tool_call = _has_tool_call_markup(text)
        try:
            why = None if tool_call else mod.detect_bad_answer(text, final=True)
        except Exception:
            why = None
        if early_why == "cot-leak":
            why = "cot-leak"
        eos_ids = set(getattr(engine, "batch_eos_ids", ()) or ())
        if len(buf) >= attempt_budget and (not buf or buf[-1] not in eos_ids):
            # The answer phase hit the hard token budget. Its visible end can
            # look like ordinary Chinese text, so the text-only tail check
            # cannot see this cut reliably.
            why = "truncated"
        elif why is None and _bad_tail(text):
            why = "truncated"
        if why is None:
            accepted = True
            final_attempt = attempt
            fail_reason = None
            final_text = text
            answer_ids = buf
            _reward_feedback(mod, request_id, context, arm_id, "accept", attempt, "")
            try:
                if not tool_call:
                    polished = mod.polish_answer(text)
                    if polished and polished != text:
                        answer_ids = tok.encode(polished, parse_special=True)
                        final_text = polished
            except Exception:
                pass
            _diag(mod, event="hardcut-answer-accept", id=request_id, attempt=attempt, chars=len(final_text), **_metrics(mod, final_text))
            break
        fail_reason = str(why)
        rejections.append(fail_reason)
        _reward_feedback(mod, request_id, context, arm_id, "reject", attempt, fail_reason)
        _diag(mod, event="hardcut-answer-reject", id=request_id, attempt=attempt, reason=fail_reason[:80], chars=len(text), early=early_why, tail=text[-90:], latin=_stats_latin(text), **_metrics(mod, text))
        # Plan 2: if this attempt already contains a clean, complete prefix, use it
        # immediately instead of paying for more full generations.
        if fail_reason.startswith(("truncated", "repeat")):
            try:
                rescue_text, rescue_ids = _try_salvage(mod, tok, text, fail_reason)
            except Exception as exc:
                rescue_text, rescue_ids = None, None
                _diag(mod, event="hardcut-salvage-error", id=request_id, error=repr(exc)[:120])
            if rescue_text and rescue_ids is not None:
                accepted = True
                accepted_via_salvage = True
                final_attempt = attempt
                answer_ids = rescue_ids
                final_text = rescue_text
                _reward_feedback(mod, request_id, context, arm_id, "salvage", attempt, fail_reason)
                _diag(mod, event="hardcut-answer-salvaged", id=request_id, attempt=attempt, reason=fail_reason[:80], chars=len(rescue_text), **_metrics(mod, rescue_text))
                fail_reason = None
                break
    if accepted and answer_ids is not None:
        out_ids = answer_ids
    elif best_ids:
        # Never pass off a rejected, usually truncated draft as the final answer.
        _diag(mod, event="hardcut-answer-best-discarded", id=request_id, reason=fail_reason, chars=len(best_text or ""))
        fallback = "本轮回答未能完整生成，请提高输出上限或缩短问题后重试。"
        out_ids = tok.encode(fallback, parse_special=True)
        _diag(mod, event="hardcut-fallback", id=request_id, reason=fail_reason)
    else:
        fallback = "本轮回答生成异常，未能整理出可靠正文，请重试。"
        out_ids = tok.encode(fallback, parse_special=True)
        _diag(mod, event="hardcut-fallback", id=request_id, reason=fail_reason)

    if accepted:
        status = "salvaged" if accepted_via_salvage else "accepted"
    else:
        status = "fallback"
    if final_attempt < 0:
        final_attempt = max(0, attempts_run - 1)
    if _Reward is not None:
        try:
            score_doc = _Reward.score_request(status, final_attempt, rejections, fallback_reason=(fail_reason if status == "fallback" else ""))
            record = {"id": request_id, "status": status, "attempt_index": final_attempt, "rejections": rejections, "actions": actions, **score_doc}
            _Reward.finish_request(record)
            _diag(mod, event="reward-result", id=request_id, status=status, attempt_index=final_attempt, rejections=rejections, actions=actions, reward=score_doc.get("reward"), label=score_doc.get("label"), base=score_doc.get("base"), retry_penalty=score_doc.get("retry_penalty"), error_penalty=score_doc.get("error_penalty"))
        except Exception as exc:
            _diag(mod, event="reward-error", id=request_id, where="result", error=repr(exc)[:160])
    stops = list(getattr(service, 'stop_ids', ()) or ())
    if stops and (not out_ids or out_ids[-1] not in stops):
        out_ids = list(out_ids) + [stops[0]]
    for t in out_ids:
        yield t
        yielded += 1


def _salvage_text(mod, text, reason=""):
    """Recover a clean complete prefix from a truncated or tail-repeating draft.

    Try paragraph boundaries from the end backwards, plus the last complete
    Chinese sentence. Every candidate must pass the same tail and quality
    checks as a final answer, so thought leaks and still-broken endings are
    never salvaged.
    """
    rsn = str(reason or "")
    if not (rsn.startswith("truncated") or rsn.startswith("repeat")):
        return None
    stripped = (text or "").rstrip()
    if len(stripped) < 180:
        return None
    candidates = []
    # Paragraph boundaries, newest to oldest. Repeat failures usually have a
    # clean body followed by a looping tail; a boundary before that tail wins.
    upper = len(stripped)
    for frac in (1.0, 0.90, 0.78, 0.66, 0.54, 0.42):
        pos = stripped.rfind("\n\n", max(120, int(len(stripped) * 0.30)), max(121, int(len(stripped) * frac)))
        if pos >= 120 and pos not in candidates:
            candidates.append(pos)
    # Last complete sentence boundary as the fallback for prose without blank lines.
    for i in range(len(stripped) - 1, max(119, int(len(stripped) * 0.50)), -1):
        if stripped[i] in "。！？":
            if i + 1 not in candidates:
                candidates.append(i + 1)
            break
    for cut in candidates:
        piece = stripped[:cut].rstrip()
        if len(piece) < 120 or _bad_tail(piece):
            continue
        try:
            why = mod.detect_bad_answer(piece, final=True)
        except Exception:
            why = None
        if why:
            continue
        return piece
    return None


def _try_salvage(mod, tok, text, reason):
    rescue = _salvage_text(mod, text or "", reason)
    if not rescue:
        return None, None
    polished = mod.polish_answer(rescue) or rescue
    return polished, tok.encode(polished, parse_special=True)


def _stats_latin(text):
    try:
        import re as _re
        _p = _G._prose_text(text) if _G is not None else (text or '')
        _s = _G._MATH_BLOCK.sub(' ', _p) if _G is not None else _p
        return {'w': len(_re.findall(r'[A-Za-z]{3,}', _s)), 'stop': len(_G._EN_STOP.findall(_s))}
    except Exception:
        return None


def _metrics(mod, text):
    try:
        return {"hd8": round(mod._han_dup(text, 8), 3), "d8": round(mod._d8(text), 3), "taild8": round(mod._d8(text[-480:]), 3)}
    except Exception:
        return {}

def install(mod):
    global _G, _ORIG
    _G = mod
    if _ORIG is None:
        _ORIG = mod.guarded_run
    mod.guarded_run = guarded_run
    mod._b2g_hardcut_installed = True
