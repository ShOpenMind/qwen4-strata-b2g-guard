"""B2G hard-cut: bounded thinking + a separate, cleanly sampled answer budget."""
import os
import re
import json
import time
import threading
from collections import Counter

try:
    import b2g_reward as _Reward
except Exception:
    _Reward = None

_G = None
_ORIG = None
THINK_CAP = int(os.environ.get("B2G_THINK_CAP", "5144"))
MIN_ANSWER = int(os.environ.get("B2G_MIN_ANSWER", "768"))
MAX_ANSWER_ATTEMPTS = int(os.environ.get("B2G_ANSWER_ATTEMPTS", "3"))
THINK_RATIO = float(os.environ.get("B2G_THINK_RATIO", "0.55"))
TARGET_CHARS = int(os.environ.get("B2G_TARGET_CHARS", "6000"))
# 2026-12-29 (item 3): the answer budget used to be p_max minus the thought,
# i.e. ~124k tokens for a 128k request.  A 3000-char answer needs ~2-4k tokens;
# cap the answer at a sane 8192 so a runaway draft stops in bounded time.
ANSWER_TOKENS_MAX = int(os.environ.get("B2G_ANSWER_TOKENS_MAX", "8192"))
SHORT_ANSWER_CHARS = int(os.environ.get("B2G_SHORT_ANSWER_CHARS", "1600"))
SHORT_ANSWER_TOKENS = int(os.environ.get("B2G_SHORT_ANSWER_TOKENS", "2048"))
# Speed recovery (Plan 5): resume broken drafts instead of paying for another full generation.
CONTINUE_ROUNDS = int(os.environ.get("B2G_CONTINUE_ROUNDS", "2"))
CONTINUE_TOKENS = int(os.environ.get("B2G_CONTINUE_TOKENS", "1536"))
# Retry attempts 1 and 2 share a bounded token allowance; the first attempt is untouched.
RETRY_ANSWER_TOKENS = int(os.environ.get("B2G_RETRY_ANSWER_TOKENS", "4096"))
RETRY_TOTAL_TOKENS = int(os.environ.get("B2G_RETRY_TOTAL_TOKENS", "7168"))
THINK_TUNING_FILE = os.environ.get("B2G_THINK_TUNING_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "think-tuning.json")
_THINK_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n")

try:
    from cn_policy import Monitor as _ThinkMonitor
except Exception:
    _ThinkMonitor = None

# --- Adaptive thinking budget (tiered by request difficulty) ---
# 2026-12-29 round 1: open the caps.  standard had been tuned down to the old
# floor (1024) and stopped mid-plan; raise the floors, initial values and the
# standard ceiling to the same 3072 as hard, give the thought more of
# max_tokens (0.22 -> 0.45), and drop the downward ratchet (budget-bound
# successes no longer lower the cap).
# 2026-12-29 round 2 (user request): floors 1536 -> 2048, standard initial
# 3072 -> 4096, hard initial 3072 -> 5144, standard ceiling 3072 -> 5144,
# THINK_CAP 3072 -> 5144, THINK_LADDER += 4096/5144.  cn_policy.Monitor's
# caps were raised to 6144 in the same round so the server never wraps
# before the hardcut does.
_BUDGET_FLOORS = {"simple": 256, "standard": 2048, "hard": 2048}
_BUDGET_INITIAL = {"simple": 384, "standard": 4096, "hard": 5144}
_BUDGET_CEILINGS = {"simple": 768, "standard": 5144, "hard": 5144}
THINK_LADDER = (256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 5144)
# 2026-12-27: soft landing.  The old path injected "\n</think>\n\n" the moment
# the budget ran out, in the middle of a sentence, so the visible thinking
# stopped abruptly.  Now a short note is written INSIDE the thought and the
# model gets a little grace to close </think> itself (shared solver, capped so
# the answer keeps most of its room).
THINK_NOTE = (os.environ.get("B2G_THINK_NOTE") or (
    "\n\n（我的思考预算到了：现在用一两句话收束上面的思路，不要再展开新的分析；讲完就立即结束思考，开始写正式回答。）\n\n")).replace("</think>", "")
# 2026-12-29 loop soft landing: a repeated thought used to be cut with a hard
# </think> at the loop point.  Write one short note inside the thought and
# give the same small grace to wind down and close the thought itself.
THINK_LOOP_NOTE = (os.environ.get("B2G_THINK_LOOP_NOTE") or (
    "\n\n（你刚才在同一个地方反复打转。不要再纠结这一点，直接收束思路，开始写正式回答。）\n\n")).replace("</think>", "")
THINK_GRACE_SHARE = float(os.environ.get("B2G_THINK_GRACE_SHARE", "0.25"))
THINK_GRACE_MIN = int(os.environ.get("B2G_THINK_GRACE_MIN", "128"))
THINK_GRACE_MAX = int(os.environ.get("B2G_THINK_GRACE_MAX", "512"))
BUDGET_STATE_FILE = os.environ.get("B2G_BUDGET_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "budget-tuning.json")
BUDGET_ADAPT = os.environ.get("B2G_BUDGET_ADAPT", "1") != "0"
_BUDGET_LOCK = threading.Lock()
_TIER_SIMPLE_RE = re.compile(r"(?i)(?:翻译|译成|摘要|概括|总结|提炼|改写|润色|校对|纠错|格式(?:化|整理)|整理成|分类|列(?:出|个|一下)|简单(?:说|讲|介绍|回答)|是什么|什么意思|你好|谢谢|translate|summari[sz]e|rewrite|proofread|format|list the|what is|who is|define|hello|thanks)")
_TIER_HARD_RE = re.compile(r"(?i)(?:证明|推导|求解|算法|复杂度|架构|分布式|并发|数据库设计|调试|排查.*(?:根因|原因)|根因|深入分析|详细分析|全面分析|论证|对比分析|评估.*(?:方案|风险)|商业计划|创业|融资|财务|预算|盈利|定价|市场分析|研究|论文|代码审查|重构|性能优化|安全审计|协议|编译器|统计|概率|微积分|方程|prove|derive|algorithm|complexity|architect|distributed|concurren|security audit|root cause|debug|deep dive|business plan|financial|forecast|research|thesis|protocol|compiler|statistic|probability|calculus|equation|benchmark|refactor|optimi[sz]e|trade-?off)")

def _task_tier(tok, prompt):
    try:
        text = tok.decode(list(prompt))
    except Exception:
        return "standard", ""
    marks = list(re.finditer(r"<\|im_start\|>user\n", text))
    if marks:
        seg = text[marks[-1].end():]
        seg = seg.split("<|im_end|>", 1)[0]
        seg = re.sub(r"<system-reminder>.*?</system-reminder>", " ", seg, flags=re.S)
    else:
        seg = text[-3000:]
    seg = seg[-3000:]
    hard = bool(_TIER_HARD_RE.search(seg))
    simple = bool(_TIER_SIMPLE_RE.search(seg))
    if hard and simple:
        return "standard", seg
    if hard or len(seg) >= 600:
        return "hard", seg
    if simple:
        return "simple", seg
    return "standard", seg


_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _cn_number(raw):
    """Parse simple Chinese numerals like 三千 / 一万二千; None when unsure."""
    total = 0
    cur = 0
    for ch in raw:
        if ch in _CN_DIGITS:
            cur = _CN_DIGITS[ch]
        elif ch == "十":
            total += (cur or 1) * 10
            cur = 0
        elif ch == "百":
            total += (cur or 1) * 100
            cur = 0
        elif ch == "千":
            total += (cur or 1) * 1000
            cur = 0
        elif ch == "万":
            total = (total + cur) * 10000
            cur = 0
        else:
            return None
    return total + cur


def _requested_chars(tok, prompt):
    """Length the user asked for in the last user message ("3000字" etc.).

    2026-12-29 (item 3): the standard target used to be a fixed 4200 chars even
    when the user said "3000 字".  Read that number so the answer length
    guidance follows the request; later turns without a number keep the old
    default.
    """
    try:
        text = tok.decode(list(prompt))
    except Exception:
        return None
    marks = list(re.finditer(r"<\|im_start\|>user\n", text))
    if marks:
        seg = text[marks[-1].end():]
        seg = seg.split("<|im_end|>", 1)[0]
        seg = re.sub(r"<system-reminder>.*?</system-reminder>", " ", seg, flags=re.S)
    else:
        seg = text[-3000:]
    seg = seg[-1500:]
    vals = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*([千万])?\s*个?\s*(?:汉字|字|词|words?)", seg, re.I):
        try:
            n = float(m.group(1)) * (10000 if m.group(2) == "万" else 1000 if m.group(2) == "千" else 1)
        except Exception:
            continue
        if 200 <= n <= 200000:
            vals.append(int(round(n)))
    for m in re.finditer(r"([一二两三四五六七八九十百千万]{2,8})\s*个?\s*(?:汉字|字)", seg):
        n = _cn_number(m.group(1))
        if n and 200 <= n <= 200000:
            vals.append(int(n))
    return vals[-1] if vals else None


def _budget_state_load():
    try:
        with open(BUDGET_STATE_FILE, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _budget_state_save(state):
    try:
        tmp = BUDGET_STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False)
        os.replace(tmp, BUDGET_STATE_FILE)
    except Exception:
        pass


def _budget_cap_for(tier, state=None):
    state = state if isinstance(state, dict) else _budget_state_load()
    floor = _BUDGET_FLOORS.get(tier, 512)
    ceil = _BUDGET_CEILINGS.get(tier, 768)
    rec = state.get(tier) if isinstance(state.get(tier), dict) else {}
    try:
        cap = int(rec.get("cap", _BUDGET_INITIAL.get(tier, 512)))
    except Exception:
        cap = _BUDGET_INITIAL.get(tier, 512)
    return max(floor, min(ceil, cap))


def _update_budget_state(state, tier, status, rejections, think_end):
    """Upgrade after exhausted quality; never lower on budget-bound success (2026-12-29)."""
    floor = _BUDGET_FLOORS.get(tier, 512)
    ceil = _BUDGET_CEILINGS.get(tier, 768)
    rec = state.get(tier) if isinstance(state.get(tier), dict) else {}
    cap = _budget_cap_for(tier, {tier: rec})
    bad = int(rec.get("bad", 0) or 0)
    good = int(rec.get("good", 0) or 0)
    rejs = [str(x) for x in (rejections or [])]
    trunc = sum(1 for x in rejs if x.startswith("truncated"))
    need_up = (status == "fallback") or (trunc >= 2) or (trunc >= 1 and len(rejs) >= 2)
    changed = None
    if need_up:
        bad += 1
        good = 0
        if bad >= 1 and cap < ceil:
            nxt = next((x for x in THINK_LADDER if x > cap), cap)
            nxt = min(ceil, nxt)
            if nxt > cap:
                changed = ("up", cap, nxt)
                cap = nxt
            bad = 0
    elif status in ("accepted", "salvaged"):
        bad = 0
        # 2026-12-29: no automatic downward ratchet any more.  A budget-bound
        # success only says the cap was enough, not that it was too much: the
        # old 4-win ratchet pulled standard 1536 -> 1024 within hours and that
        # is what made the answers feel capped.  Keep the earned headroom.
        good = 0
    else:
        good = 0
    state[tier] = {"cap": cap, "bad": bad, "good": good}
    return changed


def _budget_feedback(mod, request_id, tier, status, rejections, think_end):
    if not BUDGET_ADAPT:
        return
    try:
        with _BUDGET_LOCK:
            state = _budget_state_load()
            changed = _update_budget_state(state, tier, status, rejections, think_end)
            _budget_state_save(state)
        if changed:
            _diag(mod, event="hardcut-budget-adapt", id=request_id, tier=tier, direction=changed[0], old=changed[1], new=changed[2], status=status, rejections=rejections)
    except Exception as exc:
        _diag(mod, event="hardcut-budget-error", id=request_id, error=repr(exc)[:160])


def _think_grace(budget, pmax=0):
    """How many extra thinking tokens the model gets to wrap up after THINK_NOTE."""
    try:
        g = int(max(THINK_GRACE_MIN, min(THINK_GRACE_MAX, int(budget) * THINK_GRACE_SHARE)))
    except Exception:
        g = THINK_GRACE_MIN
    if pmax and int(pmax) > 0:
        # The answer keeps most of its room: never spend more than a quarter
        # of what max_tokens leaves past the budget (same rule as the server's
        # own soft landing).
        g = min(g, max(0, (int(pmax) - int(budget)) // 4))
    return max(0, int(g))


def _thought_loop_reason(text):
    """High-confidence exact-loop detector for thinking. Ignores short enumerations."""
    raw = str(text or "").replace("<think>", " ").replace("</think>", " ")
    tail = re.sub(r"[^\w\u3400-\u9fff]+", "", raw.lower())[-1800:]
    if len(tail) < 120:
        return None
    grams = Counter(tail[i:i + 20] for i in range(len(tail) - 19))
    total = len(grams)
    if total:
        top = max(grams.values())
        repeated = sum(c - 1 for c in grams.values() if c >= 2)
        ratio = repeated / total
        if (top >= 3 and repeated >= 16 and ratio >= 0.08) or (top >= 4 and ratio >= 0.12):
            return "repeat-ngram"
    parts = []
    for p in re.split(r"[。！？!?\n；;]+", raw[-2200:]):
        q = re.sub(r"[^\w\u3400-\u9fff]+", "", p.lower())
        if len(q) >= 16:
            parts.append(q)
    if parts:
        counts = Counter(parts)
        total_chars = sum(len(x) for x in parts)
        extra = sum(len(k) * (v - 1) for k, v in counts.items() if v >= 2)
        if total_chars and extra >= 40 and (max(counts.values()) >= 3 or extra / total_chars >= 0.30):
            return "repeat-sentence"
    return None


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


def _attempt_budget_for(attempt, answer_max, retry_tokens_used):
    """Cap retry generations while leaving the first attempt's quality untouched."""
    if attempt <= 0:
        return int(answer_max)
    left = max(0, RETRY_TOTAL_TOKENS - int(retry_tokens_used))
    if left < 256:
        return 0
    cap = RETRY_ANSWER_TOKENS
    if attempt >= 2:
        cap = min(cap, SHORT_ANSWER_TOKENS)
    return max(256, min(int(answer_max), int(cap), left))


def _answer_why(mod, tok, text, buf, budget, early, engine, tool_call=False):
    """One shared final-quality decision used by fresh, continued, and retry drafts."""
    try:
        why = None if tool_call else mod.detect_bad_answer(text, final=True)
    except Exception:
        why = None
    if early == "cot-leak":
        why = "cot-leak"
    elif early == "repeat" and why in (None, "repeat-borderline"):
        why = "repeat"
    elif early and why is None:
        why = str(early)
    eos_ids = set(getattr(engine, "batch_eos_ids", ()) or ())
    if len(buf) >= budget and (not buf or buf[-1] not in eos_ids):
        why = "truncated"
    elif why is None and _bad_tail(text):
        why = "truncated"
    return why


def _collect_answer(engine, prompt, budget, sampling, cancel, tok, mod=None):
    """Collect one answer pass, aborting obvious thought-leak or looping drafts early.

    cot-leak keeps its existing every-16-token monotone check.  In addition,
    after 384 tokens we periodically ask the existing non-final repetition
    detector; once a draft is already doomed by repetition, stop paying for
    more tokens and let continuation/salvage/retry recover it.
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
                        partial = tok.decode(buf)
                    except Exception:
                        partial = ""
                    if partial:
                        try:
                            what = mod.cot_leak_reason(partial)
                        except Exception:
                            what = None
                        if what is None and len(buf) >= 384 and len(buf) % 32 == 0:
                            try:
                                probe = mod.detect_bad_answer(partial, final=False)
                            except Exception:
                                probe = None
                            if isinstance(probe, str) and probe.startswith("repeat") and partial.count("|") >= 6:
                                # Markdown tables naturally repeat column labels and short
                                # price phrases. Never cut a live table on the partial
                                # repetition heuristic; the final answer check still applies.
                                probe = None
                            if isinstance(probe, str) and (probe.startswith("repeat") or probe == "cot-leak"):
                                what = probe
                        if what:
                            early = str(what)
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


def _continue_truncated(engine, prompt, buf, text, budget, sampling, cancel, tok, mod, tool_call=False):
    """Resume a truncated draft from its own tokens within the same attempt budget."""
    if tool_call or not buf:
        return buf, text, 0, 0, None, None
    stops = set(getattr(engine, "batch_eos_ids", ()) or ())
    base = list(buf)
    used = 0
    rounds = 0
    last_early = None
    why = None
    for _ in range(max(0, CONTINUE_ROUNDS)):
        headroom = int(budget) - len(base)
        if headroom < 64:
            break
        take = min(max(64, CONTINUE_TOKENS), headroom)
        prefix = list(base)
        while prefix and prefix[-1] in stops:
            prefix.pop()
        if not prefix:
            break
        add_buf, _add_text, early = _collect_answer(engine, list(prompt) + prefix, take, sampling, cancel, tok, mod=mod)
        if not add_buf:
            break
        base = prefix + list(add_buf)
        used += len(add_buf)
        rounds += 1
        text = tok.decode(base) if base else ""
        last_early = early
        why = _answer_why(mod, tok, text, base, budget, early, engine, tool_call=False)
        if why is None or early is not None:
            break
        if not str(why).startswith("truncated"):
            break
    return base, text, rounds, used, last_early, why


def _budget_prompt(tok, prompt, thought_ids, max_chars, attempt, reason="", style="standard", tier="standard"):
    """Put a soft, user-invisible length target before the assistant turn."""
    if attempt == 0:
        lead = "请写一份完整、可独立阅读的最终回复。"
    elif style == "concise":
        lead = "上一稿不合格或中途截断。这一次请写一版条理清楚、重点突出的完整回答：先给结论和关键要点，再补充必要的解释、例子或步骤，删去重复与无关铺垫，但不要省略用户要求的要点，务必写完结尾。"
    elif style == "checklist":
        lead = "上一稿不合格或中途截断。这一次请直接输出结构清楚、逐项覆盖的定稿：每个要点独立成段，不重复、不跳项；不要写思考、草稿或对上次失败的说明，确保最后一句完整结束。"
    elif style == "direct":
        lead = "上一稿未被接受。不要再试探或解释原因，直接从第一个要点写起，每条建议和每个章节都写完整，全文结束时必须有完整收尾。"
    elif reason.startswith("lang-mix"):
        lead = "上一次初稿把大量普通词语写成了英文，中文里夹着英文日常词，读起来很不顺。这一次请全文使用通顺的简体中文；专有名词、缩写或通用技术术语首次出现时可以括注原文，但不要把普通动词、名词或形容词换成英文。同时保持完整、充实的篇幅，不要因为改语言而大幅缩短内容、合并章节或只写几句概括，并把全部要点写到自然收尾。"
    elif attempt >= 2:
        lead = "前两次回答不合格或中途截断。这一次只写一版简短、直接的回答：只保留用户最需要的主要内容，不写长篇，务必把结尾写完。"
    elif reason.startswith("repeat"):
        lead = "上一次初稿因后段重复或篇幅过长未被接受。这一次请保持完整、充实的篇幅（不要大幅缩短、合并章节或只写概括），删去重复措辞和重复例子，均匀展开各要点，写完最后一部分并自然收尾。"
    elif reason.startswith("cot-leak"):
        lead = "上一次初稿混入了思考草稿或内心推演。这一次请直接从面向用户的最终回答写起，不要复述思考、自问自答或写草稿；同时保持完整、充实的篇幅，不要因为避开草稿而大幅缩短内容、合并章节或只写几句概括，并把全部要点写到自然收尾。"
    else:
        lead = "上一次初稿不合格或中途截断；这一次要求更高：更精炼、不重复，并写完最后一部分。"
    if attempt > 0 and reason:
        if reason.startswith(("latin-fragment", "garbled-text")):
            lead += "上一稿出现英文半截词、拼写残片或乱码字母。请只使用完整、必要的中文词语或通用术语，不写残缺的英文单词和乱码。"
        elif reason.startswith("fragment-markup"):
            lead += "上一稿存在未闭合的标点、引号、加粗或代码标记。请确保所有符号成对闭合，不留下残缺片段。"
        elif reason.startswith("fragment-repeat"):
            lead += "上一稿出现重复的短句或短语片段。请删除重复分句，用不同的说法表达不同意思，保持句子完整。"
    if attempt == 0 and style == "standard" and max_chars >= 1600:
        ratio = 0.65 if tier != "simple" else 0.45
        floor_chars = max(900, min(max_chars - 200, int(max_chars * ratio)))
        length_rule = (
            "否则，面向用户的正文请写成完整、充实的回答：一般应展开到约 %d 至 %d 字，内容需要时写到接近上限。"
            "（用户明确要求简短、只要一句话或清单，或是问候、翻译、照录原文时，以用户要求为准，不要为凑字拉长。）"
            "除非用户只要简短答案，否则不要只给纲要、结论或两三句概述：先直接回答，再分方面展开；"
            "逐项说明原因、依据或原理，补充具体例子、数据或实际做法，并指出适用条件、局限或常见误区；"
            "要点较多时每个要点独立写清楚，不要合并或省略。如果问题包含多个并列要求（例如既要推荐又要说明怎么学、既要方法又要时间安排），每个要求单独成节充分展开，不能只答一半或用一两句带过；不要用“如果需要我可以再继续”代替完整回答，可以在内容完整后提供延伸帮助，但不能因此省略正文。内容完整后自然收尾，不要用重复、空话或无关内容凑字数。"
            % (floor_chars, max_chars)
        )
    elif attempt == 0:
        length_rule = "否则，面向用户的正文请尽量写得完整、充实（本次输出上限约 %d 字；用户明确要求简短时从其要求）。先回答核心问题，再补充原因、例子或具体做法，不写空话，不重复，写完自然收尾。" % max_chars
    elif attempt == 1 and reason.startswith("repeat"):
        length_rule = "否则，面向用户的正文请保持完整充实的篇幅：保留全部主要要点、依据和必要解释，均匀展开各部分，删去重复措辞和重复例子，不要大幅缩短，不要只写几句概括，确保在约 %d 字内写完并自然收尾。" % max_chars
    elif attempt == 1 and reason.startswith("cot-leak"):
        length_rule = "否则，面向用户的正文请直接从最终答案写起，不要夹杂思考、草稿或自我纠错；保持完整充实的篇幅：保留全部主要要点、依据和必要解释，均匀展开各部分，不要大幅缩短，不要只写几句概括，确保在约 %d 字内写完并自然收尾。" % max_chars
    elif attempt == 1 and reason.startswith("lang-mix"):
        length_rule = "否则，面向用户的正文请全文用通顺的简体中文来写：除必须保留的专有名词、缩写、数据或单位外，不要把普通词语写成英文；保持完整充实的篇幅：保留全部主要要点、依据和必要解释，均匀展开各部分，不要大幅缩短，不要只写几句概括，确保在约 %d 字内写完并自然收尾。" % max_chars
    else:
        length_rule = "否则，面向用户的正文请写完整但更紧凑：保留所有主要要点、依据和必要解释，删去重复、铺陈和次要例子，确保在约 %d 字内写完并自然收尾，不要只写几句概括。" % max_chars
    note = (
        "<|im_start|>system\n"
        + lead
        + "如果用户明确要求创建/修改文件、运行命令或使用其他工具，请直接输出完整、合法的工具调用，不要写解释、思考或草稿。"
        + length_rule
        + "先保证用户要求的全部要点和章节结构都写完，再补充细节，不要重复表格和结论。"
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
    tier, _tier_text = _task_tier(tok, prompt)
    tier_cap = _budget_cap_for(tier)
    if pmax > 0:
        think_limit = min(int(THINK_CAP), int(tier_cap), max(64, int(pmax * THINK_RATIO)))
        budget = max(64, min(think_limit, max(64, pmax - max(256, MIN_ANSWER))))
        answer_max = max(256, pmax - budget)
    else:
        budget = min(int(THINK_CAP), int(tier_cap))
        answer_max = 2048
    _diag(mod, event="hardcut-start", id=request_id, think_budget=budget, answer_reserve=answer_max, p_max=pmax, tier=tier, tier_cap=tier_cap, grace=_think_grace(budget, pmax))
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
    nudged = False

    def _consume_thought(gen, cap, check_loop=True):
        """One thinking stream: until </think>, a loop, or cap tokens."""
        nonlocal closed_early, first_error, loop_reason, yielded, loop_mon
        try:
            for t in gen:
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
                if check_loop and loop_mon is not None:
                    try:
                        if loop_mon.feed(t, piece, yielded, True) and loop_mon.hit:
                            loop_reason = str(loop_mon.hit)
                    except Exception:
                        loop_mon = None
                if check_loop and not loop_reason and yielded >= 128 and yielded % 32 == 0:
                    try:
                        _lr = _thought_loop_reason(tok.decode(thought_ids))
                    except Exception:
                        _lr = None
                    if _lr:
                        loop_reason = _lr
                if check_loop and loop_reason:
                    break
                if yielded >= cap:
                    break
        except GeneratorExit:
            _close(gen)
            raise
        except Exception as exc:
            first_error = repr(exc)[:200]
            _diag(mod, event="hardcut-think-error", id=request_id, error=first_error)
        finally:
            _close(gen)

    yield from _consume_thought(first_gen, budget)

    if loop_reason:
        _diag(mod, event="hardcut-thought-loop", id=request_id, at=yielded, signal=loop_reason, budget=budget)

    # 2026-12-29: the loop cut used to hard-close the thought at the loop point
    # (no nudge).  Ask the model once to stop circling and let it close
    # </think> itself inside the same small grace window.
    if not closed_early and loop_reason and first_error is None:
        loop_grace = _think_grace(budget, pmax)
        try:
            loop_note_ids = tok.encode(THINK_LOOP_NOTE, parse_special=True)
        except Exception:
            loop_note_ids = []
        if loop_note_ids and loop_grace > 0 and (pmax <= 0 or yielded + len(loop_note_ids) + 256 < pmax):
            nudged = True
            for nid in loop_note_ids:
                thought_ids.append(nid)
                yielded += 1
                yield nid
            _diag(mod, event="hardcut-think-loop-nudge", id=request_id, at=yielded,
                  note_tokens=len(loop_note_ids), grace=loop_grace, signal=loop_reason, budget=budget)
            loop_gen = None
            try:
                loop_gen = engine.generate(list(prompt) + list(thought_ids), int(loop_grace), pass_sampling, cancel)
            except Exception as exc:
                _diag(mod, event="hardcut-think-loop-grace-error", id=request_id, error=repr(exc)[:200])
            if loop_gen is not None:
                yield from _consume_thought(loop_gen, yielded + int(loop_grace), check_loop=False)

    # 2026-12-27 soft landing: when the budget is spent with the thought still
    # open, write a short note inside the thought and let the model wind down
    # and close </think> itself.  Only hard-close if it still does not.
    grace = _think_grace(budget, pmax)
    if (not closed_early and not loop_reason and first_error is None
            and yielded >= budget and grace > 0):
        try:
            note_ids = tok.encode(THINK_NOTE, parse_special=True)
        except Exception:
            note_ids = []
        if note_ids and (pmax <= 0 or yielded + len(note_ids) + 256 < pmax):
            nudged = True
            for nid in note_ids:
                thought_ids.append(nid)
                yielded += 1
                yield nid
            _diag(mod, event="hardcut-think-nudge", id=request_id, at=yielded,
                  note_tokens=len(note_ids), grace=grace, budget=budget)
            grace_gen = None
            try:
                grace_gen = engine.generate(list(prompt) + list(thought_ids), int(grace), pass_sampling, cancel)
            except Exception as exc:
                _diag(mod, event="hardcut-think-grace-error", id=request_id, error=repr(exc)[:200])
            if grace_gen is not None:
                yield from _consume_thought(grace_gen, yielded + int(grace))

    if not closed_early:
        close_text = "\n</think>\n\n"
        close_ids = tok.encode(close_text, parse_special=True)
        for cid in close_ids:
            thought_ids.append(cid)
            yield cid
            yielded += 1
        _diag(mod, event="hardcut-cut", id=request_id, at=yielded,
              reason=("loop:" + loop_reason if loop_reason else ("grace" if nudged else "budget")),
              think_error=first_error, nudged=nudged)
    else:
        _diag(mod, event=("hardcut-nudged-natural" if nudged else "hardcut-natural"), id=request_id, at=yielded)

    try:
        base_prompt = list(prompt)
    except Exception:
        base_prompt = list(base_ids)
    answer_max = max(256, pmax - yielded) if pmax > 0 else 2048
    if ANSWER_TOKENS_MAX > 0:
        answer_max = min(answer_max, ANSWER_TOKENS_MAX)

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
    retry_tokens_used = 0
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
        attempt_budget = _attempt_budget_for(attempt, answer_max, retry_tokens_used)
        if attempt >= 1:
            if attempt_budget <= 0:
                _diag(mod, event="hardcut-retry-budget-exhausted", id=request_id, attempt=attempt, used=retry_tokens_used, limit=RETRY_TOTAL_TOKENS)
                break
            _diag(mod, event="hardcut-retry-budget", id=request_id, attempt=attempt, answer_budget=attempt_budget, used=retry_tokens_used, limit=RETRY_TOTAL_TOKENS)
        target_chars = max(480, min(TARGET_CHARS, int(answer_max * 0.85 * (0.75 ** attempt))))
        try:
            target_chars = max(480, int(target_chars * float(arm.get("target_scale", 1.0)))) if arm else target_chars
        except Exception:
            pass
        if tier == "simple":
            target_chars = min(target_chars, 3200)
        elif str(arm.get("style", "standard")) == "standard":
            target_chars = min(target_chars, 4200)
        asked_chars = _requested_chars(tok, prompt)
        if asked_chars:
            target_chars = max(480, min(TARGET_CHARS, asked_chars))
        if attempt >= 2:
            target_chars = min(target_chars, SHORT_ANSWER_CHARS)
        answer_prompt = _budget_prompt(tok, base_prompt, thought_ids, target_chars, attempt, fail_reason or "", style=str(arm.get("style", "standard")) if arm else "standard", tier=tier)
        if _Reward is not None:
            _diag(mod, event="reward-pick", id=request_id, attempt=attempt, context=context, arm=arm_id, style=str(arm.get("style", "standard")) if arm else "standard", temperature=sampling.get("temperature"), target_chars=target_chars, answer_max=attempt_budget)
        _diag(mod, event="hardcut-answer-start", id=request_id, attempt=attempt, answer_max=attempt_budget, short=attempt >= 2)
        _diag(mod, event="hardcut-answer-budget", id=request_id, attempt=attempt, target_chars=target_chars, asked=asked_chars, think_at=yielded)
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
        why = _answer_why(mod, tok, text, buf, attempt_budget, early_why, engine, tool_call=tool_call)
        if why == "repeat-borderline":
            _diag(mod, event="hardcut-repetition-borderline", id=request_id, attempt=attempt, chars=len(text), **_metrics(mod, text))
            why = None
        if why == "truncated" and not tool_call:
            cb, ct, crounds, cadded, cearly, cwhy = _continue_truncated(
                engine, answer_prompt, buf, text, attempt_budget, sampling, cancel, tok, mod, tool_call=tool_call)
            if crounds:
                buf, text, early_why, why = cb, ct, cearly, cwhy
                _diag(mod, event="hardcut-answer-continued", id=request_id, attempt=attempt, rounds=crounds, added_tokens=cadded, chars=len(text), why=(str(why) if why else None), **_metrics(mod, text))
                if best_text is None or len(text) > len(best_text):
                    best_text = text
                    best_ids = buf
        if attempt >= 1:
            retry_tokens_used += len(buf)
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
        # Debug aid: keep the full rejected draft (the event only has a tail).
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "b2g-rejected.jsonl"), "a", encoding="utf-8") as _fh:
                _fh.write(json.dumps({"ts": time.time(), "id": request_id, "attempt": attempt, "reason": fail_reason, "text": text}, ensure_ascii=False) + "\n")
        except Exception:
            pass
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
    if closed_early:
        think_end = "nudged" if nudged else "natural"
    elif loop_reason:
        think_end = "loop:" + str(loop_reason)
    else:
        think_end = "budget"
    # A nudged wrap-up is still a budget-bound, clean win (the old "budget").
    _budget_feedback(mod, request_id, tier, status, rejections,
                     ("budget" if think_end == "nudged" else think_end))
    _diag(mod, event="hardcut-think-result", id=request_id, tier=tier, tier_cap=tier_cap, think_budget=budget, think_at=yielded, end=think_end, status=status)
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
    """Recover a clean prefix from a truncated draft or a repeating tail.

    Try complete sentence boundaries from newest to oldest first, then
    paragraph and line boundaries. For repetition, dropping just the looping
    tail sentences keeps far more of the useful answer than a coarse fractional
    cut. Every candidate must still pass the full final quality check.
    """
    rsn = str(reason or "")
    if not (rsn.startswith("truncated") or rsn.startswith("repeat")):
        return None
    stripped = (text or "").rstrip()
    if len(stripped) < 180:
        return None
    lower = max(120, int(len(stripped) * 0.30))
    candidates = set()
    # Newest complete sentences first: for a repeating tail this removes only
    # the duplicated suffix, and for truncation it drops only the broken final
    # sentence. Keep closing quotes/brackets that belong to the sentence.
    found = 0
    for i in range(len(stripped) - 1, lower - 1, -1):
        if stripped[i] in "。！？!?":
            end = i + 1
            while end < len(stripped) and stripped[end] in "”’\"』」）)】]":
                end += 1
            if end < len(stripped) and end not in candidates:
                candidates.add(end)
                found += 1
                if found >= 24:
                    break
    # Paragraph boundaries, then any line boundary (lists/tables). These are
    # tried before older sentence cuts because they retain more structure.
    for sep, limit in (("\n\n", 12), ("\n", 16)):
        pos = len(stripped)
        n = 0
        while n < limit:
            pos = stripped.rfind(sep, lower, pos)
            if pos <= lower:
                break
            if pos not in candidates:
                candidates.add(pos)
                n += 1
    for cut in sorted(candidates, reverse=True):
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
        out = {"hd8": round(mod._han_dup(text, 8), 3), "d8": round(mod._d8(text), 3), "taild8": round(mod._d8(text[-480:]), 3)}
        try:
            rep = mod._repetition_text(text)
            out.update({"rhd8": round(mod._han_dup(rep, 8), 3), "rd8": round(mod._d8(rep), 3)})
        except Exception:
            pass
        return out
    except Exception:
        return {}

def install(mod):
    global _G, _ORIG
    _G = mod
    if _ORIG is None:
        _ORIG = mod.guarded_run
    mod.guarded_run = guarded_run
    mod._b2g_hardcut_installed = True
