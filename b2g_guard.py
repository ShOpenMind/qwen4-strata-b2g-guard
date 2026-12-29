"""B2G final-answer guard.

The thinking budget and draft-avoidance code live in cn_policy. This module only
watches the final answer: it withholds answer tokens until they can be checked,
and restarts from the pre-assistant context with a clean final-answer prompt if
the draft leaked chain-of-thought, collapsed into a repetition loop, or ended
empty. It never edits the persisted conversation.
"""
import json
import re
import time
from collections import Counter
from pathlib import Path

import cn_body_guard
from b2g_state import state_dir

_STATE = state_dir()
LOG = _STATE / "b2g-events.jsonl"
REJECT_LOG = _STATE / "b2g-rejected.jsonl"

_THINKING_META = re.compile(
    r"""(?ix)
    (?:^|\n)\s*(?:\#{1,4}\s*)?(?:thinking(?:\s+process)?|thought\s+process|reasoning|analysis|思考过程|思维过程|推理过程)\s*[:：]
    |
    (?:\bthe\s+user\s+(?:wants|is\s+asking|asked|says|requests)\b)
    |
    (?:\blet\s+me\s+(?:think|write|plan|craft|start|analy[sz]e)\b)
    |
    (?:\bi(?:'m|\s+am)\s+being\s+asked\s+to\b)
    |
    (?:\bi\s+(?:need|should|will|must|can)\s+to\s+(?:write|produce|answer|respond|create|continue)\b)
    |
    (?:\bwe\s+(?:need|should|must)\s+to\s+(?:write|produce|respond|answer|continue)\b)
    |
    (?:^|\n)\s*(?:hmm+|wait|okay|alright|let\s+me|let's|the\s+user|now\s+i|i\s+need|i\s+should|i\s+will)\b
    |
    (?:用户(?:想要|要求|希望|问)|用户的问题是|让我(?:先|来)?(?:想|分析|写|组织|回答)|我需要(?:先)?(?:写|回答|分析|组织)|好的[，,]?(?:用户|现在|让我))
    """
)

_CODE_OR_TOOL = re.compile(r"(<tool_call|</tool_call>|<\|tool_call|</\|tool_call>|<tool_start|<function=|```|^\s*[\[{])")
_TOOL_OR_JSON_START = re.compile(r"^\s*(?:<tool_call|<\|tool_call|<tool_start|<function=|\[|\{)")
_FENCED_CODE = re.compile(r"```.*?(?:```|$)", re.S)
_INLINE_CODE = re.compile(r"`[^`\n]*`")


def _prose_text(text):
    """Return prose outside fenced / inline code, preserving the code itself.

    Guard checks operate on this text so a single code block can no longer
    disable CoT-leak, repetition and truncation checks for the whole answer.
    """
    s = _FENCED_CODE.sub("\n", text or "")
    return _INLINE_CODE.sub(" ", s)


def _is_structured(text):
    s = (text or "").strip()
    if not s:
        return False
    if _TOOL_OR_JSON_START.match(s):
        return True
    if s.startswith("```"):
        # A leading fenced block with nothing after it is pure code.
        return not _prose_text(s).strip()
    return False
_HAN = re.compile(r"[\u3400-\u9fff]+")
_ASSISTANT_BLOCK = re.compile(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", re.S)
_THINK_PREFIX = re.compile(r"^\s*<think>.*?</think>\s*", re.S)
_FILLER = re.compile(
    r"(?ix)(?<![a-z])(?:h+m+|hmm+|uh+|umm?|strongest|favorable|unfavorable|"
    r"luck(?:y|ily)?|wait|the\s+user|let\s+me)(?![a-z])"
)


def _diag(**fields):
    try:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _dump_rejected(rid, attempt, reason, text):
    return
    try:
        with REJECT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": rid,
                                "attempt": attempt, "reason": reason, "text": text[:6000]},
                               ensure_ascii=False) + "\n")
    except Exception:
        pass


def _dump_prompt(rid, phase, text):
    return
    try:
        with LOG.with_name("b2g-prompts.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": rid,
                                "phase": phase, "text": text[:12000]}, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _norm(text):
    return re.sub(r"[\W_]+", "", text.lower(), flags=re.UNICODE)


def _d8(text):
    s = _norm(text)
    grams = [s[i:i + 8] for i in range(max(0, len(s) - 7))]
    if not grams:
        return 0.0
    return 1 - len(set(grams)) / len(grams)


def _han_dup(text, k):
    grams = []
    for run in _HAN.findall(text or ""):
        if len(run) >= k:
            grams.extend(run[i:i + k] for i in range(len(run) - k + 1))
    if not grams:
        return 0.0
    return 1 - len(set(grams)) / len(grams)


def _han_count(text):
    return sum(len(x) for x in _HAN.findall(text or ""))

# --- Repetition precision (2026-12): ignore structural Markdown/table/numeric noise. ---
_REP_URL = re.compile(r"https?://[^\s)]+|www\.[^\s)]+", re.I)
_NUMBER_TOKEN = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?:\s*[-~～—–至到/]\s*\d+(?:[.,]\d+)*)*\s*(?:%|％|‰|元/月|元/天|元/小时|元/杯|元/份|元|块|万元|万|美元/月|美元|美金|小时|分钟|秒钟?|天|周|个月|月|年|季度|克|千克|公斤|斤|两|吨|毫升|升|ml|mL|L|g|kg|mg|公里|千米|米|厘米|毫米|km|cm|mm|㎡|平方米|℃|度|次|份|杯|个|只|件|套|台|张|条|项|人|位|家|间|笔|本|页|GB|MB|KB|TB|核|W|V|A|mAh)?", re.I)


def _repetition_text(text):
    """Keep prose/list content, drop table rows and structural repeats."""
    out = []
    for raw in _prose_text(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        line = _REP_URL.sub(" ", line)
        # Markdown tables often repeat product labels, units and price phrases
        # by construction. They are checked for markup completeness elsewhere.
        if line.count("|") >= 2:
            continue
        if re.fullmatch(r"[\s|:：\-—–=]+", line):
            continue
        line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)
        line = re.sub(r"^\s*(?:[-*+•·]\s+|\d+[.)、]\s*|[（(]\d+[)）]\s*)", "", line)
        line = _NUMBER_TOKEN.sub(" ", line)
        line = re.sub(r"[*_\x60~^>]+", " ", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            out.append(line)
    return "\n".join(out)


def _repetition_metrics(text):
    """Repetition judged on non-structural prose; strong evidence is explicit."""
    rep = _repetition_text(text)
    norm = _norm(rep)
    n = len(norm)
    han_n = _han_count(rep)
    hd8 = _han_dup(rep, 8) if rep else 0.0
    d8 = _d8(rep) if rep else 0.0
    taild8 = _d8(rep[-480:]) if rep else 0.0
    units = []
    for part in re.split(r"[。！？!?；;\n]+", rep):
        u = _norm(part)
        if len(u) >= 16:
            units.append(u)
    counts = Counter(units)
    total = sum(len(u) for u in units)
    extra = sum(len(k) * (v - 1) for k, v in counts.items() if v >= 2)
    unit_max = max(counts.values()) if counts else 0
    unit_ratio = (extra / total) if total else 0.0
    grams = Counter(norm[i:i + 24] for i in range(max(0, n - 23)))
    gram_total = sum(grams.values())
    gram_extra = sum(c - 1 for c in grams.values() if c >= 2)
    gram_max = max(grams.values()) if grams else 0
    gram_ratio = (gram_extra / gram_total) if gram_total else 0.0
    rep_unit = bool((unit_max >= 3 and extra >= 32) or (unit_max >= 2 and extra >= 48 and unit_ratio >= 0.18))
    rep_span = bool(gram_max >= 3 and gram_total >= 40 and gram_ratio >= 0.08)
    tail_profile = False
    if n >= 350:
        try:
            tail_profile = bool(cn_body_guard.profile(rep[-640:], live=True))
        except Exception:
            tail_profile = False
    strong = bool(rep_unit or rep_span or (tail_profile and taild8 >= 0.045))
    return {"n": n, "han": han_n, "hd8": hd8, "d8": d8, "taild8": taild8, "strong": strong,
            "rep_unit": rep_unit, "rep_span": rep_span, "tail_profile": tail_profile,
            "unit_max": unit_max, "unit_ratio": round(unit_ratio, 3), "gram_max": gram_max,
            "gram_ratio": round(gram_ratio, 3)}



_EN_STOP = re.compile(r"(?i)\b(?:the|a|an|and|or|of|to|in|on|for|with|is|are|was|were|be|been|being|this|that|these|those|it|its|we|i|you|they|he|she|not|but|if|then|so|as|from|by|at|should|would|could|need|needs|will|can|do|does|did|have|has|had|about|into|than|which|who|what|how|why|when|where)\b")
_MATH_BLOCK = re.compile(r"\$\$.*?\$\$|\$[^$\n]{1,400}\$|\\\(.*?\\\)|\\\[.*?\\\]", re.S)


def _latin_is_cotleak(prose):
    """True only for English prose-like drift, not technical terms or LaTeX.

    Names and titles quoted inside a Chinese answer ("Age of Gold", "The
    Emperor", "there is only war") add a few stopwords without any reasoning
    leak: the Warhammer rejects measured 8-9 of 50-96 Latin words (8-18%).
    Real English prose drift is dense in function words (the LEAK sample is
    28/42 = 67%), so require a stopword *share* as well as a raw count.
    """
    s = _MATH_BLOCK.sub(" ", prose or "")
    words = re.findall(r"[A-Za-z]{3,}", s)
    if len(words) < 25:
        return False, len(words), 0
    stops = _EN_STOP.findall(s)
    dense = len(stops) >= 8 and len(stops) * 100 >= len(words) * 25
    return dense, len(words), len(stops)


_LOWER_EN_WORD = re.compile(r"(?<![A-Za-z])[a-z]{3,}(?![A-Za-z])")


def _language_mix(prose):
    """Chinese answer drifting into word-by-word English prose (2026-12-29).

    Warhammer 2b936c61f6b5: after the cot-leak stopword test was relaxed for
    proper nouns, the answer substituted everyday English for Chinese
    predicates ("immortal being——the Emperor", "fought 数万年").  Proper names
    stay capitalised and few; this drift leaves lowercase English words inside
    a mostly-Chinese text.  Two later probes drifted more mildly and slipped
    past narrower gates: 11:57 aa851f7b2cc5 (1054 Han / 711 Latin / 38
    lowercase) and 12:01 53d956989c20 (2814 Han / 1207 Latin / 58 lowercase).
    The gate therefore accepts latin >= han/3 (>=25% of all Latin+Han
    letters) with >=30 lowercase English words of 3+ letters.  WARHAMMER
    (185 Han, 10 lowercase) and TECH remain below the han>=300 floor.
    """
    han = _han_count(prose)
    if han < 300:
        return False
    latin = len(re.findall(r"[A-Za-z]", prose))
    if latin * 3 < han:
        return False
    return len(_LOWER_EN_WORD.findall(prose)) >= 30


def cot_leak_reason(text):
    """Fast, monotone cot-leak check for use while a draft is streaming."""
    stripped = (text or "").strip()
    if not stripped:
        return None
    if _is_structured(stripped):
        return None
    prose = _prose_text(stripped)
    if not prose.strip():
        return None
    head = prose[:1600]
    if _THINKING_META.search(head):
        return "cot-leak"
    han_n = _han_count(prose)
    if han_n >= 30:
        fills = [m.group(0).lower() for m in _FILLER.finditer(prose)]
        hard = {"hmm", "hm", "hmmm", "the user", "let me", "wait"}
        if len(fills) >= 4 or any(x in hard for x in fills):
            return "cot-leak"
        if han_n >= 100:
            _leak, _lw, _sw = _latin_is_cotleak(prose)
            if _leak:
                return "cot-leak"
            if _language_mix(prose):
                return "lang-mix"
    return None


def detect_bad_answer(text, final=False):
    """Return a short reason when the visible answer is unusable, else None."""
    stripped = (text or "").strip()
    if not stripped:
        return "empty" if final else None
    # Tool calls / JSON must reach the runtime untouched. Pure code blocks are
    # also structured output. For prose mixed with code, only the prose is
    # inspected so code identifiers do not count as repetition or English leak.
    if _is_structured(stripped):
        return None
    prose = _prose_text(stripped)
    if not prose.strip():
        return None
    head = prose[:1600]
    if _THINKING_META.search(head):
        return "cot-leak"
    han_n = _han_count(prose)
    if han_n >= 30:
        fills = [m.group(0).lower() for m in _FILLER.finditer(prose)]
        hard = {"hmm", "hm", "hmmm", "the user", "let me", "wait"}
        if len(fills) >= 4 or any(x in hard for x in fills):
            return "cot-leak"
        if han_n >= 100:
            _leak, _lw, _sw = _latin_is_cotleak(prose)
            if _leak:
                return "cot-leak"
            if _language_mix(prose):
                return "lang-mix"
    # Repetition is evaluated on non-structural prose only (tables, list
    # markers, headings and price/unit numbers are excluded). Clear repeats
    # are rejected/salvaged; borderline density with intact structure is
    # accepted without a full rewrite, as long as no strong signal exists.
    rep = _repetition_metrics(prose)
    rn = rep["n"]
    if rn >= 400:
        rhd8 = rep["hd8"]
        rd8 = rep["d8"]
        if not final:
            extreme = (rep["strong"] or (rep["han"] >= 350 and rhd8 >= 0.11)
                       or (rep["han"] < 200 and rd8 >= 0.11))
            if extreme:
                return "repeat"
        else:
            hard = (rep["strong"] or (rep["han"] >= 350 and rhd8 >= 0.075)
                    or (rep["han"] < 200 and rd8 >= 0.075))
            if hard:
                return "repeat-final"
            soft = ((rep["han"] >= 350 and rhd8 >= 0.035)
                    or (rep["han"] < 200 and rd8 >= 0.035)
                    or rep["taild8"] >= 0.05)
            if soft:
                return "repeat-borderline"
    if final:
        frag = _fragment_reason(prose)
        if frag:
            return frag
    if final and len(stripped) >= 200:
        if stripped.count("```") % 2 == 1:
            return "truncated"
        tail = stripped.rstrip()
        if tail[-1] in "，,、；;：:（(“‘—-" or tail.endswith("**"):
            return "truncated"
    return None


def _piece(tok, t):
    try:
        return tok.decode([t])
    except Exception:
        return ""


def _in_thinking(tok, prompt):
    try:
        tail = tok.decode(list(prompt[-160:]))
    except Exception:
        return False
    pos = tail.rfind("<|im_start|>assistant")
    seg = tail[pos:] if pos >= 0 else tail
    return "<think>" in seg and "</think>" not in seg


def clean_answer_sampling(req, attempt=0):
    out = dict(req or {})
    for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
              "frequency_penalty", "repetition_penalty", "penalty_last_n"):
        out.pop(k, None)
    out.update(temperature=(0.7 if attempt == 0 else 0.6), top_p=0.8, top_k=20, presence_penalty=1.5)
    return out


def _assistant_is_bad(body):
    text = _THINK_PREFIX.sub("", body or "").strip()
    if len(text) < 120:
        return False
    if detect_bad_answer(text, final=True):
        return True
    prose = _prose_text(text)
    if not prose.strip():
        return False
    try:
        if cn_body_guard.profile(prose[-4096:], live=False):
            return True
        if cn_body_guard.profile(prose[-640:], live=True):
            return True
    except Exception:
        pass
    return False


_SELF_NOTE = re.compile(
    r"[（(][^（）()]{0,30}(?:用中文词?写成|用中文写成|应写作|应该写成|正确写法|我是说)[^（）()]{0,30}[）)]"
)
_ASCII_FIXES = {
    "dental": "牙齿",
    "natal": "出生",
    "hardest": "最艰难",
    "outward": "外向",
    "digestive": "消化",
    "strongest": "最强",
    "favorable": "有利",
    "unfavorable": "不利",
    "luck": "运势",
    "luckily": "幸运地",
}


_FRAGMENT_WORDS = None
_FRAGMENT_MATH = re.compile(r"\$\$.*?\$\$|\$[^$\n]{1,400}\$", re.S)
_FRAGMENT_URL = re.compile(r"https?://[^\s)>\]}]+|www\.[^\s)>\]}]+|[\w.+-]+@[\w-]+\.[\w.-]+", re.I)
_FRAGMENT_PATH = re.compile(r"[A-Za-z]:\\[^\s，。；）)]+")
_CLAUSE_SPLIT = re.compile(r"[。！？!?；;\n，,、：:]+")


def _fragment_words():
    """Lazy-load the bundled frequency lexicon; never fail the guard if absent."""
    global _FRAGMENT_WORDS
    if _FRAGMENT_WORDS is None:
        try:
            import b2g_lexicon
            _FRAGMENT_WORDS = set(getattr(b2g_lexicon, "WORDS", ()) or ())
        except Exception:
            _FRAGMENT_WORDS = set()
    return _FRAGMENT_WORDS


def _looks_like_latin_fragment(token, words):
    """Lowercase Latin token that is a cut-off piece or obvious typo.

    Complete lowercase words outside the bundled lexicon are left alone: technical
    names and transliterations must not be rejected just for being uncommon.
    A word-shaped prefix/suffix of a common word is different, e.g.
    "interrupti" -> interruption. We also catch no-vowel consonant strings.
    Capitalised names, acronyms, code spans, URLs and LaTeX are skipped.
    """
    t = token.lower()
    if len(t) < 4 or t in words:
        return None
    if len(t) >= 5 and not re.search(r"[aeiouy]", t):
        return "latin-fragment"
    if len(t) >= 5:
        for w in words:
            if len(w) > len(t) and (w.startswith(t) or w.endswith(t)):
                return "latin-fragment"
    return None


def _fragment_reason(prose):
    """Detect half-words, malformed pieces and repeated phrase fragments.

    Runs only on visible non-code prose of Chinese-dominant answers. English
    answers, code, tool calls and math expressions are not filtered.
    """
    raw = prose or ""
    if not raw.strip():
        return None
    if "\ufffd" in raw:
        return "garbled-text"
    if raw.count("\x60") % 2 == 1:
        return "fragment-markup"
    if raw.count("“") != raw.count("”") or raw.count("「") != raw.count("」") or raw.count("《") != raw.count("》"):
        return "fragment-markup"
    if re.search(r"[，,、；;：:]{3,}|。{3,}|？{3,}|！{3,}", raw):
        return "fragment-markup"
    if _han_count(raw) < 30:
        return None
    scan = _FRAGMENT_MATH.sub(" ", raw)
    scan = _FRAGMENT_URL.sub(" ", scan)
    scan = _FRAGMENT_PATH.sub(" ", scan)
    scan = re.sub(r"</?[A-Za-z][^>\n]{0,80}>", " ", scan)
    words = _fragment_words()
    if words:
        for m in re.finditer(r"[A-Za-z]+(?:['’][A-Za-z]+)?['’]?", scan):
            tok = m.group(0)
            start, end = m.span()
            base = tok.rstrip("'’")
            if not base:
                continue
            if tok != base and tok[-1] in "'’" and base.islower() and len(base) >= 3:
                prev = scan[start - 1] if start > 0 else ""
                nxt = scan[end] if end < len(scan) else ""
                if not prev.isalnum() and not nxt.isalnum():
                    return "latin-fragment"
            prev = scan[start - 1] if start > 0 else ""
            nxt = scan[end] if end < len(scan) else ""
            if prev in "_-./\\@#" or nxt in "_-./\\@#" or nxt.isdigit():
                continue
            if not base.islower():
                continue
            if _looks_like_latin_fragment(base, words):
                return "latin-fragment"
    parts = []
    for part in _CLAUSE_SPLIT.split(raw):
        p = part.strip()
        if not p or "|" in p or p.startswith("#") or "\x60\x60\x60" in p:
            continue
        norm = re.sub(r"[^\w\u3400-\u9fff]+", "", p.lower())
        if len(norm) >= 8:
            parts.append(norm)
    if parts:
        counts = Counter(parts)
        total = sum(len(x) for x in parts)
        extra = sum(len(k) * (v - 1) for k, v in counts.items() if v >= 2)
        runaway = any(v >= 3 and len(k) >= 8 for k, v in counts.items() if v >= 2)
        if extra >= 24 and ((total and extra / total >= 0.18) or runaway):
            return "fragment-repeat"
    return None


def _is_chinese_dominant(text):
    """Only clean English artifacts in answers that are actually Chinese prose.

    Code spans are excluded: a Chinese explanation containing a large Python
    block is still Chinese prose, while an English translation is not.
    """
    prose = _prose_text(text or "")
    han = _han_count(prose)
    if han < 30:
        return False
    latin = len(re.findall(r"[A-Za-z]", prose))
    return han >= latin


def polish_answer(text):
    """Small deterministic cleanup outside protected code/tool output."""
    text = text or ""
    # Tool calls, standalone JSON and pure code blocks are structured output.
    if _is_structured(text) or not _is_chinese_dominant(text):
        return text
    protected = []

    def hold(match):
        protected.append(match.group(0))
        return "\x00%d\x00" % (len(protected) - 1)

    # Protect fenced blocks and inline code first; clean only surrounding prose.
    out = _FENCED_CODE.sub(hold, text)
    out = _INLINE_CODE.sub(hold, out)
    out = _SELF_NOTE.sub("", out)
    for en, zh in _ASCII_FIXES.items():
        out = re.sub(r"(?i)(?<![A-Za-z])" + re.escape(en) + r"(?![A-Za-z])", zh, out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], out)
    return out


def _sanitize_ids(tok, ids):
    """Replace pathological assistant turns in the prompt only.

    Training on long Degenerate histories makes the model imitate broken
    phrases even when a style note tells it not to. The visible transcript is
    untouched; this only removes bad assistant text from the engine prompt.
    """
    try:
        text = tok.decode(list(ids))
    except Exception:
        return list(ids), 0
    count = 0

    def repl(match):
        nonlocal count
        if _assistant_is_bad(match.group(1)):
            count += 1
            return (
                "<|im_start|>assistant\n"
                "（上一轮回答出现生成异常，已省略其内容。请不要沿用其中的措辞或格式。）"
                "<|im_end|>"
            )
        return match.group(0)

    new_text = _ASSISTANT_BLOCK.sub(repl, text)
    if count == 0:
        return list(ids), 0
    try:
        new_ids = tok.encode(new_text, parse_special=True)
        return list(new_ids), count
    except Exception:
        return list(ids), 0


def _strip_generation_tail(tok, ids):
    arr = list(ids or [])
    candidates = (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>assistant\n<think>\n\n</think>",
        "<|im_start|>assistant\n<think></think>\n\n",
        "<|im_start|>assistant\n<think></think>",
        "<|im_start|>assistant\n<think>\n",
        "<|im_start|>assistant\n",
        "<|im_start|>assistant",
    )
    for cand in candidates:
        try:
            c = tok.encode(cand, parse_special=True)
        except Exception:
            continue
        if 0 < len(c) <= len(arr) and arr[-len(c):] == c:
            return arr[:-len(c)]
    try:
        marker = tok.encode("<|im_start|>assistant", parse_special=True)
        for i in range(len(arr) - len(marker), -1, -1):
            if arr[i:i + len(marker)] == marker:
                return arr[:i]
    except Exception:
        pass
    return arr


def _repair_prompt(tok, base_ids, reason, attempt):
    clean_ids, _ = _sanitize_ids(tok, base_ids)
    context = _strip_generation_tail(tok, clean_ids)
    why = {
        "cot-leak": "初稿暴露了内心思考",
        "repeat": "初稿出现重复循环",
        "repeat-final": "初稿出现成片重复",
        "truncated": "初稿篇幅过长被截断",
        "empty": "初稿没有写出正文",
        "latin-fragment": "初稿夹杂英文半截词、拼写残片或乱码字母",
        "garbled-text": "初稿出现乱码字符",
        "fragment-markup": "初稿的标点、引号、加粗或代码标记残缺",
        "fragment-repeat": "初稿出现重复的短句片段",
    }.get(reason, "初稿不合格")
    note = (
        "<|im_start|>system\n"
        f"此前的初稿已被系统丢弃（{why}）。现在请直接写一份给用户的最终答案，不要提及本要求、初稿或丢弃。\n"
        "只写最终正文，不要输出任何思考过程、草稿、自问自答、计划或自我纠错，不要写“用户想要……”“让我……”“我需要……”之类的元话语，也不要写英文草稿或语气词。\n"
        "从头组织答案：句子完整、用常用词、逻辑连贯，不要复用历史 assistant 回复里的病句、生造词或套话；不要重复同一句话、同一段或同一观点，不要循环列举。\n"
        "覆盖用户要求的全部项目；年份、步骤或分项较多时每一项都要写充分且篇幅均衡。依据已有的对话资料回答，不能确定的地方直接说明，不要编造。\n"
        "如果用户要求代码、JSON、表格或原文照录，则优先按用户要求输出。\n"
        "<|im_end|>\n"
    )
    if reason in ("latin-fragment", "garbled-text", "fragment-markup", "fragment-repeat"):
        extra = "不要写英文半截词、拼写乱码或残缺的句子片段；除必要的完整术语或缩写外，正文用完整、规范的中文词语和句子，标点和标记要成对闭合，不要重复同一分句或短语。\n"
        note = note.replace("<|im_end|>\n", extra + "<|im_end|>\n")
    if reason == "truncated":
        note = note.replace(
            "<|im_end|>\n",
            "上一次回答在结尾处被截断。这次请把内容组织得更紧凑：保留全部主要要点、依据和必要细节，删去重复、铺垫和次要例子，使各部分均衡展开并在本次输出上限内完整收尾；不要只写几句概括。\n<|im_end|>\n",
        )
    prefix = "<|im_start|>assistant\n<think></think>"
    return context + tok.encode(note + prefix, parse_special=True)


def guarded_run(service, request_id, base_ids, prompt, pass_max, pass_sampling, cancel, first_gen):
    """Yield the original token stream, except for a checked final-answer span.

    `first_gen` has already been created by the caller. Think tokens pass
    through live. Final-answer tokens are buffered; on failure the buffer is
    discarded and a clean, no-think final answer is generated from the context
    before the assistant turn.
    """
    tok = service.tok
    engine = service.engine
    if "qwen4" not in str(getattr(service, "model_arch", "")).lower():
        yield from first_gen
        return

    phase = "think" if _in_thinking(tok, prompt) else "answer"
    sampling = first_gen and pass_sampling
    gen = first_gen
    if phase == "answer":
        try:
            gen.close()
        except Exception:
            pass
        clean_prompt, removed = _sanitize_ids(tok, prompt)
        if removed:
            prompt = clean_prompt
            _diag(event="history_sanitized", id=request_id, removed=removed,
                  chars=len(tok.decode(list(prompt))))
        sampling = clean_answer_sampling(pass_sampling, 0)
        try:
            import b2g_hardcut as _hc
            _lg_tier, _ = _hc._task_tier(tok, prompt)
            _lg_target = max(480, min(int(getattr(_hc, "TARGET_CHARS", 6000)), int(max(1, pass_max) * 0.85)))
            if _lg_tier == "simple":
                _lg_target = min(_lg_target, 3200)
            else:
                _lg_target = min(_lg_target, 4200)
            prompt = _hc._budget_prompt(tok, prompt, [], _lg_target, 0, tier=_lg_tier)
            _diag(event="guard-length-prompt", id=request_id, target_chars=_lg_target, tier=_lg_tier)
        except Exception as _lg_exc:
            _diag(event="guard-length-prompt-error", id=request_id, error=repr(_lg_exc)[:160])
        gen = engine.generate(prompt, pass_max, sampling, cancel)
    _diag(event="guard_start", id=request_id, phase=phase, p_max=pass_max)
    try:
        _dump_prompt(request_id, phase, tok.decode(list(prompt)))
    except Exception:
        pass

    yielded = 0
    attempt = 0
    entered_answer = phase == "answer"
    buf = []
    cur_prompt = prompt
    cur_phase = phase
    cur_max = pass_max
    cur_sampling = sampling
    accepted = False
    fail_reason = None

    try:
        while True:
            failure = None
            buf = []
            answer_text = ""
            thinking_end = False
            try:
                for t in gen:
                    if t is None:
                        yield None
                        continue
                    if cur_phase == "think":
                        piece = _piece(tok, t)
                        yield t
                        yielded += 1
                        if "</think>" in piece:
                            cur_phase = "answer"
                            entered_answer = True
                        continue
                    buf.append(t)
                    k = len(buf)
                    if k <= 32 or k % 4 == 0:
                        answer_text = tok.decode(buf)
                        why = detect_bad_answer(answer_text, final=False)
                        if why:
                            failure = why
                            break
                if failure is None:
                    answer_text = tok.decode(buf) if buf else ""
                    if cur_phase == "answer":
                        entered_answer = True
                        failure = detect_bad_answer(answer_text, final=True)
                        if not buf and failure is None:
                            failure = "empty"
            finally:
                if failure is not None or cur_phase == "answer":
                    try:
                        gen.close()
                    except Exception:
                        pass

            if cur_phase == "think" and not entered_answer:
                # The pass ended before any closing tag. Leave the existing
                # budget/reasoning-close logic untouched.
                _diag(event="guard_think_end", id=request_id, yielded=yielded)
                return

            if failure is None and buf:
                # Clean final answer: release it in one piece.
                final_text = polish_answer(answer_text)
                out_ids = buf
                if final_text != answer_text:
                    try:
                        out_ids = tok.encode(final_text, parse_special=True)
                        _diag(event="polish", id=request_id, before=len(answer_text), after=len(final_text))
                    except Exception:
                        out_ids = buf
                _diag(event="guard_accept", id=request_id, attempt=attempt, chars=len(answer_text))
                for t in out_ids:
                    yield t
                    yielded += 1
                accepted = True
                return

            # A truly empty reply (or a rejected draft): retry as a fresh,
            # zero-think answer from the context before the assistant turn.
            fail_reason = failure or "empty"
            _dump_rejected(request_id, attempt, fail_reason, answer_text)
            _diag(event="guard_reject", id=request_id, attempt=attempt, reason=fail_reason,
                  chars=len(answer_text), p_chars=len(tok.decode(cur_prompt[-512:]) if cur_prompt else []))
            if attempt >= 2:
                break
            attempt += 1
            cur_prompt = _repair_prompt(tok, base_ids, fail_reason, attempt)
            cur_phase = "answer"
            cur_max = max(1, pass_max - yielded)
            cur_sampling = clean_answer_sampling(pass_sampling, attempt)
            try:
                gen = engine.generate(cur_prompt, cur_max, cur_sampling, cancel)
            except Exception as exc:
                _diag(event="guard_error", id=request_id, error=repr(exc)[:200])
                break

        # Every attempt was rejected. A short honest fallback is better than
        # emitting thousands of repeated or leaked tokens.
        if not accepted:
            fallback = "本轮回答生成异常，未能整理出可靠正文，请重试。"
            fb = tok.encode(fallback, parse_special=True)
            for t in fb:
                yield t
                yielded += 1
            _diag(event="guard_fallback", id=request_id, reason=fail_reason, attempts=attempt + 1)
    except GeneratorExit:
        try:
            gen.close()
        except Exception:
            pass
        raise
