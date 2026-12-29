"""B2G search-flow: resolve question nouns with web_search first, then reason and answer."""
import json
import re
import time
from pathlib import Path
from b2g_state import state_dir

EVENTS = state_dir() / "b2g-events.jsonl"

PRE_DIRECTIVE = (
    "【检索优先流程·当前尚未检索】拿到问题后先不要凭记忆作答。先识别问题里的名词，再用 web_search 确认它指什么、是否存在、来源是什么，最后才回答。"
    "尤其是产品名、型号、代码、缩写、品牌、人名、地名、组织、作品、事件、网络梗、外语词和偏僻术语；即使你自认为认识，也要先查证。"
    "在搜索结果返回之前，不要凭记忆展开长篇推理或给出最终结论；只做确定搜索词所需的最少思考，然后立即发起 web_search 调用。"
    "只做确定搜索词所需的最少思考，通常先查最关键、最可能指代不明的名词（可以一次多个互补查询），不要反复搜索同一内容。"
    "只有下面这些明显不需要外部资料的任务可以直接处理：纯计算、纯逻辑/数学推导、普通代码调试、基于用户已给材料的改写/翻译/总结、寒暄。"
    "注意：介绍已有作品、系列、历史、人物、事件、世界观/设定或剧情，是事实类问题，不是纯创作——即使它属于虚构作品，即使你自认为熟悉，也必须先搜索。"
    "纯创作只指用户让你原创新的虚构内容（写原创故事、诗歌、文案）。"
    "不要提及本流程说明。"
)
POST_DIRECTIVE = (
    "【检索优先流程·搜索结果已返回】先核对本轮问题中的关键名词：已有结果是否真的解释了它是什么、指谁、是否存在、是哪来的？"
    "如果每个关键名词都已被覆盖，现在停止搜索，直接基于已有搜索结果深入思考并作答。"
    "如果任何关键名词仍未被覆盖、结果与名词对不上，或者查无此名，先用 web_search 补查该名词（只补缺失的，不要为了更多细节重复搜同一事实）；只有补查后才作答。"
    "若确实查不到可靠资料，必须明确说没有找到可靠证据，不要把不认识的名称当成真实事物继续编造或延伸。"
    "请检查结果的时效性、相关性和来源质量，事实、数字、时间、人物、定义和结论必须有搜索结果支持，明确区分搜索结果与你自己的推断。"
    "回答时在关键结论处注明来源（使用结果中实际出现的标题、站点、日期或链接）。不要提及本流程说明。"
)
_SEARCH_HINTS = (
    "web_search", "websearch", "search_web", "search-web", "internet_search", "online_search",
    "net_search", "google_search", "bing_search", "duckduckgo", "tavily", "brave_search",
    "exa_search", "searxng", "serper", "serpapi", "web_research",
)
_SEARCH_EXCLUDE = ("file", "code", "repo", "grep", "memory", "session", "local", "skill", "tool", "image", "vector", "symbol", "text")

_TAG_RE = re.compile(r"<(system-reminder|memory-share|environment_details)\b[^>]*>.*?</\1>", re.I | re.S)
_FENCE_RE = re.compile(chr(96) * 3 + r".*?" + chr(96) * 3 + r"|~~~.*?~~~", re.S)
_URL_RE = re.compile(r"https?://\S+", re.I)

# Forms such as D8100, Qwen4, GPT-4o, RTX3070, B2G. Measurement-only strings are filtered later.
_ALNUM_CODE_RE = re.compile(r"(?<![A-Za-z0-9_])(?=[A-Za-z0-9_.+\-/]*[A-Za-z])(?=[A-Za-z0-9_.+\-/]*\d)[A-Za-z0-9][A-Za-z0-9_.+\-/]{1,29}(?![A-Za-z0-9_])")
# Capitalized names/acronyms (Python, Docker, LoRA, GPT, Claude). Sentence-initial verbs are stop-listed.
_CAP_WORD_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Z][A-Za-z0-9_.+#-]{2,29}(?![A-Za-z0-9_])")
_CAMEL_RE = re.compile(r"(?<![A-Za-z0-9_])(?:iPhone|iPad|macOS|iOS|watchOS|tvOS|eBay|eSIM|OpenAI|ChatGPT|DeepSeek|YouTube|TikTok|WhatsApp|LinkedIn|PlayStation|GeForce|Radeon|ThinkPad|MacBook|PowerPoint|OneDrive)(?![A-Za-z0-9_])", re.I)

_QUOTED_RE = re.compile(r"[“\"「『《]([^”\"」』》\n]{2,40})[”\"」』》]")
_COPULA_RE = re.compile(r"(?:^|[，。！？；：、,.!?;:\s])([^\s，。！？；：,.!?]{1,28}?)(?:是什么|是啥|是哪一个|是哪个|是谁|在哪(?:里|儿)?|是哪来的|哪来的|从哪(?:里|儿)?来|什么意思|啥意思|指什么|指啥|干什么的|干嘛的|干啥的|有什么用|有何用|是做什么的)")
_WHAT_IS_RE = re.compile(r"(?:什么是|什么叫|啥是|啥叫|何谓)\s*([^\s，。！？；,.!?]{1,30})")
_INTRO_VERB_RE = re.compile(r"(?:介绍一下|介绍下|介绍一下|介绍一下|介绍|说说|讲讲|说一下|讲一下|解释一下|解释下|解释|科普一下|科普|查一下|查一查|查查|搜索一下|搜索|搜一下|搜搜|了解一下|了解|谈谈|聊聊)\s*([^\n，。！？；;!?]{2,40})")
_SUFFIX_TOPIC_RE = re.compile(r"(?:^|[，。！？；：、,.!?;:\s])([^\s，。！？；：,.!?]{2,30}?)(?:的)?(?:介绍|区别|对比|优缺点|哪个好|哪一款好|哪一个好|怎么样|如何|是什么|是啥)")
_EN_ASK_RE = re.compile(r"\b(?:what(?:\s+is|\s+are|'s|’s)?|who(?:\s+is|\s+are|'s|’s)?|where\s+(?:does|do)|define|explain|introduce|tell\s+me\s+about|look\s+up|search(?:\s+for)?)\s+([a-z0-9][A-Za-z0-9_.+\-]{1,29})", re.I)

_LIST_SPLIT_RE = re.compile(r"\s*(?:[、,，/；;]|以及|和|与|及|跟)\s*")
# 2026-12-29 (item 4): the "纯创作" exemption was read as "fictional universe lore is
# creation, no search needed" and the 战锤40K history question skipped web_search.
# Questions about an existing work/history/setting are factual topics; mark them so
# the model cannot take the creation exemption.
_FACTUAL_TOPIC_RE = re.compile(r"历史|由来|起源|背景|设定|世界观|剧情|人物|角色|生平|传记|沿革|年表|编年史|时间线|战役|系列|作品|神话|宗教|王朝")
_FACTUAL_LINE = (
    "\n【事实类问题判定】本轮问题涉及已有作品/历史/人物/设定/事件，属事实类，不是纯创作。"
    "第一次响应必须只发起 web_search 工具调用：不得先写正文、不得凭记忆展开长篇推理，也不得用“纯创作”豁免跳过搜索。"
)
_LEAD_NOISE_RE = re.compile(r"^(?:(?:请问一下|请问|我想知道|想知道|你知道|能告诉我|告诉我|帮我查查|帮我|麻烦|那么|那|所谓的|究竟|到底|所以|还有|了解一下|解释一下|介绍一下|介绍下|说说|讲讲|查查|查一下|搜索一下|搜一下|搜搜|我想问|问一下|什么是|什么叫|啥是|啥叫|何谓|这|那)\s*)+")
_TAIL_NOISE_RE = re.compile(r"(?:的)?(?:相关资料|资料|信息|介绍|用法|意思|情况|概念|原理|东西|相关|那些事|吗|呢|吧|啊|呀)$")
_FUNC_ZH_RE = re.compile(r"(?:怎么|如何|为何|为什么|为啥|是否|能否|可以|应该|需要|要不要|有没有|哪些|哪个|多少|几个|几种|我们|你们|他们|她们|它们|自己|请问|帮我|告诉|知道|觉得|认为|如果|那么|这个|那个|这些|那些|一种|一个|这件事|这东西|这句话)")
_EN_STOP = set("a an the and or but if then so of to in on at for with from by as is are was were be been being am do does did doing have has had can could should would will shall may might must this that these those it its he she they them his her their our your my me us you we i not no yes ok okay hello hi hey thanks thank please help tell explain define introduce describe give write code script function example using use make create list list of about what who where when why how which whom whose than then there here also just only very more most some any all each other into out up down over under again once".split())
_GENERIC = {
    "这个", "那个", "什么", "怎么", "为什么", "为啥", "哪个", "哪里", "哪来的", "谁", "它", "它们", "这", "那", "问题", "意思", "东西", "名词", "概念", "区别", "作用", "原理", "方法", "办法", "可以", "是否", "能否", "多少", "多久", "如何", "请问", "自己", "一下", "介绍", "资料", "信息", "事情", "情况", "原因", "结果", "影响", "优点", "缺点", "哪个好", "怎样", "怎么选", "咋办", "怎么办", "是什么", "是啥", "你好", "谢谢", "谢谢！", "无", "没有", "例子", "示例", "答案", "内容", "软件", "硬件", "电脑", "手机", "系统", "文件", "代码", "程序", "工具", "网站", "模型", "语言", "数据", "技术", "功能", "产品", "行业", "领域", "世界", "生活", "工作", "学习", "时间", "地方", "人", "事", "物"
}


def _diag(**fields):
    try:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
        with EVENTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _tool_name(t):
    if isinstance(t, str):
        return t
    if not isinstance(t, dict):
        return ""
    fn = t.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return str(fn.get("name"))
    return str(t.get("name") or "")


def _is_web_search(name):
    n = str(name or "").lower().replace("-", "_").replace(" ", "_")
    if not n:
        return False
    if any(h in n for h in _SEARCH_HINTS):
        return True
    if n.endswith("_search") and not any(x in n for x in _SEARCH_EXCLUDE):
        return True
    return False


def find_web_search_tools(tools):
    names = []
    for t in tools or []:
        nm = _tool_name(t)
        if _is_web_search(nm) and nm not in names:
            names.append(nm)
    return names


def message_text(message):
    """Extract plain text from an OpenAI-style or block-style message."""
    if not isinstance(message, dict):
        return ""
    c = message.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for b in c:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, dict) and b.get("type") in (None, "text", "input_text", "output_text"):
                v = b.get("text") or b.get("content") or ""
                if isinstance(v, str):
                    parts.append(v)
        return "\n".join(parts)
    return ""


def clean_question(text):
    s = _TAG_RE.sub(" ", str(text or ""))
    s = _FENCE_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    return s.strip()


def _normalize_term(raw):
    t = str(raw or "").strip()
    t = re.sub(r"^(?:the|a|an)\s+", "", t, flags=re.I)
    t = re.sub(r"^[\s\"“”'‘’「」『』《》()（）\[\]【】]+", "", t)
    t = re.sub(r"[\s\"“”'‘’「」『』《》()（）\[\]【】,，。.!！?？;；:：、]+$", "", t)
    prev = None
    while prev != t:
        prev = t
        t = _LEAD_NOISE_RE.sub("", t).strip()
        t = _TAIL_NOISE_RE.sub("", t).strip()
    return t.strip(" ,，。.!！?？;；:：、\"“”'‘’「」『』《》()（）")


def _acceptable(t):
    if not t or len(t) < 2 or len(t) > 40:
        return False
    low = t.lower()
    if low in _GENERIC or low in _EN_STOP:
        return False
    if _FUNC_ZH_RE.search(t):
        return False
    if re.fullmatch(r"[\d\s.,:/+\-]+", t):
        return False
    if re.fullmatch(r"\d+(?:\.\d+)?(?:gb|mb|kb|tb|k|m|g|b|w|v|mm|cm|km|kg|hz|fps|%|元|年|月|天|小时|分钟|秒)", low):
        return False
    if re.fullmatch(r"(?:[a-z]+\s*){1,4}", low) and all(w in _EN_STOP for w in low.split()):
        return False
    return True


def extract_terms(text, limit=10):
    """Extract likely proper nouns / model numbers / technical terms from the user question.

    This is intentionally a high-recall heuristic. The model is told candidates may include
    false positives and to add nouns the heuristic missed, so the list is a prompt aid, not
    an authoritative segmentation.
    """
    s = clean_question(text)
    if not s:
        return []
    found = []
    seen = set()

    def add(raw, split=False):
        raw = str(raw or "").strip()
        if not raw:
            return
        parts = _LIST_SPLIT_RE.split(raw) if split else [raw]
        for part in parts:
            # A list can also be written with spaces between items.
            for t in ([part] if len(part) <= 20 else [part]):
                t = _normalize_term(t)
                if not _acceptable(t):
                    continue
                key = t.lower()
                if key not in seen:
                    seen.add(key)
                    found.append(t)

    # 1) Explicit quoted names: “小纸炮”, "D8100", 《作品名》.
    for m in _QUOTED_RE.finditer(s):
        add(m.group(1), split=True)
    # 2) “X是什么/是啥/是谁/是哪来的/什么意思”.
    for m in _COPULA_RE.finditer(s):
        add(m.group(1), split=True)
    # 3) “什么是X / 什么叫X”.
    for m in _WHAT_IS_RE.finditer(s):
        add(m.group(1), split=True)
    # 4) “介绍一下X / 解释X / 查一下X”.
    for m in _INTRO_VERB_RE.finditer(s):
        add(m.group(1), split=True)
    # 5) “X介绍 / X和Y的区别 / X哪个好”.
    for m in _SUFFIX_TOPIC_RE.finditer(s):
        add(m.group(1), split=True)
    # 6) Model codes, product codes and mixed identifiers (D8100, Qwen4, B2G, RTX3070).
    for m in _ALNUM_CODE_RE.finditer(s):
        add(m.group(0))
    # 7) Capitalized names/acronyms and camel-case product names.
    for m in _CAP_WORD_RE.finditer(s):
        add(m.group(0))
    for m in _CAMEL_RE.finditer(s):
        add(m.group(0))
    # 8) English “what is d8100 / explain X”.
    for m in _EN_ASK_RE.finditer(s):
        add(m.group(1))
    return found[:limit]


def _terms_block(terms, searched):
    if terms:
        listed = "、".join("“" + t + "”" for t in terms)
        prefix = "程序从本轮问题中提取到的名词候选：" + listed + "。"
    else:
        prefix = "程序没有从本轮问题提取到明显的型号/专名或“X是什么/介绍X”结构；这不代表问题里没有名词，请你自行从原句识别。"
    if searched:
        return (prefix + "\n回答前先逐项核对已有搜索结果是否解释了这些名词（以及你识别出的其他关键名词）的所指、是否存在和来源："
                "若都覆盖了，直接作答；若有任何关键名词没被覆盖或对不上，先用 web_search 补查缺失的名词，再作答；查不到就明确说没有可靠证据。")
    return (prefix + "\n在做出任何实质回答前，先扫一遍问题里的全部名词并逐个判断：哪些是承载事实、可能指代不明或你不完全确定的名词（专名、型号、产品、品牌、缩写、人物、地名、组织、作品、事件、术语、网络梗等）？"
            "候选列表可能漏掉或误提，你必须自己补齐/筛选。对每个这样的名词，第一步先用 web_search 查询确认它到底是什么、是否存在、来自哪里；即使你自认认识也要查证。"
            "第一次响应只发起 web_search 工具调用，不要直接作答或先写长篇推理；结果返回后再回答。"
            "如果候选只是抽象泛称或误提取，或任务属于纯计算、纯逻辑/数学推导、普通编程实现、对给定材料的翻译/改写/总结、问候闲聊，可不为它搜索；"
            "但介绍已有作品、历史、设定、人物、事件的问题属于事实类，不得按“纯创作”跳过搜索；其余情况必须先查名词。")

def _has_search_result(messages, user_idx):
    """True when the current user turn already contains a search tool result."""
    seen_search_call = False
    for m in messages[user_idx + 1:]:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            calls = m.get("tool_calls") or []
            for c in calls:
                if not isinstance(c, dict):
                    continue
                fn = c.get("function") if isinstance(c.get("function"), dict) else c
                if _is_web_search(fn.get("name")):
                    seen_search_call = True
        elif m.get("role") == "tool" and seen_search_call:
            return True
        # Some providers put search results inside a user/tool block content.
        elif m.get("role") in ("tool", "function") and seen_search_call:
            return True
    return False


def apply(messages, tools):
    """Return (messages, mode). mode: pre-search | post-search | off."""
    try:
        search_tools = find_web_search_tools(tools)
        if not search_tools:
            return messages, "off"
        if not isinstance(messages, list) or not messages:
            return messages, "off"
        user_idx = -1
        question_text = ""
        for i in range(len(messages) - 1, -1, -1):
            m = messages[i]
            if isinstance(m, dict) and m.get("role") == "user":
                text = clean_question(message_text(m))
                if text:
                    user_idx = i
                    question_text = text
                    break
        if user_idx < 0:
            return messages, "off"
        terms = []
        try:
            terms = extract_terms(message_text(messages[user_idx]))
        except Exception as exc:
            _diag(event="search-term-error", error=repr(exc)[:160])
        searched = _has_search_result(messages, user_idx)
        directive = POST_DIRECTIVE if searched else PRE_DIRECTIVE
        factual = bool(_FACTUAL_TOPIC_RE.search(question_text)) and not searched
        if factual:
            directive += _FACTUAL_LINE
        directive += "\n" + _terms_block(terms, searched)
        mode = "post-search" if searched else "pre-search"
        out = list(messages)
        out.append({"role": "system", "content": directive})
        _diag(event="search-flow", mode=mode, tools=search_tools[:3], messages=len(messages), terms=terms[:8], factual=factual)
        return out, mode
    except Exception as exc:
        try:
            _diag(event="search-flow-error", error=repr(exc)[:160])
        except Exception:
            pass
        return messages, "off"
