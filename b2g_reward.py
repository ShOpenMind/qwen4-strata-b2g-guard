"""B2G reward scorer + persistent contextual Thompson bandit.

1) score_request(): turns each hard-cut attempt outcome into a signed reward
   (clean first-pass positive, retries less positive, fallbacks/errors negative).
2) ContextualBandit: learns which sampling/prompt recipe works in each context
   (first attempt vs retry after cot-leak/repeat/truncated/fragment/...).
   State is persisted to reward-state.json so learning survives restarts.

This is an outer-loop controller: it never edits model weights or the persisted
conversation, and it never blocks/raises into inference code. Standard library
only (zero third-party runtime dependencies).
"""
import json
import os
import random
import threading
import time
from pathlib import Path
from b2g_state import state_dir

STATE_VERSION = 1
RECENT_LIMIT = 100

ARM_SPECS = {
    "balanced": {"temperature": 0.70, "top_p": 0.80, "presence_penalty": 1.5, "style": "standard", "target_scale": 1.0},
    "steady": {"temperature": 0.60, "top_p": 0.80, "presence_penalty": 1.5, "style": "standard", "target_scale": 1.0},
    "focused": {"temperature": 0.55, "top_p": 0.80, "presence_penalty": 1.6, "style": "standard", "target_scale": 1.0},
    "diverse": {"temperature": 0.78, "top_p": 0.85, "presence_penalty": 1.2, "style": "standard", "target_scale": 1.0},
    "concise": {"temperature": 0.60, "top_p": 0.80, "presence_penalty": 1.5, "style": "concise", "target_scale": 0.92},
    "checklist": {"temperature": 0.55, "top_p": 0.80, "presence_penalty": 1.6, "style": "checklist", "target_scale": 0.90},
    "direct": {"temperature": 0.60, "top_p": 0.80, "presence_penalty": 1.5, "style": "direct", "target_scale": 0.85},
}
FIRST_ARMS = ("balanced", "steady", "focused", "diverse")
RETRY_ARMS = ("steady", "concise", "checklist", "direct", "focused")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def default_state_path():
    raw = os.environ.get("B2G_REWARD_STATE", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return state_dir() / "reward-state.json"


def category_for(reason):
    r = str(reason or "").strip().lower()
    if not r:
        return "other"
    if r.startswith("error"):
        return "error"
    if r.startswith("empty"):
        return "empty"
    if r.startswith("cot"):
        return "cot-leak"
    if r.startswith("lang-mix"):
        return "cot-leak"
    if r.startswith("fragment-markup"):
        return "format"
    if r.startswith("fragment-repeat"):
        return "fragment-repeat"
    if r.startswith("latin-fragment") or r.startswith("garbled-text"):
        return "fragment"
    if r.startswith("repeat"):
        return "repeat"
    if r.startswith("truncated"):
        return "truncated"
    return "other"


def score_request(status, attempt_index, rejections=None, fallback_reason=""):
    """Return a signed reward for one external request.

    accepted first pass = +1.0; accepted after retries is smaller; salvaged
    prefixes get partial credit; fallback = -1.0. Each rejection costs a small
    extra penalty, errors cost more. Result is clamped to [-1, +1].
    """
    rej = [str(x) for x in (rejections or [])]
    status = str(status or "fallback")
    k = max(0, int(attempt_index or 0))
    bases = {
        "accepted": [1.0, 0.55, 0.30],
        "salvaged": [0.40, 0.22, 0.10],
    }
    if status in bases:
        base = bases[status][k] if k < 3 else (0.20 if status == "accepted" else 0.05)
    elif status == "cancelled":
        base = -0.25
    else:
        base = -1.0
    errors = sum(1 for r in rej if r.startswith("error"))
    retry_penalty = 0.08 * min(len(rej), 3) if status in ("accepted", "salvaged") else 0.0
    error_penalty = 0.12 * min(errors, 2)
    reward = base - retry_penalty - error_penalty
    reward = max(-1.0, min(1.0, reward))
    if reward > 0.05:
        label = "positive"
    elif reward < -0.05:
        label = "negative"
    else:
        label = "neutral"
    return {
        "reward": round(reward, 4),
        "label": label,
        "base": round(base, 4),
        "retry_penalty": round(retry_penalty, 4),
        "error_penalty": round(error_penalty, 4),
        "rejections": rej,
        "fallback_reason": str(fallback_reason or "")[:160],
        "status": status,
        "attempt_index": k,
    }


class ContextualBandit:
    """Beta-Bernoulli Thompson sampling per context with atomic JSON state."""

    def __init__(self, state_path=None, rng=None, enabled=True, persist=True):
        self.path = Path(state_path) if state_path else default_state_path()
        self.enabled = bool(enabled)
        self.persist = bool(persist)
        self._rng = rng or random.Random()
        self._lock = threading.RLock()
        self.state = self._blank()
        if self.persist:
            self._load()

    def _blank(self):
        now = _now()
        return {
            "version": STATE_VERSION,
            "created_at": now,
            "updated_at": now,
            "requests": 0,
            "totals": {"accepted": 0, "first_pass": 0, "salvaged": 0, "fallback": 0, "reward_sum": 0.0},
            "contexts": {},
            "recent": [],
        }

    def _load(self):
        try:
            if self.path.exists():
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    base = self._blank()
                    base.update(raw)
                    for k in ("totals", "contexts", "recent"):
                        if not isinstance(base.get(k), (dict, list)):
                            base[k] = self._blank()[k]
                    self.state = base
        except Exception:
            self.state = self._blank()

    def _save_locked(self):
        if not self.persist:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(str(tmp), str(self.path))
        except Exception:
            pass

    def arms_for(self, context):
        if context == "first":
            return FIRST_ARMS
        # 内容型失败（泄漏草稿、重复、空答、错误）优先保持完整充实的正常篇幅；
        # 只有截断/格式类重试才使用精炼、清单、定向等压缩型策略。
        if context in ("retry:cot-leak", "retry:repeat", "retry:empty", "retry:error", "retry:other"):
            return FIRST_ARMS
        return RETRY_ARMS

    def _ctx(self, context, create=True):
        ctx = self.state.setdefault("contexts", {}).get(context)
        if ctx is None and create:
            ctx = {}
            self.state["contexts"][context] = ctx
        if ctx is not None:
            for arm in self.arms_for(context):
                st = ctx.setdefault(arm, {})
                st.setdefault("alpha", 1.0)
                st.setdefault("beta", 1.0)
                st.setdefault("n", 0)
                st.setdefault("reward_sum", 0.0)
        return ctx

    def choose(self, context):
        """Pick an arm for this context by Thompson sampling; returns (id, params)."""
        context = str(context or "first")
        with self._lock:
            if not self.enabled:
                return "default", {}
            ctx = self._ctx(context)
            best_arm, best_draw = None, -1.0
            for arm in self.arms_for(context):
                st = ctx[arm]
                a = max(1e-6, float(st.get("alpha", 1.0)))
                b = max(1e-6, float(st.get("beta", 1.0)))
                draw = self._rng.gammavariate(a, 1.0) / (self._rng.gammavariate(b, 1.0) + 1e-12)
                if draw > best_draw:
                    best_draw, best_arm = draw, arm
            return best_arm, dict(ARM_SPECS.get(best_arm, {}))

    def update(self, context, arm, unit_reward):
        """Reward/punish the selected arm. unit_reward is normalized to [0, 1]."""
        if arm not in ARM_SPECS:
            return
        context = str(context or "first")
        with self._lock:
            if not self.enabled:
                return
            ctx = self._ctx(context)
            st = ctx.get(arm)
            if st is None:
                return
            p = max(0.0, min(1.0, float(unit_reward)))
            st["alpha"] = round(float(st.get("alpha", 1.0)) + p, 4)
            st["beta"] = round(float(st.get("beta", 1.0)) + (1.0 - p), 4)
            st["n"] = int(st.get("n", 0)) + 1
            st["reward_sum"] = round(float(st.get("reward_sum", 0.0)) + p, 4)
            st["last_reward"] = round(p, 4)
            st["last_update"] = _now()
            self.state["updated_at"] = _now()
            self._save_locked()

    def record_request(self, record):
        with self._lock:
            self.state["requests"] = int(self.state.get("requests", 0)) + 1
            totals = self.state.setdefault("totals", {})
            status = str(record.get("status", "unknown"))
            reward = float(record.get("reward", 0.0))
            totals["reward_sum"] = round(float(totals.get("reward_sum", 0.0)) + reward, 4)
            if status in ("accepted", "salvaged", "fallback"):
                totals[status] = int(totals.get(status, 0)) + 1
            if status == "accepted" and int(record.get("attempt_index", 0)) == 0:
                totals["first_pass"] = int(totals.get("first_pass", 0)) + 1
            item = {
                "ts": _now(),
                "id": str(record.get("id", ""))[:40],
                "status": status,
                "reward": round(reward, 4),
                "label": str(record.get("label", "")),
                "attempt_index": int(record.get("attempt_index", 0)),
                "rejections": list(record.get("rejections") or [])[-6:],
                "actions": list(record.get("actions") or [])[-6:],
            }
            recent = self.state.setdefault("recent", [])
            recent.append(item)
            if len(recent) > RECENT_LIMIT:
                del recent[0:len(recent) - RECENT_LIMIT]
            self.state["updated_at"] = _now()
            self._save_locked()
            return item

    def summary(self, context=None):
        with self._lock:
            if context is not None:
                ctx = dict(self._ctx(context))
                return {"context": context, "arms": ctx}
            return json.loads(json.dumps({
                "version": self.state.get("version", STATE_VERSION),
                "requests": self.state.get("requests", 0),
                "totals": self.state.get("totals", {}),
                "contexts": self.state.get("contexts", {}),
                "recent": self.state.get("recent", [])[-20:],
            }, ensure_ascii=False))


_CONTROLLER = None
_CONTROLLER_LOCK = threading.Lock()


def _is_disabled():
    return os.environ.get("B2G_REWARD_DISABLED", "").strip().lower() in ("1", "true", "yes", "on")


def controller():
    global _CONTROLLER
    with _CONTROLLER_LOCK:
        if _CONTROLLER is None or bool(_CONTROLLER.enabled) == _is_disabled():
            _CONTROLLER = ContextualBandit(enabled=not _is_disabled())
        return _CONTROLLER


def reset_controller_for_tests():
    global _CONTROLLER
    with _CONTROLLER_LOCK:
        _CONTROLLER = None


def choose(context):
    try:
        ctl = controller()
        if not ctl.enabled:
            return "default", {}
        return ctl.choose(context)
    except Exception:
        return "default", {}


def feedback(context, arm, unit_reward):
    try:
        ctl = controller()
        if ctl.enabled:
            ctl.update(context, arm, unit_reward)
    except Exception:
        pass


def finish_request(record):
    try:
        ctl = controller()
        if ctl.enabled:
            ctl.record_request(record)
            return ctl.summary()
    except Exception:
        pass
    return {}
