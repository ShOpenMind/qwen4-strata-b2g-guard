import inspect, json, time
from pathlib import Path
from b2g_state import state_dir

LOG = state_dir() / "b2g-events.jsonl"
NOTE = ("<|im_start|>system\n"
        "FINAL RESPONSE REQUIRED. You have already called tools many times. "
        "Do not call any tool again. Do not write any thinking or draft. "
        "Reply now to the user in natural Chinese with a concise final answer "
        "summarizing what was done and any remaining issue. Stop after the final answer.\n"
        "<|im_end|>\n")

def _diag(d):
    try:
        d.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S"))
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    except Exception:
        pass

def install(mod):
    if getattr(mod, "_loop_guard_installed", False):
        return mod
    orig = mod.guarded_run
    sig = inspect.signature(orig)
    def wrapped(*args, **kwargs):
        b = None
        try:
            b = sig.bind(*args, **kwargs)
            b.apply_defaults()
            a = b.arguments
            service = a.get("service") or a.get("self")
            tok = a.get("tok") or getattr(service, "tok", None)
            prompt = a.get("prompt")
            if prompt is not None and tok is not None:
                text = tok.decode(list(prompt))
                tc = text.count("<tool_call>") + text.count("<function=")
                asst = text.count("<|im_start|>assistant")
                last = text.rfind("<|im_start|>assistant")
                if last != -1 and asst >= 4 and (tc >= 6 or (tc >= 3 and asst >= 8)):
                    note = NOTE + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    new_text = text[:last] + note
                    ids = tok.encode(new_text, parse_special=True)
                    engine = a.get("engine") or getattr(service, "engine", None)
                    psamp = a.get("pass_sampling")
                    pmax = a.get("pass_max")
                    cancel = a.get("cancel")
                    rid = a.get("request_id")
                    if engine is not None and psamp is not None:
                        fg = a.get("first_gen")
                        try:
                            if fg is not None:
                                fg.close()
                        except Exception:
                            pass
                        a["prompt"] = ids
                        a["first_gen"] = engine.generate(ids, pmax, psamp, cancel)
                        _diag({"event": "loop-guard", "id": rid, "asst": asst, "tools": tc, "new_prompt_tokens": len(ids)})
        except Exception as e:
            _diag({"event": "loop-guard-error", "error": str(e)[:300]})
        if b is not None:
            yield from orig(*b.args, **b.kwargs)
        else:
            yield from orig(*args, **kwargs)
    wrapped.__name__ = "guarded_run"
    wrapped.__doc__ = orig.__doc__
    mod.guarded_run = wrapped
    mod._loop_guard_installed = True
    return mod
