import os
import sys
import tempfile
import unittest

os.environ.setdefault("B2G_STATE_DIR", tempfile.mkdtemp(prefix="b2g-test-state-"))
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import b2g_guard
import b2g_hardcut as hc


class _Tok:
    eos = 0xE000
    def encode(self, text, parse_special=False):
        return [ord(ch) for ch in text]
    def decode(self, ids):
        return "".join(chr(i) for i in ids if i != self.eos)


class _Cancel:
    def is_set(self):
        return False


class _Engine:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.calls = []
        self.batch_eos_ids = (_Tok.eos,)
    def generate(self, prompt, budget, sampling, cancel):
        self.calls.append((list(prompt), int(budget), dict(sampling or {})))
        piece = self.chunks.pop(0) if self.chunks else ""
        ids = [ord(ch) for ch in piece[:max(0, int(budget))]]
        if ids and len(ids) < int(budget):
            ids.append(_Tok.eos)
        def gen():
            for tid in ids:
                if cancel.is_set():
                    return
                yield tid
        return gen()


class _EchoMod:
    def cot_leak_reason(self, text):
        return None
    def detect_bad_answer(self, text, final=True):
        return "repeat" if len(text) >= 384 else None
    def polish_answer(self, text):
        return text
    def _is_structured(self, text):
        return False


class RetryBudgetTests(unittest.TestCase):
    def test_first_attempt_untouched(self):
        self.assertEqual(hc._attempt_budget_for(0, 31768, 0), 31768)

    def test_retry_caps_and_shared_budget(self):
        self.assertEqual(hc._attempt_budget_for(1, 31768, 0), min(hc.RETRY_ANSWER_TOKENS, hc.RETRY_TOTAL_TOKENS))
        self.assertEqual(hc._attempt_budget_for(2, 31768, 0), min(hc.RETRY_ANSWER_TOKENS, hc.SHORT_ANSWER_TOKENS, hc.RETRY_TOTAL_TOKENS))
        left = 3000
        self.assertEqual(hc._attempt_budget_for(1, 31768, hc.RETRY_TOTAL_TOKENS - left), left)
        self.assertEqual(hc._attempt_budget_for(2, 31768, hc.RETRY_TOTAL_TOKENS - 100), 0)

    def test_retry_never_exceeds_answer_room(self):
        self.assertEqual(hc._attempt_budget_for(1, 1200, 0), 1200)


class EarlyInterruptTests(unittest.TestCase):
    def test_repeat_checked_while_streaming(self):
        # A fake draft that becomes "repetitive" exactly at the 384-token probe.
        mod = _EchoMod()
        tok = _Tok()
        engine = _Engine(["循" * 2000])
        buf, text, early = hc._collect_answer(engine, [1, 2], 2000, {}, _Cancel(), tok, mod=mod)
        self.assertEqual(early, "repeat")
        self.assertEqual(len(buf), 384)
        self.assertEqual(len(text), 384)

    def test_markdown_table_is_not_cut_on_partial_repeat(self):
        # A legitimate pricing table repeats short phrases; the live heuristic
        # must let it finish and leave repetition judgement to the final check.
        mod = _EchoMod()
        tok = _Tok()
        table = "| 拿铁 | 售价25元 | 咖啡豆成本5元 | 牛奶成本3元 | 外带杯1元 | 毛利16元 |\n" * 60
        engine = _Engine([table[:1200]])
        buf, text, early = hc._collect_answer(engine, [1, 2], 1200, {}, _Cancel(), tok, mod=mod)
        self.assertIsNone(early)
        self.assertEqual(len(buf), 1200)
        self.assertIn("|", text)


class ContinuationTests(unittest.TestCase):
    def test_truncated_draft_is_resumed_from_own_prefix(self):
        tok = _Tok()
        prefix_text = "前面的内容已经写到这里，"
        buf = [ord(ch) for ch in prefix_text]
        class GoodMod:
            def cot_leak_reason(self, text): return None
            def detect_bad_answer(self, text, final=True): return None
            def polish_answer(self, text): return text
            def _is_structured(self, text): return False
        engine = _Engine(["现在继续补完最后一句。"])
        base_prompt = [100, 101]
        out, text, rounds, added, early, why = hc._continue_truncated(
            engine, base_prompt, buf, prefix_text, 400, {"temperature": 0.6}, _Cancel(), tok, GoodMod())
        self.assertEqual(rounds, 1)
        self.assertGreater(added, 0)
        self.assertIsNone(why)
        self.assertEqual(text, prefix_text + "现在继续补完最后一句。")
        self.assertEqual(engine.calls[0][0], base_prompt + buf)
        self.assertEqual(engine.calls[0][1], min(hc.CONTINUE_TOKENS, 400 - len(buf)))

    def test_no_headroom_no_extra_generation(self):
        tok = _Tok(); engine = _Engine(["不会用到的续写"])
        buf = [ord(ch) for ch in "已经写满预算的内容"]
        out, text, rounds, added, early, why = hc._continue_truncated(
            engine, [1], buf, "已经写满预算的内容", len(buf), {}, _Cancel(), tok, _EchoMod())
        self.assertEqual(rounds, 0)
        self.assertEqual(added, 0)
        self.assertEqual(engine.calls, [])


class TailSalvageTests(unittest.TestCase):
    def test_drops_only_repeating_tail_sentences(self):
        good = (
            "先说经营目标，建议把现金流稳定放在第一位，把每月固定支出单独记账并预留至少三个月周转资金。"
            "再看人员安排，岗位职责要写清楚，排班和交接都要留痕，这样旺季也不会乱，培训记录还能反复使用。"
            "接着是采购节奏，常用原料按周盘点，畅销品保持安全库存，滞销品及时促销，避免把现金压在仓库里。"
            "最后是顾客反馈，每周整理一次意见并在店里公开改进结果，让老顾客愿意回头，也让新顾客更放心。"
        )
        repeated = "最后是顾客反馈，每周整理一次意见并在店里公开改进结果，让老顾客愿意回头，也让新顾客更放心。" * 6
        text = good + repeated
        self.assertTrue(str(b2g_guard.detect_bad_answer(text, final=True) or "").startswith("repeat"))
        rescued = hc._salvage_text(b2g_guard, text, "repeat-final")
        self.assertIsNotNone(rescued)
        self.assertLess(len(rescued), len(text) // 2 + 20)
        self.assertIsNone(b2g_guard.detect_bad_answer(rescued, final=True))
        self.assertFalse(hc._bad_tail(rescued))


if __name__ == "__main__":
    unittest.main()
