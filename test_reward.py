import json
import os
import random
import tempfile
import unittest
from pathlib import Path

# Keep test/test-run diagnostics out of a checkout and never touch user state.
import tempfile as _tempfile
_TEST_STATE = _tempfile.mkdtemp(prefix="b2g-test-state-")
os.environ["B2G_STATE_DIR"] = _TEST_STATE
os.environ["B2G_REWARD_STATE"] = os.path.join(_TEST_STATE, "reward-state.json")

import b2g_reward as R
import b2g_hardcut as H


class ScoreTests(unittest.TestCase):
    def test_first_accept_reward(self):
        s = R.score_request("accepted", 0, [], "")
        self.assertEqual(s["reward"], 1.0)
        self.assertEqual(s["label"], "positive")
        self.assertEqual(s["retry_penalty"], 0.0)

    def test_retries_penalized(self):
        s1 = R.score_request("accepted", 1, ["truncated", "cot-leak"], "")
        self.assertAlmostEqual(s1["retry_penalty"], 0.16)
        self.assertAlmostEqual(s1["reward"], 0.39)
        self.assertEqual(s1["label"], "positive")
        s2 = R.score_request("accepted", 2, ["truncated", "repeat"], "")
        self.assertAlmostEqual(s2["reward"], 0.14)
        self.assertEqual(s2["label"], "positive")

    def test_salvage_and_fallback(self):
        s = R.score_request("salvaged", 0, ["truncated"], "")
        self.assertLess(s["reward"], 1.0)
        self.assertGreater(s["reward"], 0.0)
        f = R.score_request("fallback", 2, ["empty", "error:x"], "empty")
        self.assertEqual(f["reward"], -1.0)
        self.assertEqual(f["label"], "negative")
        c = R.score_request("cancelled", 0, [], "")
        self.assertEqual(c["reward"], -0.25)
        self.assertEqual(c["label"], "negative")

    def test_categories(self):
        self.assertEqual(R.category_for("empty"), "empty")
        self.assertIn("cot", R.category_for("cot-leak:..."))
        self.assertEqual(R.category_for("lang-mix"), "cot-leak")
        self.assertEqual(R.category_for("repeat:foo"), "repeat")
        self.assertEqual(R.category_for("fragment-repeat:foo"), "fragment-repeat")
        self.assertEqual(R.category_for("reason-nothing"), "other")
        self.assertEqual(R.category_for(None), "other")


class BanditTests(unittest.TestCase):
    def test_choose_allowed_and_update(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "state.json")
            b = R.ContextualBandit(state_path=path, rng=random.Random(7))
            arm, spec = b.choose("first")
            self.assertIn(arm, R.FIRST_ARMS)
            self.assertIsInstance(spec, dict)
            b.update("first", arm, 1.0)
            self.assertTrue(os.path.exists(path))
            b.record_request({"id": "t1", "status": "accepted", "reward": 1.0, "label": "positive", "attempt_index": 0, "rejections": [], "actions": []})
            after = b.summary()
            self.assertEqual(after["requests"], 1)
            self.assertEqual(after["totals"]["accepted"], 1)
            self.assertEqual(after["totals"]["first_pass"], 1)
            self.assertEqual(after["totals"]["reward_sum"], 1.0)
            arm_stat = b.state["contexts"]["first"][arm]
            self.assertEqual(arm_stat["n"], 1)
            self.assertGreater(arm_stat["alpha"], 1.0)

    def test_persist_and_reload(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "state.json")
            b = R.ContextualBandit(state_path=path, rng=random.Random(1))
            b.update("retry:truncated", "steady", 0.55)
            b.record_request({"id": "x", "status": "salvaged", "reward": 0.2, "label": "positive", "attempt_index": 1, "rejections": ["truncated"], "actions": []})
            b2 = R.ContextualBandit(state_path=path, rng=random.Random(1))
            s = b2.summary()
            self.assertEqual(s["requests"], 1)
            self.assertEqual(s["totals"]["salvaged"], 1)
            self.assertEqual(b2.summary("retry:truncated")["arms"]["steady"]["n"], 1)

    def test_learns_good_arm(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "state.json")
            b = R.ContextualBandit(state_path=path, rng=random.Random(42))
            for _ in range(40):
                b.update("retry:truncated", "steady", 1.0)
                for a in R.RETRY_ARMS:
                    if a != "steady":
                        b.update("retry:truncated", a, 0.0)
            rng = random.Random(11)
            b.rng = rng
            chosen = [b.choose("retry:truncated")[0] for _ in range(80)]
            self.assertGreaterEqual(chosen.count("steady"), 70, chosen)

    def test_disabled_returns_default(self):
        old = os.environ.get("B2G_REWARD_DISABLED")
        os.environ["B2G_REWARD_DISABLED"] = "1"
        try:
            R.reset_controller_for_tests()
            self.assertEqual(R.choose("first"), ("default", {}))
            self.assertIsNone(R.feedback("first", "balanced", 1.0))
            self.assertEqual(R.finish_request({"id": "x"}), {})
        finally:
            if old is None:
                os.environ.pop("B2G_REWARD_DISABLED", None)
            else:
                os.environ["B2G_REWARD_DISABLED"] = old
            R.reset_controller_for_tests()


class HardcutWiringTests(unittest.TestCase):
    def test_budget_prompt_styles(self):
        class Tok:
            def encode(self, text, parse_special=False):
                return [ord(c) for c in text]
            def decode(self, ids):
                return "".join(chr(c) for c in ids)

        base_text = "prefix<|im_start|>assistant\n"
        base = [ord(c) for c in base_text]
        for style in ("standard", "concise", "checklist", "direct"):
            out = H._budget_prompt(Tok(), base, [7001], 1200, 1, "truncated", style=style)
            self.assertIsInstance(out, list)
            self.assertGreater(len(out), len(base) + 10)
            self.assertEqual(out[-1], 7001)
            text = "".join(chr(c) for c in out[:-1])
            self.assertIn("<|im_start|>system", text)
            self.assertTrue(("条理清楚、重点突出的完整回答" in text) if style == "concise" else ("结构清楚" in text) if style == "checklist" else ("不要再试探" in text) if style == "direct" else ("更精炼、不重复" in text))

    def test_first_answer_requests_full_length_but_simple_stays_bounded(self):
        class Tok:
            def encode(self, text, parse_special=False):
                return [ord(c) for c in text]
            def decode(self, ids):
                return "".join(chr(c) for c in ids)

        base_text = "prefix<|im_start|>assistant\n"
        base = [ord(c) for c in base_text]
        out = H._budget_prompt(Tok(), base, [7001], 3000, 0, tier="standard")
        text = "".join(chr(c) for c in out[:-1])
        self.assertIn("一般应展开到约 1950 至 3000 字", text)
        self.assertIn("不要只给纲要、结论或两三句概述", text)
        self.assertIn("不要为凑字拉长", text)
        simple = H._budget_prompt(Tok(), base, [7001], 3000, 0, tier="simple")
        simple_text = "".join(chr(c) for c in simple[:-1])
        self.assertIn("一般应展开到约 1350 至 3000 字", simple_text)
        self.assertIn("先直接回答，再分方面展开", simple_text)
        retry = H._budget_prompt(Tok(), base, [7001], 3000, 1, "truncated", style="standard")
        retry_text = "".join(chr(c) for c in retry[:-1])
        self.assertIn("确保在约 3000 字内写完", retry_text)
        self.assertNotIn("一般应展开到", retry_text)
        repeat = H._budget_prompt(Tok(), base, [7001], 3000, 1, "repeat-final", style="standard")
        repeat_text = "".join(chr(c) for c in repeat[:-1])
        self.assertIn("保持完整充实的篇幅", repeat_text)
        self.assertIn("不要大幅缩短", repeat_text)
        self.assertNotIn("更精炼、不重复", repeat_text)
        leak = H._budget_prompt(Tok(), base, [7001], 4200, 1, "cot-leak", style="standard")
        leak_text = "".join(chr(c) for c in leak[:-1])
        self.assertIn("直接从面向用户的最终回答写起", leak_text)
        self.assertIn("不要因为避开草稿而大幅缩短内容", leak_text)
        self.assertIn("不要夹杂思考、草稿或自我纠错", leak_text)
        self.assertIn("不要大幅缩短", leak_text)
        self.assertEqual(R.ARM_SPECS["focused"]["target_scale"], 1.0)
        self.assertEqual(R.ARM_SPECS["concise"]["target_scale"], 0.92)

    def test_feedback_disabled_is_safe(self):
        with tempfile.TemporaryDirectory() as td:
            old = os.environ.get("B2G_REWARD_STATE")
            os.environ["B2G_REWARD_STATE"] = os.path.join(td, "s.json")
            try:
                R.reset_controller_for_tests()
                # No-arm feedback should never create/require state.
                H._reward_feedback(None, "id", "first", "default", "accept", 0, "")
                self.assertTrue(True)
            finally:
                if old is None:
                    os.environ.pop("B2G_REWARD_STATE", None)
                else:
                    os.environ["B2G_REWARD_STATE"] = old
                R.reset_controller_for_tests()


if __name__ == "__main__":
    unittest.main(verbosity=2)
