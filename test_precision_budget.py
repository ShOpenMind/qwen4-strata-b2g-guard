import os
import sys
import tempfile
import unittest

_TEST_STATE = tempfile.mkdtemp(prefix="b2g-test-state-")
os.environ.setdefault("B2G_STATE_DIR", _TEST_STATE)
os.environ.setdefault("B2G_REWARD_STATE", os.path.join(_TEST_STATE, "reward-state.json"))

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import b2g_guard as g
import b2g_hardcut as hc


def _table_doc():
    intro = (
        "社区咖啡店的开业预算要分成一次性投入和月度运营两部分。选址时应优先考虑稳定的社区客流，"
        "同时保留外带窗口，减少堂食座位对租金和装修的占用。人员培训要覆盖出品稳定性、收银流程与卫生检查，"
        "开业前两周用真实菜单试跑，记录每杯的耗材和等待时间，再调整排班与备货。\n"
    )
    rows = []
    for i in range(14):
        rows.append("| 咖啡%d号 | ¥%d | 咖啡约 ¥4–6，牛奶约 ¥2–3 | 外带杯约 ¥2.5 | ¥%d–%d | 现磨现做，建议提前备料并核对当日库存 |" % (i + 1, 18 + i, 13 + i, 18 + i))
    table = "| 产品 | 售价 | 直接成本 | 包装 | 毛利区间 | 备注 |\n|---|---|---|---|---|---|\n" + "\n".join(rows)
    closing = (
        "\n以上表格用于测算不同产品的毛利，实际采购价格会随季节、品牌和批量变化。"
        "建议每周核对一次进货单，把损耗控制在营业额的百分之三以内，再把节省下来的费用投入社区活动和会员维护。"
        "如果连续三个月净现金流为正，再考虑增加轻食或延长营业时间。"
    )
    return intro + "\n" + table + closing


class PrecisionTests(unittest.TestCase):
    def test_structural_table_is_not_a_repetition_failure(self):
        doc = _table_doc()
        self.assertGreater(g._han_dup(doc, 8), 0.035)
        self.assertIsNone(g.detect_bad_answer(doc, final=True))
        self.assertFalse(g._repetition_metrics(doc)["strong"])

    def test_clear_repeated_paragraph_is_still_rejected(self):
        unit = "这一段把同一个结论反复抄写了好几遍，还不断重复相同的理由与建议，完全是在浪费篇幅。"
        doc = "先给出真正有用的背景说明，交代问题、范围和判断标准。" * 8 + unit * 8
        self.assertGreater(len(g._norm(g._repetition_text(doc))), 400)
        self.assertEqual(g.detect_bad_answer(doc, final=True), "repeat-final")

    def test_measurements_encoded_as_text_are_not_cut_early(self):
        doc = _table_doc() + ("这份补充说明介绍会员制度与活动安排。" * 8)
        self.assertNotEqual(g.detect_bad_answer(doc, final=False), "repeat")


class _Tok:
    def decode(self, ids):
        return "".join(chr(i) for i in ids if isinstance(i, int))
    def encode(self, text, parse_special=False):
        return [ord(c) for c in text]


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.tok = _Tok()
    def _tier(self, text):
        return hc._task_tier(self.tok, self.tok.encode(text))[0]
    def _prompt(self, text):
        return self.tok.encode("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n")

    def test_difficulty_tiers(self):
        simple = self._prompt("请把下面这句话翻译成英文：今天天气很好。")
        hard = self._prompt("请详细分析这家公司的财务预算和盈利模式，并给出定价策略。")
        normal = self._prompt("请写一段关于春天的短文。")
        self.assertEqual(hc._task_tier(self.tok, simple)[0], "simple")
        self.assertEqual(hc._task_tier(self.tok, hard)[0], "hard")
        self.assertEqual(hc._task_tier(self.tok, normal)[0], "standard")
        self.assertEqual(hc._budget_cap_for("simple", {}), 384)
        self.assertEqual(hc._budget_cap_for("standard", {}), 4096)
        self.assertEqual(hc._budget_cap_for("hard", {}), 5144)
        self.assertEqual(hc.THINK_CAP, 5144)
        self.assertEqual(hc._BUDGET_CEILINGS["standard"], 5144)
        self.assertEqual(hc._BUDGET_CEILINGS["hard"], 5144)
        self.assertEqual(hc._budget_cap_for("standard", {"standard": {"cap": 1024}}), 2048)
        self.assertAlmostEqual(hc.THINK_RATIO, 0.55)

    def test_cn_policy_cap_leaves_room_for_the_hardcut_budget(self):
        import cn_policy
        self.assertEqual(cn_policy.Monitor({"reasoning_effort": "high"}, 1000, 7000, 6144).cap, 5250)
        self.assertEqual(cn_policy.Monitor({"reasoning_effort": "high"}, 1000, 8192, 6144).cap, 6144)
        self.assertEqual(cn_policy.Monitor({"reasoning_effort": "low"}, 1000, 65536, 6144).cap, 1024)

    def test_monitor_detector_hit_can_be_deferred_to_hardcut(self):
        # The server's cn_policy Monitor must not wrap on its own detector hit
        # while the hardcut writer owns the thought: hardcut's loop_mon sees
        # the same stream and can nudge instead of cutting to answer-only.
        import cn_policy
        m = cn_policy.Monitor({"reasoning_effort": "high"}, 100, 8192, 4000)
        flagged = False
        for i in range(1, 33):
            flagged = flagged or m.feed(7, "x", i, True, True)
        self.assertEqual(m.hit, "single_token")
        self.assertFalse(flagged)
        plain = cn_policy.Monitor({"reasoning_effort": "high"}, 100, 8192, 4000)
        hits = [plain.feed(7, "x", i, True) for i in range(1, 17)]
        self.assertTrue(hits[-1])
        self.assertEqual(plain.reason, "single_token")

    def test_adaptive_raise_on_exhausted_quality(self):
        st = {"standard": {"cap": 2048, "bad": 0, "good": 0}}
        self.assertEqual(hc._update_budget_state(st, "standard", "fallback", ["truncated", "repeat-final"], "budget"), ("up", 2048, 3072))
        self.assertEqual(st["standard"]["cap"], 3072)
        self.assertEqual(hc._update_budget_state(st, "standard", "fallback", [], "budget"), ("up", 3072, 4096))
        self.assertEqual(hc._update_budget_state(st, "standard", "fallback", [], "budget"), ("up", 4096, 5144))
        self.assertEqual(st["standard"]["cap"], 5144)
        self.assertEqual(hc._update_budget_state(st, "standard", "accepted", [], "natural"), None)
        self.assertEqual(st["standard"]["cap"], 5144)

    def test_adaptive_never_exceeds_ceiling(self):
        st = {"standard": {"cap": 4096, "bad": 0, "good": 0}}
        self.assertEqual(hc._update_budget_state(st, "standard", "fallback", [], "budget"), ("up", 4096, 5144))
        self.assertEqual(hc._update_budget_state(st, "standard", "fallback", [], "budget"), None)
        self.assertEqual(st["standard"]["cap"], 5144)

    def test_standard_does_not_auto_downgrade_below_length_floor(self):
        st = {"standard": {"cap": 4096, "bad": 0, "good": 0}}
        for _ in range(6):
            self.assertIsNone(hc._update_budget_state(st, "standard", "accepted", [], "budget"))
        self.assertEqual(st["standard"]["cap"], 4096)
        self.assertEqual(st["standard"]["good"], 0)

    def test_budget_bound_success_never_lowers_the_cap(self):
        st = {"hard": {"cap": 3072, "bad": 0, "good": 0}}
        for _ in range(12):
            self.assertIsNone(hc._update_budget_state(st, "hard", "accepted", [], "budget"))
        self.assertEqual(st["hard"]["cap"], 3072)
        self.assertEqual(st["hard"]["good"], 0)
        self.assertIsNone(hc._update_budget_state(st, "hard", "salvaged", [], "budget"))
        self.assertEqual(st["hard"]["cap"], 3072)

    def test_think_grace_is_bounded_and_keeps_answer_room(self):
        self.assertEqual(hc._think_grace(1024), 256)
        self.assertEqual(hc._think_grace(1536), 384)
        self.assertEqual(hc._think_grace(2048), 512)
        self.assertEqual(hc._think_grace(3072), 512)
        self.assertEqual(hc._think_grace(64), 128)
        self.assertEqual(hc._think_grace(1024, 2048), 256)
        self.assertEqual(hc._think_grace(64, 320), 64)
        self.assertEqual(hc._think_grace(64, 64), 0)
        self.assertNotIn("</think>", hc.THINK_NOTE)

    def test_loop_detector_high_confidence(self):
        loop = "让我们重新检查一下这个问题的条件，然后再继续推导结论。" * 6
        self.assertTrue(hc._thought_loop_reason(loop))
        normal = "第一项检查语法和标点问题。第二项核对价格与单位是否对应。第三项确认表格列数一致。第四项查看结尾是否完整。第五项检查英文半截词。"
        self.assertIsNone(hc._thought_loop_reason(normal))

    def test_requested_chars_follows_the_user_number(self):
        self.assertEqual(hc._requested_chars(self.tok, self._prompt("详细讲一下战锤40K的历史，3000字")), 3000)
        self.assertEqual(hc._requested_chars(self.tok, self._prompt("请写一篇约 2500 字左右的文章。")), 2500)
        self.assertEqual(hc._requested_chars(self.tok, self._prompt("写三千字的说明")), 3000)
        self.assertEqual(hc._requested_chars(self.tok, self._prompt("先写5000字，再缩短到800字")), 800)
        self.assertIsNone(hc._requested_chars(self.tok, self._prompt("讲一讲春秋战国的历史")))

    def test_requested_chars_only_uses_the_last_user_message(self):
        p = self.tok.encode("<|im_start|>user\n写3000字<|im_end|>\n<|im_start|>assistant\n好<|im_end|>\n<|im_start|>user\n继续<|im_end|>\n<|im_start|>assistant\n")
        self.assertIsNone(hc._requested_chars(self.tok, p))

    def test_budget_prompt_uses_the_requested_length(self):
        prompt = self._prompt("详细讲一下战锤40K的历史，3000字")
        ids = hc._budget_prompt(self.tok, prompt, [], 3000, 0)
        txt = self.tok.decode(ids)
        self.assertIn("1950 至 3000 字", txt)
        self.assertEqual(hc.ANSWER_TOKENS_MAX, 8192)


if __name__ == "__main__":
    unittest.main()
