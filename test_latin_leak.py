import os
import sys
import unittest

# Keep test/test-run diagnostics out of a checkout and never touch user state.
import tempfile as _tempfile
_TEST_STATE = _tempfile.mkdtemp(prefix="b2g-test-state-")
os.environ["B2G_STATE_DIR"] = _TEST_STATE
os.environ["B2G_REWARD_STATE"] = os.path.join(_TEST_STATE, "reward-state.json")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2g_guard as g

MATH = """## 题目分析

设水池容量为单位 1。甲管每小时注 $\\frac{1}{6}$，乙管 $\\frac{1}{8}$，排水 $\\frac{1}{12}$。
净水量为 $\\dfrac{1}{6}+\\dfrac{1}{8}-\\dfrac{1}{12}=\\dfrac{5}{24}$。
注满时间 $t=\\dfrac{24}{5}=4.8$ 小时，即 4 小时 48 分钟。
验算：$4.8 \\times \\dfrac{1}{6}=0.8$，$4.8 \\times \\frac{1}{8}=0.6$，$4.8 \\times \\frac{1}{12}=0.4$。
"""

TECH = """Docker 部署建议：检查健康接口，配置 readiness 和 liveness，统一 timeout。
CI 的 docker build/push、docker compose、GitHub Actions secrets、uvicorn worker、
nginx proxy_read_timeout、gunicorn timeout、Prometheus metrics、OpenTelemetry
tracing、kubernetes livenessProbe、readinessProbe、ConfigMap、Dockerfile、healthz
都要配置。重启策略使用 restart: unless-stopped，日志轮转使用 logging driver。
"""

LEAK = """The user wants a complete answer. Let me think about how to structure this.
I should write the introduction first and then explain the main points. We need
to make sure that the answer is clear and that the tone is appropriate. This
is analysis: the result should be concise and complete.
"""

class LatinLeakTests(unittest.TestCase):
    def test_math_terms_and_latex_are_not_cotleak(self):
        self.assertFalse(g._latin_is_cotleak(MATH)[0])
        self.assertIsNone(g.cot_leak_reason("这是一个回答开头。" + MATH))

    def test_technical_identifiers_are_not_cotleak(self):
        self.assertFalse(g._latin_is_cotleak(TECH)[0])
        self.assertIsNone(g.cot_leak_reason("这是一个回答开头。" + TECH))

    def test_real_english_reasoning_still_caught(self):
        self.assertTrue(g._latin_is_cotleak(LEAK)[0])
        self.assertEqual(g.cot_leak_reason("这是一个回答开头。" + LEAK), "cot-leak")

    def test_mixed_terms_not_repeat_final(self):
        # A clean Chinese explanation discussing the same camera model at length
        # can have a high all-token d8 score because "D810"/"D8100" repeat, while
        # its Chinese prose has no repeated 8-gram. It must not be rejected.
        lines = [
            "D810 是尼康推出的一款全画幅单反，所谓 D8100 多半只是名称写错。",
            "如果讨论中同时出现 D8100 与 D810，应说明前者并非官方型号。",
            "尼康.D810 的传感器规格可以在官网查到，D8100 却查不到对应页面。",
            "论坛帖子里有人把 D810 打成 D8100，于是造成了这场误会。",
            "购买二手相机时要核对机身标识，看到 D8100 就该确认是不是笔误。",
            "D810 的按键布局与旧款相近，这一点也常被 DPreview 用户提起。",
            "参考链接 https://www.dpreview.com/forums/post/58012050 讨论的是 D810。",
            "另一位摄友回复说，他把 D810 和 D8100 当成两台机器比较了很久。",
            "镜头群兼容性属于 D810 的优点，而 D8100 不在尼康产品目录中。",
            "维修店师傅提醒，保修卡上的型号若写着 D8100，需要向卖家核实。",
            "二手交易平台偶尔会出现 D8100 标签，实际交付的仍是 D810。",
            "说明书、包装盒与序列号都能帮助辨别 D810 与 D8100 的差别。",
            "总之请记住，D810 是真实存在的相机，D8100 只是误写的名字。",
        ]
        refs = " ".join("https://www.dpreview.com/forums/post/58012050" for _ in range(9))
        body = refs + "\n" + "\n".join(lines)
        self.assertNotEqual(g.detect_bad_answer(body, final=True), "repeat-final")

if __name__ == "__main__":
    unittest.main()
