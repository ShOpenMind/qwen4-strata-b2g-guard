"""Offline regression for B2G final-answer fragment checks (stdlib only)."""
import os
import sys
import unittest
from pathlib import Path

# Keep test/test-run diagnostics out of a checkout and never touch user state.
import tempfile as _tempfile
_TEST_STATE = _tempfile.mkdtemp(prefix="b2g-test-state-")
os.environ["B2G_STATE_DIR"] = _TEST_STATE
os.environ["B2G_REWARD_STATE"] = os.path.join(_TEST_STATE, "reward-state.json")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b2g_guard as g


GOOD = [
    "这款工具能减少办公室 interruptions，并提升专注度。团队可以用 RFC、ADR（incident response）和 bug 跟踪来沉淀决策。只要每个人把上下文写清楚，远程协作同样可以高效。会议不必很多，但目标、负责人和截止时间必须明确。",
    "我们可以用 Docker、Kubernetes、FastAPI 和 PyTorch 搭建服务，也可以使用 GitHub 管理代码。HTTP API 返回 JSON，出错时记录 traceback 并排查 timeout。只要流程清楚，大家就能配合得很好，遇到问题及时沟通并记录结论。",
    "**重点：先做试点。** 试点结束后再写复盘报告，避免一次性铺开带来的风险。每个小组先选出负责人，再约定检查时间。",
    "公式如下：$$\\frac{1}{6}+\\frac{1}{8}-\\frac{1}{12}=\\frac{5}{24}$$，所以需要 4.8 小时。计算过程清楚，答案也符合题意。",
    "This is an English answer about interruptions and software teams. It should never be rejected by the Chinese fragment checker even if words look incomplete for streaming reasons.",
    "这是一段中文说明，里面有公式 $a_i + b_{j}$ 以及链接 https://example.com/some/path 和文件 C:\\Users\\Alice\\report.pdf，还有一个自造的 longtechnicaltermxyz 完整词，不应仅因为词典没有就判错。",
]
BAD = {
    "latin-prefix": ("这个方案能减少办公室 interrupti，并提升团队专注度。通过固定的沟通节奏和清晰的文档，每个人都能更好地安排自己的工作，减少无效会议。", "latin-fragment"),
    "latin-suffix": ("这个方案能减少办公室 ruptions，并提升团队专注度。通过固定的沟通节奏和清晰的文档，每个人都能更好地安排自己的工作，减少无效会议。", "latin-fragment"),
    "latin-novowel": ("这个方案能减少办公室 zxqwp，并提升团队专注度。通过固定的沟通节奏和清晰的文档，每个人都能更好地安排自己的工作，减少无效会议。", "latin-fragment"),
    "latin-apostrophe": ("这个方案能减少办公室 specxesl'，并提升团队专注度。通过固定的沟通节奏和清晰的文档，每个人都能更好地安排自己的工作，减少无效会议。", "latin-fragment"),
    "quote": ("他说：“先做试点。\n\n试点结束后再写复盘报告，避免一次性铺开带来的风险。每个小组先选出负责人，再约定检查时间，确保工作能够顺利推进。", "fragment-markup"),
    "repeat": ("第一，提前准备会议材料。第二，明确每个人的负责人。第一，提前准备会议材料。第二，明确每个人的负责人。第一，提前准备会议材料。第二，明确每个人的负责人。最后要按时检查结果。", "fragment-repeat"),
}


class FragmentGuardTest(unittest.TestCase):
    def test_good_documents_pass(self):
        for i, text in enumerate(GOOD):
            with self.subTest(i=i):
                self.assertIsNone(g.detect_bad_answer(text, final=True))

    def test_bad_fragments_rejected(self):
        for name, (text, expected) in BAD.items():
            with self.subTest(name=name):
                self.assertEqual(g.detect_bad_answer(text, final=True), expected)

    def test_lexicon_loaded(self):
        words = g._fragment_words()
        self.assertGreater(len(words), 25000)
        self.assertIn("interruptions", words)



if __name__ == "__main__":
    unittest.main(verbosity=2)
