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

WARHAMMER = """战锤40K（Warhammer 40,000）的历史横跨数万年。在黑暗时代之后，人类重新发现亚空间航行技术，进入“黄金时代”（Age of Gold / Golden Age of Humanity）。星际殖民迅速扩张，多个殖民星球被迫再次面对无尽战争。

**六、帝国的崛起：大十字军**
在黄金时代的混乱中，「帝」（The Emperor）出生于泰拉，统一了地球，然后发动大十字军。二十位基因原体（Primarchs）各有各的军团：Lion El'Jonson、Fulgrim、Perturabo、Jaghatai Khan、Leman Russ、Rogal Dorn、Konrad Curze、Sanguinius、Ferrus Manus、Angron、Roboute Guilliman、Mortarion、Magnus the Red、Horus Lupercal、Lorgar Aurelian、Vulkan、Corvus Corax、Alpharius Omegon。战帅荷鲁斯在混沌的诱惑下背叛了帝皇，史称荷鲁斯之乱（Horus Heresy）。帝国从此进入漫长而黑暗的岁月。

**七、今日的银河**
星际战士（Adeptus Astartes）、帝国卫队（Imperial Guard）、机械修会（Adeptus Mechanicus）与审判庭（Inquisition）共同守卫着人类。古老的语言里说：In the grim darkness of the far future, there is only war。
"""

LANGMIX = """年至一万五千年，持续数千年。但 Men of Iron 叛乱——智能机器反叛人类，摧毁大部分科技与帝国。战争持续数千年，人类被打散，失去几乎所有技术，退回黑暗。这段时期称为 Long Winter 或 Age of Strife proper： humanity 在废墟中生活数千年，星际旅行中断，文明破碎。

随后是 Golden Age of Humanity：人类重建，发现亚空间旅行再次可用（Navigator Houses 帮助导航），扩张 across stars，建立新帝国。这个黄金时代约从公元前一万年起，持续数千年。人类 colonize 整个 galaxy，建立 cities、trade networks、warp lanes。但扩张带来冲突：各 faction 竞争，资源耗尽，政治内讧。

## 三、Council 与大裂隙

在黄金时代末期，人类建立 Council——一个 governing body，管理星际殖民。但 Council 崩溃：内部战争、背叛、资源枯竭。这个时期称为 Interregnum：约数千年，人类帝国 fragmented，warp lanes 不稳定，贸易中断，技术退化。各 world 孤立，文明衰退。大裂隙（Big Eye）——亚空间中的一个 anomaly——也在此期出现，干扰 navigation。

Interregnum 持续数千年， humanity 再次破碎。但 Navigator Houses 存续，提供导航；某些 world 保留技术；混沌渗透 galaxy，daemon worlds 出现。人类在黑暗中挣扎数千年，等待重建。

## 四、帝国的崛起：大十字军

约公元前四千年，一个 immortal being——the Emperor——出现。他不是神，而是 powerful entity，用意志和力量 unified Earth，建立第一个 empire。他创造 Primarch Children——十二个基因子，每个有 superhuman 能力，作为 his  generals 和 successors。Emperor 统一 Earth 后，发起 Great Crusade：扩张 across galaxy， reunite 人类 world， bring 它们 under 帝国 rule。
"""

MILDMIX = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "langmix_mild_sample.txt"), encoding="utf-8").read()
MILD2 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "langmix_mild2_sample.txt"), encoding="utf-8").read()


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

    def test_warhammer_english_titles_are_not_cotleak(self):
        # 2026-12-29 11:00 战锤40K 连拒三次：专有名词里的 of/the/is 让旧的
        # 绝对计数（>=8 个虚词）判定 cot-leak，实际是正常中文回答（8-9/57-96）。
        leak, nw, ns = g._latin_is_cotleak(WARHAMMER)
        self.assertFalse(leak, (nw, ns))
        self.assertEqual(ns, 9)
        self.assertIsNone(g.cot_leak_reason("这是一个回答开头。" + WARHAMMER))
        self.assertIsNone(g.detect_bad_answer(WARHAMMER, final=False))

    def test_english_prose_drift_is_language_mix(self):
        # 2026-12-29 11:11 战锤 2b936c61f6b5: 放宽 cot-leak 后正文大量用英文
        # 日常词替换中文（fought 数万年 / 一个 governing body）。旧虚词密度
        # 阈值不再命中，需要单独的 language-mix 闸；但 WARHAMMER 这类专名多
        # 的正常样例（han 185、lowercase 10）必须放过。
        self.assertTrue(g._language_mix(g._prose_text(LANGMIX)))
        self.assertEqual(g.cot_leak_reason(LANGMIX), "lang-mix")
        self.assertEqual(g.detect_bad_answer(LANGMIX, final=False), "lang-mix")
        self.assertFalse(g._language_mix(g._prose_text(WARHAMMER)))
        self.assertFalse(g._language_mix(g._prose_text(TECH)))

    def test_mild_english_mix_is_language_mix(self):
        # 2026-12-29 11:57 probe aa851f7b2cc5: 1054 Han / 711 Latin / 38 lowercase.
        # The first gate (latin > han, >=40 lowercase) missed this milder drift.
        self.assertFalse(g._latin_is_cotleak(g._prose_text(MILDMIX))[0])
        self.assertTrue(g._language_mix(g._prose_text(MILDMIX)))
        self.assertEqual(g.cot_leak_reason(MILDMIX), "lang-mix")
        self.assertEqual(g.detect_bad_answer(MILDMIX, final=False), "lang-mix")
        self.assertFalse(g._language_mix(g._prose_text(WARHAMMER)))
        self.assertFalse(g._language_mix(g._prose_text(TECH)))

    def test_long_answer_mild_english_mix_is_language_mix(self):
        # 2026-12-29 12:01 probe 53d956989c20: 2814 Han / 1207 Latin / 58 lowercase.
        # The diluted mix over a 5000-char answer must also be rejected.
        self.assertTrue(g._language_mix(g._prose_text(MILD2)))
        self.assertEqual(g.cot_leak_reason(MILD2), "lang-mix")
        self.assertEqual(g.detect_bad_answer(MILD2, final=False), "lang-mix")
        self.assertFalse(g._language_mix(g._prose_text(WARHAMMER)))
        self.assertFalse(g._language_mix(g._prose_text(TECH)))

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
