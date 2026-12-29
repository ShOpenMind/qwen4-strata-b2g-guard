# Qwen4 · Strata B2G Guard

**简体中文** | [English](README.en.md)

一个运行在本地 Strata Control 服务上的**实验性推理质量控制器**：在**不修改模型权重、不更换量化、不改写引擎**的前提下，通过内存补丁截断失控的长思考、为最终答案保留独立预算、拦截思维链泄漏/重复/残句/半截英文词，并支持可回退的采样奖励学习与名词优先检索指令。

> 非官方项目，与 Qwen、Strata、DeepSeek Harness 均无隶属关系。只在指定的 Strata Control 版本上验证过；属于个人实验性工具，不承诺通用兼容或生产稳定性。

## 这是啥、不是啥

- **是**：Python 标准库写的“外挂护栏 + 采样/预算调度器”。挂载点为 Strata Control 0.1.95 的 `serve/server.py`（运行时从原文件读取并在内存里做锚点补丁，不落盘修改原文件）。
- **不是**：新模型、LoRA / 微调权重、量化方案、推理引擎，也不是 DSH 插件。
- 本仓库**不包含**：模型权重、第三方 `server.py` 源码、任何 API Key、个人配置、真实会话或运行日志。

## 它解决什么问题

| 失效模式 | B2G 的做法 |
| --- | --- |
| 思维空转、一直自我怀疑、最终没有正文 | 思考阶段设硬上限并强制关闭 `</think>`；最终答案单独开预算，绝不和思考抢 completion 配额 |
| 思维链暴露到可见答案、夹杂 `hmm` 或草稿英文 | 思考 token 先被收集；最终答案另起干净请求 + 较低温度采样；识别泄露标记后丢弃重试 |
| 中文复读、生造拼接词、半文半白 | 答案守卫 + 片段/重复/半截拉丁词检测；先修排版再验证，不合格可重试或取最佳片段 |
| 英文词截断（如 `interrupti`）混入中文 | 内置常用英文词表（FrequencyWords 前 30k，见第三方声明），检测“像完整词前缀/后缀但并非常用完整词”的片段 |
| 长工具调用循环不交付 | `b2g_loop_guard` 检测历史里过多 assistant/tool-call 标记，直接要求输出最终答复 |
| 问型号/专名时不查资料、凭印象编造 | `b2g_search_flow` 自动抽取疑问句里的名词/型号；存在 `web_search` 工具时，在消息列表末尾注入“先确认名词再回答”的指令（不修改持久化历史） |
| 直接作答被思考档的采样参数拖累 | 非思考请求恢复 instruct 模型卡采样；思考与答案阶段分离采样预算 |
| 思考到点被一刀切断，思考和可见正文都停在半句 | 预算到点先写 `THINK_NOTE` 收束提示，再给最多 512 token 的 grace 让模型自己写 `</think>`；仍不结束才硬关（`end=nudged`）。循环检测同理：先写 `THINK_LOOP_NOTE` 再给 grace |
| 回答里大段英文混进中文（专名、翻译腔） | `_language_mix`：汉字≥300、拉丁字母×3≥汉字数、且小写英文词≥30 → `lang-mix`，按 cot-leak 重试；重试提示要求全文用通顺的简体中文 |
| 用户要“3000 字”，回答只有一千来字 | `_requested_chars` 解析最后一条用户消息里的“N 字/词”，把 `target_chars` 对齐到 N；最终答案预算由 `B2G_ANSWER_TOKENS_MAX` 封顶（默认 8192） |
| “讲讲某作品的历史/设定”被当成纯创作，不查就编 | `_FACTUAL_TOPIC_RE` 命中且带 `web_search` 工具时追加“【事实类问题判定】第一次响应必须只发起 web_search 工具调用”，并收窄“纯创作”豁免 |

## 目录结构

```
start_body.py         入口：校验 SHA、内存补丁 server.py、启动服务
b2g_hardcut.py        思考硬切断 + 最终答案独立生成 + 答案阶段守卫调度
b2g_guard.py          答案质量检查（CoT 泄漏、重复、残句、半截词）、采样清洗、重试提示
b2g_loop_guard.py     多轮工具调用死循环的拦截指令
b2g_lexicon.py        常用英文词表（gzip+base64，来源见 THIRD_PARTY_NOTICES.md）
b2g_reward.py         奖励评分 + 上下文 Thompson Bandit（可选闭环）
b2g_search_flow.py    名词抽取 + 名词优先检索注入
b2g_state.py          运行状态/日志目录解析
cn_policy.py          思考预算策略、重复/退化信号检测
cn_body_guard.py      中文正文重复度分析（B2G 中只用于分析，不直接施加 token 惩罚）
config/profile.example.json  脱敏后的 Strata profile 字段示例（需自行填占位符）
test_*.py             纯合成数据离线单元测试
```

## 环境要求

- **Strata Control 0.1.95**，且 `serve/server.py` 的 SHA-256 必须为：
  ``
  c6357ef3d91e3a8d1fb7375a4aa45ccb581e951e94d7294e0ad9cb5479e473c8
  ``
  版本不同会直接报错退出，不会带着错位补丁启动。新版本请重新验证锚点后再更新 `start_body.py`。
- Python 3.11+（在 3.12 上测试），**无第三方运行时依赖**，`pip install` 都不需要。
- 一份可用的 Strata 文本模型 profile（从 `config/profile.example.json` 复制并填写实际路径、模型名、端口、本地 API Key 等）。
  建议把 profile 的 `reasoning_budget_tokens` 设为 ≥ 6144：`cn_policy.Monitor` 的 `limit` 就取自它，低于 `THINK_CAP` 会先触发 server 侧的 wrap。

## 快速开始（PowerShell）

``@powershell
# 1) 把 Strata 控制目录与你自己的 profile 指给 B2G（按实际路径修改）
$env:STRATA_CONTROL_DIR = "C:\Path\To\Strata\control"
$env:STRATA_B2G_PROFILE = "C:\Path\To\Strata\qwen4-256k-profile-B2G.json"
$env:B2G_STATE_DIR = "$env:LOCALAPPDATA\B2G\state"

# 2) 只做兼容性检查（不启动服务、不占端口）
& "$env:STRATA_CONTROL_DIR\python\python.exe" -B -X utf8 .\start_body.py --check

# 3) 启动（--host/--port 等其余参数会透传给原生 server.py）
& "$env:STRATA_CONTROL_DIR\python\python.exe" -B -X utf8 .\start_body.py --engine strata --config $env:STRATA_B2G_PROFILE --host 0.0.0.0 --port 18500
```

说明：

- `STRATA_B2G_PROFILE` 必须与 `--config` 指向同一个文件，否则脚本会拒绝启动，避免把补丁误挂到别的基础配置上。未设 `STRATA_B2G_PROFILE` 时默认是 `STRATA_CONTROL_DIR/qwen4-256k-profile-B2G.json`。
- 启动前请先停掉同一端口上的旧服务（例如原 Strata 桌面内置模型服务），避免抢显存/端口。
- 若你的 Strata python 位于 `STRATA_CONTROL_DIR\python\python.exe` 之外，把上面的解释器路径换成实际路径；`STRATA_CONTROL_DIR` 仍须指向含 `serve/server.py` 的目录。
- 本仓库不附带 `start-B2G.cmd` 等一键脚本，因为启动器、profile 命名和桌面/服务部署方式因机器而异。请把你原来的启动命令接到上面的入口即可。
- Windows 下 `$env:...` 只在当前 PowerShell 会话生效；需要持久化请用系统环境变量设置。

## 运行配置

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `STRATA_CONTROL_DIR` | 当前工作目录 | 含 `serve/server.py` 的 Strata Control 根目录 |
| `STRATA_B2G_PROFILE` | `STRATA_CONTROL_DIR/qwen4-256k-profile-B2G.json` | 允许挂载 B2G 的 profile 路径（安全阀） |
| `B2G_STATE_DIR` | 本仓库目录 | 诊断日志与学习状态目录；不存在会自动创建 |
| `B2G_REWARD_STATE` | `B2G_STATE_DIR/reward-state.json` | 覆盖 bandit 状态文件路径 |
| `B2G_REWARD_DISABLED` | 未设置 | 设为 `1/true/yes/on` 关闭自适应采样（返回默认 balanced） |
| `B2G_THINK_CAP` | `5144` | 思考阶段硬上限（tokens）。按任务档 simple 256–768 / standard & hard 2048–5144 自适应（`budget-tuning.json`，`B2G_BUDGET_ADAPT=0` 关闭），同时受 `B2G_THINK_RATIO` 与 `reasoning_budget_tokens` 约束 |
| `B2G_MIN_ANSWER` | `768` | 为最终答案预留的最小 token 数 |
| `B2G_ANSWER_ATTEMPTS` | `3` | 最终答案最多独立生成次数 |
| `B2G_THINK_RATIO` | `0.55` | 思考上限相对 `max_tokens` 的比例上限 |
| `B2G_ANSWER_TOKENS_MAX` | `8192` | 最终答案单次生成的 token 封顶；`0` 关闭封顶 |
| `B2G_THINK_GRACE_SHARE` / `B2G_THINK_GRACE_MIN` / `B2G_THINK_GRACE_MAX` | `0.25` / `128` / `512` | 预算或循环到点后的收尾宽限（grace）token 比例 / 下限 / 上限 |
| `B2G_BUDGET_ADAPT` | `1` | `0` 关闭思考档位预算自适应（`budget-tuning.json`） |
| `B2G_TARGET_CHARS` | `6000` | 鼓励模型写到的目标正文长度（仅用于提示，不是硬截断） |
| `B2G_SHORT_ANSWER_CHARS` | `1600` | 判定“短问题”的字符阈值 |
| `B2G_SHORT_ANSWER_TOKENS` | `2048` | 短问题的答案 token 预算 |
| `B2G_THINK_TUNING_FILE` | 仓库内 `think-tuning.json` | 可选 JSON，仅覆盖思考阶段采样参数；文件不存在=不改参数 |

`B2G_THINK_TUNING_FILE` 可接受键：`temperature`、`top_p`、`top_k`、`min_p`、`presence_penalty`、`frequency_penalty`、`repetition_penalty`、`penalty_last_n`。它只影响思考流，不影响最终答案采样。

## 运行时行为（从请求进入到返回的流水线）

1. **启动** `start_body.py` 读取 Strata 原始 `server.py`，校验 SHA-256 与各个文本锚点，把一个包装层插入引擎调用路径。原始 `server.py` 文件不被改动。
2. **请求预检** 如果消息中存在检索类工具（`web_search` 等，或名称含 search 且不是 file/code/grep/repo 等），`b2g_search_flow.apply` 从最新用户问题抽取名词/型号/专有名词（最多 10 个，纯规则、零模型开销），在消息副本末尾追加“先查名词还是直接答 / 搜索结果已返回后先核对名词”的临时指令；没有搜索工具则完全 off，不改消息。
3. **思考预算** `b2g_hardcut` 按任务分档（simple 256–768 / standard 与 hard 2048–5144，初始 384 / 4096 / 5144）并结合 `B2G_THINK_RATIO=0.55` 计算思考预算；预算到点先写 `THINK_NOTE` 收束提示再给 grace（25%，128–512 token）让模型自己写 `</think>`，仍不结束才硬关。循环检测同样先写 `THINK_LOOP_NOTE` 再给 grace。`cn_policy.Monitor` 在硬切流程中只按预算水位收口（`budget_only=True`，不做循环 wrap），`cn_body_guard` 的 logit bias/惩罚升级仍停用。
4. **独立作答** 思考结束后，最终答案用另一段生成预算与干净采样（默认 `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`）生成；候选文本由 `b2g_guard` 检查：思维链标记/语气词、中文重复、语言混合（`lang-mix`）、半截拉丁词/片段、列表或表格残句、Markdown 断裂等。不通过则带修复提示重试；`_requested_chars` 会把目标字数对齐到最后一条用户消息的“N 字”，答案预算由 `B2G_ANSWER_TOKENS_MAX` 封顶。多轮尝试后仍不理想则从候选中取可用片段或输出失败说明。
5. **工具循环防护** `b2g_loop_guard` 在 prompt 历史里已有大量 `<|im_start|>assistant` / `<tool_call>` 标记时，在最后一轮注入“不要再调用工具，直接交付最终答复”的临时系统指令。
6. **奖励学习（可选）** `b2g_reward` 把每次尝试的接受/重试/拒绝原因转为带符号奖励，在首次尝试与重试语境下分别维护 Thompson Bandit，选择后续的采样/提示配方并持久化到状态文件。禁用环境变量后行为回到固定 `balanced`，不影响主流程。它只观察、不写模型权重。
7. **收尾** 最终答案追加服务识别的 stop token，避免 Strata 把最终答案当作未完成流而再次调用旧 guard。

## 诊断日志与隐私

默认运行会在 `B2G_STATE_DIR`（未设置时是仓库目录）写：

- `b2g-events.jsonl`：请求级诊断/路由/事件元数据（请求 id、阶段名、原因、长度、耗时等）。
- `b2g-rejected.jsonl`：被质量守卫拒绝的候选取样内容（**可能包含用户输入或模型生成的原始文本**）。
- `reward-state.json`：bandit 的统计状态（不含原始对话，但含请求 id 和计数）。

这些文件都已写入 `.gitignore`，**不要提交、不要公开分享**。如果机器是多人共享的，建议把 `B2G_STATE_DIR` 指向权限受限的私有目录，并定期清理。

## 离线测试

``@powershell
python -m unittest discover -p "test_*.py" -v
```

测试仅使用合成文本，不读取真实对话；启动时自动把日志/状态重定向到随机临时目录。覆盖：

- 常见英文/技术术语不被误杀，以及截断词、重复片段、伪引号等异常；
- 奖励打分、bandit 更新/持久化/学习；
- 名词抽取、预检索指令注入、无搜索工具时保持 off；
- 最终答案片段/残句检测的若干合成回归样例。

GitHub Actions 在 Ubuntu / Windows × Python 3.11 / 3.12 上运行同一套测试。

## 调参建议（保守）

- 想更快：优先降低 `B2G_THINK_CAP` 或增大 `B2G_MIN_ANSWER`，确保答案仍有足够预算；不要降低答案采样质量。
- 回答被频繁判截断/半截词：检查 `b2g-events.jsonl` 的 `guard-reject` 原因与 `b2g-rejected.jsonl`；如果是误杀专属名词，可在 `b2g_lexicon.py` 的词表/过滤逻辑中补充白名单或替换检查规则，而不是简单关闭全部守卫。
- 追踪工具调用死循环：搜索 `loop-guard` 事件；调整 `b2g_loop_guard` 里 assistant/tool-call 计数阈值。
- 不想让 bandit 探索：先设 `B2G_REWARD_DISABLED=1` 固定采样；确认行为后再关闭。
- 临时禁用搜索注入：去掉工具定义中的 `web_search` 即可，代码不会凭猜测构造工具名。

## 已知限制

- **强耦合于 Strata Control 0.1.95 私有 `server.py` 的文本结构**。上游改一行代码/参数，SHA 校验就会失败；需要按新代码重新核对 `start_body.py` 的所有锚点并重跑测试。
- B2G 是对解码过程的运行时包装，不是训练/RAG/LoRA；它不能提升模型知识上限，也不能保证生成事实一定正确。关于事实核验请依赖检索源并自行审阅。
- 词表/重复阈值/残句检测是启发式的，存在误杀（专名、代码标识符、外语混排）和漏检的可能；所有质量判断都应结合你自己的真实任务调参。
- 本仓库仅包含经验证源码的脱敏副本；不保证与作者本地最新 WIP 完全一致。

## 更新记录

**2026-12-29（相对首次 2026-12-24 发布）**

- 适配 Strata Control **0.1.95**（`server.py` SHA-256 `c6357ef3…`，所有锚点重验）。
- 思考软着陆：`THINK_NOTE` + grace；循环软着陆：`THINK_LOOP_NOTE` + grace；事件 `hardcut-think-nudge` / `hardcut-nudged-natural` / `hardcut-think-loop-nudge`。
- 思考预算：`THINK_CAP=5144`，初始 384 / 4096 / 5144，floor 2048（standard/hard）、ceiling 5144；`THINK_RATIO=0.55`；取消“预算受限成功自动降档”，只保留升档。
- 语言混合闸 `_language_mix`（`lang-mix`）、长度对齐 `_requested_chars`、答案封顶 `B2G_ANSWER_TOKENS_MAX=8192`、`b2g_search_flow` 事实类强制先检索（`_FACTUAL_TOPIC_RE` / `_FACTUAL_LINE`）。
- 新增 `test_precision_budget.py`、`test_speed_recovery.py` 与 lang-mix 测试样本，共 62 项离线测试。

## License

[MIT](LICENSE)。内置英文词表来源及许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
