# RAG Quality Studio

[![offline-ci](https://github.com/xyyyyi-x/rag-quality-studio/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/xyyyyi-x/rag-quality-studio/actions/workflows/ci.yml)

> 基于 **DeepEval 4.3.7** 二次开发的企业知识库 RAG 中文质量评测与回归平台（AI测试开发实习作品集 MVP）。

> **公网只读报告（v1真实运行）**：https://xyyyyi-x.github.io/rag-quality-studio/
>
> **v2强化进行中（阶段性真实版本，尚非最终可投递）**：已完成真实 MultiHop-RAG 检索消融、76条Agent三轮真实重复与轨迹审计；已实现可本地运行的**持久化交互任务中心**（FastAPI + SQLite队列 + 后台worker + 预算账本，真实浏览器联调通过）并完成**冻结160条真实RAG端到端评测v1**。真实结果有明确短板：160/160收到生成响应但仅144条schema合法（16条被输出预算截断），null正确拒答40/40，可答闭式规则33/75、开放题同模型裁判23/45。仍待完成：可持续的公网在线部署、多裁判/独立人工一致性、逻辑推理输出预算的后续版本验证、Docker实测、3分钟演示视频与v2.0标签。CI只覆盖无密钥离线测试，不代表这些目标完成；未完成项不应写进当前简历。详见 [v2端到端报告](reports/v2/multihop_e2e_v1.md) 与 `docs/v2-roadmap.md`。

用一个虚构公司的员工制度知识库，对两版 RAG 进行 **真实 `deepseek-flash` 生成 + DeepEval 原生四项 LLM-as-a-Judge + 自研五项确定性规则指标 + 版本对比 + 质量门禁 + 可视化报告**。

**重要边界**：DeepEval 是上游开源评测内核；本项目是下游扩展。我们没有重写或声称拥有上游的评测指标实现。原创增量是：中文制度语料与60条标注集、被测RAG、DeepSeek新模型适配、基于 `BaseMetric` 的自定义规则指标、批量编排与缓存、版本对比、门禁和报告。详见 [架构与边界](docs/architecture.md) 和 [第三方声明](THIRD_PARTY_NOTICES.md)。

## v2 真实进展（2026-12-16）

### 持久化在线交互任务中心（本地可运行，公开持久托管仍待完成）

```powershell
cd D:\重新出发\rag-quality-studio
.\.venv\Scripts\python.exe -m rag_quality_studio.webapp --port 8000
# 浏览器打开 http://127.0.0.1:8000/studio ；/ 仍保留原只读快照控制台
```

- **真实任务，不是前端假进度**：FastAPI 接收任务只入 SQLite；后台 worker 原子领取/续租；每条生成、每条裁判完成后立即提交检查点；进程中断后过期租约可回收，已完成阶段不重复调用。
- **预算保护**：每次真实网络尝试前原子预留保守最坏 token，成功按供应商返回的 usage 结算；达到调用或 token 上限时不发下一次请求并保留结果。失败/未知尝试保留占用，不谎称账单级精确。
- **限流与重试**：单worker串行执行；同一任务真实调用开始时间强制最小间隔（新任务默认0.5秒，CLI/API可设0–5秒），可重试错误按指数退避并重新走预算预留，鉴权/参数等确定性错误不盲目重试。限流是本地单机任务级最小间隔，不是分布式令牌桶。
- **页面能力**：创建 dev 冒烟/冻结160条/指定用例任务；看真实排队/运行/成功/失败状态、进度、调用与token；筛选 Bad Case、打开 Trace 看问题/答案/逐claim引用/裁判理由/实际证据段落；编辑门禁阈值并版本化；导出 JSON/CSV/Markdown。`/` 的旧版对比、历史报告和只读API保留。
- **验证边界**：`python -m rag_quality_studio.webapp` 是本地单机持久化平台，SQLite/单worker不是分布式生产系统。公开可访问的 GitHub Pages 仍是v1只读报告，**没有把它冒称成公网交互平台**。真实浏览器创建 `smoke_4` 后 worker 实际跑通，截图：[任务完成与预算](docs/v2-studio-succeeded.png)、[Bad Case Trace](docs/v2-studio-trace.png)、[证据段落回放](docs/v2-studio-trace-evidence.png)、[门禁保存为新版本](docs/v2-studio-gate.png)（演示写入仅在本机忽略的 `runtime/demo.sqlite`）。
- **自动化**：SQLite状态机、预算预留/结算/耗尽、取消续跑、租约过期回收、幂等创建、门禁乐观锁、导出、XSS文本转义和真实TestClient后台worker流程均有离线测试；CI不调用付费模型。

### 人工校准工具已备好（尚待两位真人填写，κ未产生）

`calibration-export` 已从v1的58条有效已作答样本中按固定种子分层抽出30条，生成两份互不包含AI裁判标签的盲评表（本地忽略目录 `runtime/human_calibration/rater_A.csv` / `rater_B.csv`）；`calibration-score` 可离线计算答案正确性与claim有支持两项的Cohen κ、一致率、剔除/不确定覆盖。**AI不能替人填表，目前没有人工κ结果**；流程与口径见 [人工校准说明](docs/v2-human-calibration.md)。

### 真实 MultiHop-RAG 端到端评测 v1（预注册流程，失败保留）

完整证据：[报告摘要](reports/v2/multihop_e2e_v1.md) · [逐条原始输出/usage/裁判JSON](reports/v2/multihop_e2e_v1.json)。只评冻结manifest里的160条（四类各40，120可答/40 null）；输入证据仅按query从Top-5 BM25文档抽句，gold evidence/fact只在评分侧，不进入生成提示。

![v2真实RAG端到端结果总览](docs/v2-e2e-overview.png)

| 指标 | 真实结果 | 大白话解释 |
|---|---:|---|
| 生成API响应 / schema合法 | 160/160 / **144/160（90%）** | 都收到响应；16条（时间型7、推理型5、比较型4）隐藏推理吃满输出预算，最终JSON为空或被截断。 |
| null题正确拒答 | **40/40（100%）** | 40条不可回答题全部诚实拒答。 |
| 可答题误拒答 | 46/120（38.3%） | 可回答却过度保守说资料不足，是最大可用性问题。 |
| 闭式Yes/No题规则准确率 | **33/75（44.0%）** | 透明规则；拒答、格式失败都计未答对。bootstrap95%CI 33.3%–54.7%。 |
| 开放题同模型裁判准确率 | **23/45（51.1%）** | `deepseek-flash` 判与参考答案语义等价；裁判1次格式错误/误拒答/格式失败均计未答对。CI 35.6%–64.4%。 |
| groundedness逐claim有支持 | **56/57（98.2%）** | 只是“成功作答且引用格式合法”的57条可评分子集，不代表被拒答/截断的103条也有依据。 |
| claim引用编号合法 | 58/58（100%） | 仅schema合法且未拒答的可答题；按全部120可答、拒答/格式失败计未通过则为58/120（48.3%）。编号合法不等于内容被支持。 |
| 分题型答案正确 | 比较24/40；推理21/40；时间11/40 | 时间比较最弱；引用和groundedness好不等于最终答对。 |

- **真实用量**：218次网络尝试全部结算、0失败未知 = 160次生成 + 58次裁判调用；398,252输入token + 93,688输出token = **491,940 token**，低于本任务硬上限400次/2,000,000 token。未配置单价，报告不编钱数。证据清单/原始数据/corpus/prompt SHA-256见JSON元数据。
- **为什么不能吹成高准确率**：准确率按固定分母把误拒答、裁判失败和16条截断都算未答对。groundedness的98.2%只说明“模型愿意答且格式合法时，多数claim能被裁判找到证据支持”，掩盖不了可答题总体只答对56/120、误拒答38.3%。这是可复核的负面/阶段性结果，不是生产泛化结论。
- **工程教训**：dev冒烟先暴露了三类真问题：生成/裁判输出预算过小导致隐藏推理耗尽返回空content；等额每文档选句会漏长文中的关键句；裁判输入漏了生成时可见的来源元数据。修复后才开正式160条（细节见 [设计记录的dev校准](docs/superpowers/specs/2026-12-16-v2-online-platform-e2e-design.md)）。正式pre-registered v1仍保留16条截断，**没有看test结果后偷偷换参数重跑刷分**；后续若提高生成预算或改证据算法，应作为新版本预先登记并同时保留v1。
- **可信度边界**：单次运行；温度0也不保证供应商端确定性；开放题和groundedness是同模型LLM裁判（可能自偏好/噪声），不是独立人工金标；groundedness可评分子集为57条，不能外推被拒答/截断样本。

### 三分钟演示视频（合成旁白屏幕演示稿）

- **成片**：[rag-quality-studio-v2-demo-3min.mp4](docs/rag-quality-studio-v2-demo-3min.mp4)，**00:03:07.57**，1920×1080 H.264 + AAC 30fps，约7.1MB；公网已验证可访问 [GitHub Pages 视频](https://xyyyyi-x.github.io/rag-quality-studio/rag-quality-studio-v2-demo-3min.mp4)（HTTP 200，video/mp4）。
- **内容**：10个画面依次讲清阶段边界、已有三层成果、SQLite任务中心架构、真实浏览器建任务/Trace/门禁、真实RAG端到端流程与结果、预算实验诚信和剩余缺口。
- **性质要说清**：旁白是Windows中文合成语音，画面是程序生成的屏幕演示稿（[逐场脚本](docs/v2-demo-video-script.md)）。它是可公开播放的**演示初稿与提词稿**，不能冒充本人出镜或已完成脱稿验收；正式投递前需本人至少完整试讲，最好用自己的声音重录。

## v1 真实运行结果（2026-12-16 快照）

- 模型：生成与裁判均为 `deepseek-flash`；DeepEval `4.3.7`；Python `3.12.16`。
- 规模：12篇虚构制度、62个章节chunk、60条问题（48可回答+12不可回答）；baseline与candidate各60条完整结果。
- 运行：baseline完成60/60、生成错误0、耗时约10分55秒；candidate完成60/60、生成错误0、耗时约9分21秒（两版并行、网络波动，耗时只作参考）。
- **质量门禁：PASS，9/9项通过。**
- 全部运行产物在 [reports/](reports/)，可直接看 [HTML报告](reports/report.html) 或 [Markdown摘要](reports/summary.md)。

| 类别 | 指标 | V1 baseline | V2 candidate | 变化 |
|---|---|---:|---:|---:|
| 自研规则 | 结构化输出合法率 | 1.0000 | 1.0000 | 0 |
| 自研规则 | 拒答正确率 | 0.9833 | **1.0000** | +0.0167 |
| 自研规则 | 引用有效性（含拒答不附会引用） | 0.8667 | **1.0000** | **+0.1333** |
| 自研规则 | 证据章节召回 Evidence Recall@K | 0.9792 | **1.0000** | +0.0208 |
| 自研规则 | 证据章节命中 MRR | 0.9792 | 0.9792 | 0 |
| 自研规则 | 标准事实覆盖度 | 0.9792 | **1.0000** | +0.0208 |
| DeepEval原生 | Faithfulness | 0.9917 | **1.0000** | +0.0083 |
| DeepEval原生 | Answer Relevancy | **0.9132** | 0.8934 | **−0.0198** |
| DeepEval原生 | Contextual Precision | 0.9792 | 0.9792 | 0 |
| DeepEval原生 | Contextual Recall | 0.9792 | **1.0000** | +0.0208 |

### 如何诚实解读

1. **候选版修复了基线的真实检索错误**：RAG-010（远程办公提前多久申请）基线检索到“适用范围”而非“申请频率与审批”，于是错误拒答；候选正确检索到 `KB-003#s2` 并回答“提前1个工作日”。
2. **引用与拒答纪律明显改善**：基线在8个不可回答问题上虽然拒答，却仍附上不相关chunk引用；候选正确拒答时引用为空，不误导用户。因此 `citation_validity` 从0.8667升至1.0000。这是本项目自定义的严格规则，不是行业标准分数。
3. **LLM裁判有噪声，不能只看一个数**：候选的Answer Relevancy均值下降0.0198，仍高于绝对下限0.70，且回退没有超过0.05容忍值，所以门禁9/9通过。但逐条看，有些完全正确且简洁的回答也被裁判给低分（如RAG-030候选Answer Relevancy仅0.14）；这提示应结合确定性规则、原始回答和人工复核，而不能把LLM裁判当唯一真理。未做事后挑数据或降低门槛。
4. **不是所有指标都提升**：MRR、Contextual Precision持平，Answer Relevancy下降；候选检索有时多带了一个边缘相关章节（RAG-014 Contextual Precision 0.50），说明“多召回”不总是更好。组合方案整体通过门禁，不等于每个指标、每条样本都更优。
5. **小样本合成数据，不是生产泛化结论**：裁判与生成使用同一模型系列，存在自偏好、随机性和成本问题；只运行一次，无重复采样置信区间、无人工双标一致性、无单因子消融。数字是2026-12-16快照，不能宣称“准确率提升X%”的普遍规律。

### 工程异常与数据复核记录

- DeepEval裁判调用中偶发空/非法JSON：原始终止结果各有一个Faithfulness裁判异常。新增 **JSON格式修复重试** 后只补跑失败指标（`repair-native`）；候选一次仍因输出预算不足为空，增大裁判`max_tokens`后修复成功。最终四项原生指标每项n=48、errors=0；生成回答和延迟统计保留原值。
- 人工复核发现RAG-026只询问“密码至少多少位、多久换一次”，最初却把未询问的“不得与最近5次相同”列入必含事实，导致两版都被误扣分。修正该条`required_facts`仅保留“12位”“90天”后，使用已保存真实输出离线重算规则指标，不重新调用模型、不修改任何原生裁判分数；修正记录保存在两版运行JSON的`annotation_review_history`。
- 初始V1/V2输出Token：生成提示Token合计15666→24551，补全Token合计6755→5590（含少量真实历史缓存请求的输入规模；候选提示更长但输出更短）。新生成请求的墙钟P50约732→632ms、P95约1048→1034ms，仅作工程观测，不是受控性能基准。裁判也会消耗Token：两版各自真实调用数百次，未配置单价所以报告不编造金额，只记录真实Token。
- `.env`仅本机使用，`.gitignore`排除；Git跟踪文件与报告中不含API密钥。开发机Docker守护进程未启动，Dockerfile是可选交付，**未声称容器实测通过**；实际验证路径为本地Python3.12虚拟环境和GitHub Actions无密钥离线CI。

## 项目做什么

```mermaid
flowchart LR
    KB[12篇虚构制度 / 62 chunks] --> RET[V1/ V2 检索]
    Q[60条中文评测集] --> RET
    RET --> GEN[deepseek-flash 结构化RAG回答]
    GEN --> RULE[自研确定性规则指标]
    GEN --> TC[DeepEval LLMTestCase]
    TC --> NATIVE[DeepEval四项RAG裁判]
    RULE --> REPORT[对比 / 门禁 / 异常 / Bad Case]
    NATIVE --> REPORT
```

### 两个版本

- **V1 baseline**：原始问句中文字符二元组BM25，取Top-1正文，基础回答提示。
- **V2 candidate**：jieba词级索引，标题权重3/章节权重2/正文1，HR/IT受控同义扩展，BM25+标题章节重合度浅层重排，最多3个context但只保留分数≥Top×0.8的额外命中，严格依据/引用/拒答提示。
- 相同生成模型`deepseek-flash`、温度0、最大输出700。两版是组合消融，不能把整体差异归因单一组件。

### 指标

**DeepEval原生LLM裁判**（仅48条可回答问题，不把拒答题强套没有参考答案的指标）：
- Faithfulness：回答是否有检索上下文依据；
- Answer Relevancy：回答是否切题；
- Contextual Precision / Recall：上下文相关性与标准答案依据覆盖。

**自研确定性规则指标**（继承DeepEval `BaseMetric`，`score/reason/success`可解释）：
- Evidence Recall@K + MRR：预期证据章节命中；MRR由首命中排名倒数汇总；
- Citation Validity：可回答时引用必须非空且全部在本次检索上下文；不可回答时正确拒答不附会引用；
- Expected Fact Coverage：标准答案的必含事实/同义词组；词面规则可能低估语义等价表达；
- Refusal Correctness：可回答不误拒答，不可回答正确拒答/明确无法确认；
- Schema Validity：JSON与字段类型合法。
- 另记录墙钟/LLM延迟、Token、缓存命中、API错误；所有指标并列报告，不混成一个虚构总分。

## 快速开始

要求：Windows/Python3.12（项目依赖由pip安装；本机使用独立venv）。

```powershell
cd D:\重新出发\rag-quality-studio
# 已存在 .venv；全新环境可创建：
# py -3.12 -m venv .venv   （若py启动器无3.12，请用本机任意Python3.12可执行文件）
.\.venv\Scripts\python.exe -m pip install -e .
Copy-Item .env.example .env
# 编辑本机 .env 填入 DEEPSEEK_API_KEY；不要把 .env 提交到Git

.\.venv\Scripts\python.exe -m rag_quality_studio.cli check-config
.\.venv\Scripts\python.exe -m pytest
```

### 运行真实评测

```powershell
# 小样本先验证接口、JSON输出和裁判（有少量API费用）
.\.venv\Scripts\python.exe -m rag_quality_studio.cli smoke

# 完整运行：每个版本对60题生成 + 48题原生DeepEval裁判
.\.venv\Scripts\python.exe -m rag_quality_studio.cli eval --config baseline
.\.venv\Scripts\python.exe -m rag_quality_studio.cli eval --config candidate

# 若个别裁判JSON失败，只补跑失败指标（复用已有回答缓存）
.\.venv\Scripts\python.exe -m rag_quality_studio.cli repair-native --run baseline
.\.venv\Scripts\python.exe -m rag_quality_studio.cli repair-native --run candidate

# 若标注复核后需要重算规则指标（不调用任何模型，保留原生裁判分数）
.\.venv\Scripts\python.exe -m rag_quality_studio.cli recompute-custom --run baseline

# 对比、门禁、报告
.\.venv\Scripts\python.exe -m rag_quality_studio.cli compare
.\.venv\Scripts\python.exe -m rag_quality_studio.cli gate   # 通过exit0；不通过exit1
.\.venv\Scripts\python.exe -m rag_quality_studio.cli report
```

只跑规则指标/不调用模型：`eval --config baseline --no-deepeval`。离线只读缓存：在`.env`设置`RQS_OFFLINE=1`。缓存位于`.cache/llm/`，内容哈希包含模型、prompt、temperature、max_tokens、json_mode。

## 配置

- `configs/baseline.json` / `configs/candidate.json`：检索策略、TopK、同义词开关、重排、字段权重、相对分数裁剪、提示词风格、温度、max_tokens、超时重试。
- `configs/gate.json`：5个绝对下限 + 4个相对回退容忍；缺失必需指标直接失败。
  - 绝对：schema≥0.98、refusal≥0.90、citation≥0.90、faithfulness≥0.75、answer_relevancy≥0.70。
  - 回退容忍：expected_fact_coverage/faithfulness/answer_relevancy/contextual_recall相对基线下降不得超过0.05。

> 门禁阈值是项目在运行前设定的工程示例，不是行业标准，也没有在结果出来后修改。

## 代码结构

```text
src/rag_quality_studio/
  config.py             环境/路径/脱敏，密钥不打印
  knowledge_base.py     Markdown制度加载、H2分块、稳定chunk_id
  retrieval.py          字符二元组BM25基线；jieba加权BM25候选；同义扩展；重排；裁剪
  llm.py                OpenAI兼容DeepSeek客户端、重试、缓存、Token/延迟统计
  model_under_test.py   RAG系统、两版提示词、JSON容错解析、证据与拒答记录
  deepeval_adapter.py   DeepSeekFlashEvalModel、原生指标构造、非法JSON修复重试
  metrics.py            5个自研BaseMetric与拒答短语检测
  evaluation.py         批量评测、checkpoint、汇总、裁判补跑、标注复核重算
  gate.py               绝对下限/相对回退/缺失失败
  report.py             JSON/Markdown/自包含HTML，修复/回退/BadCase
  cli.py / __main__.py  check-config/smoke/eval/compare/gate/report/repair-native/recompute-custom
configs/                两版RAG与门禁配置
datasets/knowledge_base/ 12篇虚构中文制度（仅演示，不是任何真实公司制度）
datasets/eval/rag_eval_v1.jsonl 60条评测集
reports/runs/           baseline.json / candidate.json（完整真实证据链）
reports/                comparison.json / gate_result.json / summary.md / report.html
tests/                  155个离线测试（不调用付费模型）
docs/                   设计、实现计划、架构、面试与简历素材
.github/workflows/ci.yml 离线CI，无密钥无付费调用
```

## 测试与验证

- **155 passed**（2026-12-16本机离线套件）：覆盖分块/标注完整性；检索基线与候选的证据召回/MRR、候选修复RAG-010、裁剪边界；5个自研指标正常/错误/边界；JSON解析；缓存键与离线命中；Mock全流程无网络；门禁通过/失败/缺失；Markdown/HTML报告；裁判非法JSON修复重试；以及v2真实检索、Agent工具/安全与只读Web控制台相关测试。全部不调用付费模型。
- `check-config`：密钥存在但隐藏、模型名、12篇/62chunk/60题/48+12统计。
- 真实API成功：每版生成60条结构化回答（含少量此前真实smoke响应缓存命中），原生裁判每项最终n=48、errors=0，生成错误0。
- HTML报告自包含，无外部CDN；重放报告只读已保存结果，不再产生API费用。
- GitHub Actions离线CI只运行`compileall`、`check-config`及无密钥的pytest单元/Mock集成测试，不调用付费模型；真实DeepSeek评测结果来自本机实跑。开发机Docker daemon未启动，Dockerfile未实测。

## 文档与作品集素材

- [设计文档](docs/superpowers/specs/2026-12-16-rag-quality-studio-design.md)
- [实现计划](docs/implementation-plan.md)
- [架构与关键设计/局限](docs/architecture.md)
- [实练手册：从跑通到能讲清（新手照着做）](docs/hands-on-guide.md)
- [简历描述与STAR面试素材](docs/resume-and-interview.md)
- [真实评测报告](reports/summary.md) / [HTML可视化报告](reports/report.html)

![RAG Quality Studio HTML报告预览](docs/report-preview.png)

## 后续可做（尚未完成，不要写进当前简历）

- 单因子消融、每配置多次重复采样、置信区间、人工双标一致性Kappa；
- RAG检索与生成分阶段端到端延迟追踪、真实单价成本换算；
- Agent工具调用轨迹评测、Giskard红队模块；
- 轻量Web看板/数据库持久化；
- 扩充真实脱敏语料与更大规模题目，验证外部效度。
