# 架构与关键设计

## 1. 项目是什么

RAG Quality Studio 是一个 **基于 DeepEval 的下游二开项目**：用一个虚构公司的中文制度知识库，对两个 RAG 版本进行真实生成质量与检索质量评测，并把结果变成可执行的质量门禁和可读报告。

它不是从零自研评测内核，也不把DeepEval的能力说成自己的原创。上游提供 `LLMTestCase`、四种RAG原生裁判指标、`BaseMetric` 契约与 `DeepEvalBaseLLM` 适配接口；本项目独立实现业务语料、评测集、被测RAG、模型适配、规则指标、批量编排、缓存、版本对比、门禁与报告。

```mermaid
flowchart LR
    KB[12篇虚构中文制度<br/>62个章节chunk] --> RET[检索器<br/>V1/V2配置]
    EV[60条评测集<br/>48可回答 + 12不可回答] --> RET
    RET --> CTX[检索上下文<br/>chunk_id + 文档/章节]
    CTX --> GEN[DeepSeek deepseek-flash<br/>结构化RAG回答]
    GEN --> ANS[回答 / 引用 / 拒答 / Token / 延迟]
    ANS --> RULE[自研确定性指标<br/>规则可解释]
    ANS --> TC[LLMTestCase]
    CTX --> TC
    TC --> DE[DeepEval 4.3.7原生指标<br/>4项 LLM-as-a-Judge]
    RULE --> AGG[结果聚合 + 缓存 + 元数据]
    DE --> AGG
    AGG --> GATE[版本对比 + 质量门禁]
    AGG --> REPORT[JSON / Markdown / 自包含HTML]
    GATE --> REPORT
```

## 2. 模块与边界

| 模块 | 职责 | 不做什么 |
|---|---|---|
| `knowledge_base.py` | 加载Markdown、按二级标题切分、稳定chunk_id、保留文档/章节元数据 | 不调用模型、不参与打分 |
| `retrieval.py` | 基线char-bigram BM25 / 候选jieba加权BM25、同义词扩展、轻量重排、置信差距裁剪 | 不生成答案、不硬编码测试题答案 |
| `llm.py` | DeepSeek OpenAI兼容调用、有限重试、超时、内容缓存、Token/延迟统计、错误脱敏 | 不把密钥写日志或缓存 |
| `model_under_test.py` | 检索→提示词→生成JSON→解析→拒答文本识别；输出完整证据链 | 不替模型编造回答；不把解析失败当成功 |
| `deepeval_adapter.py` | 适配DeepEval的模型和指标接口，把LLM-as-a-Judge请求路由到缓存客户端；原生四指标可单独失败记录 | 不改DeepEval内核；不把裁判错误算成0分或1分 |
| `metrics.py` | 继承DeepEval `BaseMetric` 的5个确定性指标 | 不调用LLM；不让规则命中冒充语义正确 |
| `evaluation.py` | 加载配置/数据集、运行两版、保存逐条结果、每5条checkpoint、汇总 | 不做隐藏的自动调参或篡改数据 |
| `gate.py` | 绝对下限、相对基线最大回退、缺失指标即失败 | 不把缺失值当通过 |
| `report.py` | JSON对比、Markdown摘要、自包含HTML；修复/回退/Bad Case；所有失败可追溯 | 不引入外部CDN或前端构建依赖 |
| `cli.py` | check-config/smoke/eval/compare/gate/report | 报告重放不再花API费用 |

## 3. 两版RAG的可解释差异

| 维度 | V1 baseline | V2 candidate |
|---|---|---|
| 分词/索引 | 问句与正文的中文字符二元组+ASCII词；正文BM25 | jieba词级；标题词权重3、章节词权重2、正文权重1 |
| 查询扩展 | 无 | HR/IT受控同义词映射（如年假/年休假、报销/报账、居家/远程） |
| 排序 | 原始BM25得分Top-1 | BM25 + 标题/章节词重合度浅层重排 |
| 上下文 | 固定1个章节 | 最多3个；只保留分数≥Top×0.8的额外命中，避免硬凑Top-K引入噪音；通常只带1个高置信章节 |
| 生成提示 | 基础“根据资料回答”要求JSON、引用、可拒答 | 严格证据边界：不得使用外部知识/猜测；依据不足必须固定拒答句、refused=true且citations=[]；引用只能来自上下文chunk_id；回答需完整保留数字/期限/条件 |
| 温度/输出长度 | 同为0 / 最大700 token | 同为0 / 最大700 token |

注意：两版差异是一个组合消融（分词/加权/重排/裁剪/提示词一起变化），因此不能把整体分数差归因到某一个单独组件。更严谨的下一步应做单因子消融和多次重复采样置信区间；本项目作为MVP明确保留这个局限。

## 4. 数据与证据链

- 语料：12篇Markdown制度，二级标题分节得到62个chunk。`chunk_id`样例：`KB-004#s3`（差旅制度·住宿标准）。
- 评测集：`rag_eval_v1.jsonl`，60条。每条字段：`id, question, answerable, category, difficulty, reference_answer, expected_docs, expected_chunks, required_facts, notes`。
- 48条可回答：每个文档4条，覆盖数字/时限/主体区分/流程/合规判断；含精确必含事实组。
- 12条不可回答：超出知识库或信息不足，用于测“会不会编造/乱引用”。
- 预期证据有文档级和章节级双重标注；Evidence Recall/MRR按章节更严格统计。
- 原始运行产物包括：题目、标准答案、模型原始响应、解析后的答案/引用/拒答、检索Top列表及分数、pipeline上下文、逐条规则明细、DeepEval每项分数/阈值/理由、Token、延迟、配置和数据集哈希、Git commit、模型名、DeepEval版本。

## 5. 为什么自研指标继承DeepEval BaseMetric

1. 说明“二次开发”不只是套壳调用：这些指标可以像上游指标一样被实例化，接收`LLMTestCase`，提供`measure/a_measure/score/reason/success`，并由同一编排调用。
2. 确定性规则与LLM裁判并列保存：规则结果可复现、便宜、易解释；LLM裁判能理解语义但可能漂移、偏袒自家输出、产生成本。不能把二者加权成一个看似精确的“总分”。
3. 5个自研指标：
   - `evidence_recall_at_k`：预期证据章节在检索上下文中的比例；同时从细节取首个命中排名倒数形成Evidence MRR。
   - `citation_validity`：可回答时，引用必须非空且全部为本次检索上下文真实chunk_id；不可回答时，正确拒答还应不附会无关引用。
   - `expected_fact_coverage`：标准答案的必含事实/同义词组是否在回答中命中；属于词面规则，不能识别所有语义等价表达，可能低估，尤其对传统字形/同义改写敏感。
   - `refusal_correctness`：可回答不能误拒答；不可回答应结构化拒答或明确说无法确认。文本拒答短语与结构化flag都检查。
   - `schema_validity`：回答JSON/字段类型有效；解析失败会明确记录而不崩溃。
4. DeepEval原生指标只对48条可回答问题运行；拒答题不强行套用没有参考答案的Contextual Recall等指标，避免伪造分数。无参考答案的拒答行为由自研指标覆盖。

## 6. 缓存、成本与错误处理

- 密钥：只来自本机 `.env` 或环境变量；`.env`在`.gitignore`；模型异常文本经`redact`去掉密钥；缓存只保存模型、响应和Token，不含密钥或请求头。
- 缓存：键为模型、messages、temperature、max_tokens、json_mode的SHA-256。生成和DeepEval裁判都经过各自`DeepSeekClient.chat`；同样请求缓存命中直接复用。报告重渲染不调用模型。`.cache/`、`reports/cache/`不进Git。
- 重试：仅对限流/超时/连接/可重试HTTP状态做最多4次指数退避；鉴权/余额/参数错误不无意义重试。错误在报告中保留脱敏信息；生成失败计`errors`，不会当成功样本。
- LLM裁判失败：每个指标独立try/except；失败记录`error`、`score=None`、不计入均值，门禁要求该必需指标时缺失即失败。
- checkpoint：每5条原子更新结果文件，包含当前摘要；最终写`completed=True`、耗时、新调用/缓存命中/重试/Token等统计。
- 成本：未配置真实单价时只报告Token，不编造货币金额。若用户设置百万Token费率则累加`estimated_cost`。

## 7. 当前验证边界

- 已用真实`deepseek-flash`调用验证生成、JSON解析、四种DeepEval原生指标、裁判缓存与统计。
- 合成60题是工程演示，不是随机抽样；题目和同义词由作者构造，不能宣称泛化到真实生产知识库。
- 裁判与生成使用同一模型系列：可能有self-preference/稳定性偏差，因此结论只描述本次快照，真实数字与门禁结果以`reports/`产物为准。
- 无人工双标一致性/Kappa、无重复采样置信区间、无单因子消融，属于后续工作而不是已做。
- v1最初时点Docker守护进程不可用；2026-12-16用户手动启动Docker Desktop后已真实构建Linux镜像并在容器内通过175项离线测试与`check-config`（无API key、RQS_OFFLINE=1）。这是容器离线验证，不代表真实API容器化或生产加固；见`docs/v2-docker-verification.md`。
- v2交互平台是单机SQLite持久化worker，不是分布式队列；`/studio`真实调用受调用次数/token硬上限保护，但未配置单价时不能给货币金额，失败/未知调用保留保守token占用而非声称账单级精确。
- 真实调用限流为单worker串行 + 每任务开始时间最小间隔（默认0.5秒、0–5秒可配）+ 有界指数退避；跨进程/多worker共享全局限额未实现，不应声称生产级分布式限流。
- v2真实端到端v1只覆盖冻结160条的单次运行：160条有响应但16条被输出预算截断；准确率固定分母包含失败/误拒答。开放题裁判与groundedness均为同模型`deepseek-flash`AI裁判，非独立人工金标；groundedness的98.2%仅限57条可评分子集，不能外推全量。原始JSON、usage、失败均保留。
- v1.1是v1结果之后用户批准的flash-only输出预算修订（生成1200→2400、裁判1600→3200，其他不变）；真实233次调用/535,390 token，schema合法158/160、总体答对65/120、groundedness72/73仅限可评分子集。它是事后探索性单次复跑，v1仍是首次主结果；两预算同时改不能全归因生成，不宣称显著，也不替代多裁判/独立人工κ。人工κ工具已备，但用户明确决定跳过；真实评分表未填写，κ未产生且不报告。
