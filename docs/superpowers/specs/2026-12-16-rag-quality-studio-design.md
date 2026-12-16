# RAG Quality Studio 设计文档

- 日期：2026-12-16
- 状态：已定稿，进入实现
- 定位：基于开源框架 DeepEval 二次开发的企业知识库 RAG 中文质量评测与回归平台（实习作品集 MVP）
- 上游：`deepeval==4.3.7`（PyPI，Python >=3.10,<4.0）；本项目是下游扩展，不复制或宣称拥有上游内核。

## 1. 目标与非目标

### 目标

1. 用真实大模型 `deepseek-flash` 驱动一个企业知识库 RAG 问答系统，并对比基线与改进两版检索/提示配置。
2. 用 DeepEval 的原生 RAG 指标（LLM-as-a-Judge）评测真实回答，辅以本项目自研的确定性指标。
3. 输出可复核的逐条结果、版本对比、Bad Case、质量门禁与可视化 HTML/Markdown 报告。
4. 项目可从零复现、可离线测试核心逻辑、可安全配置 API key、可写进简历并经受面试追问。

### 非目标

- 不做通用大模型训练/微调，不自研Transformer，不做高并发SaaS多租户后台。
- 第一版不依赖 Docker 守护进程；只提供可选的容器说明，不把未运行验证的容器说成已通过。
- 不采集真实企业数据；知识库与评测集全部为虚构合成数据。

## 2. 业务场景

虚构“星云科技”的员工服务知识库，覆盖入职、年假、病假、远程办公、差旅报销、采购、设备申请、VPN、信息安全、培训等制度。约12篇中文文档，按 Markdown 标题分节。

### 两个RAG版本

- **baseline**：文档级/简单分块、关键词检索（BM25或等价中文稀疏检索）、Top-1上下文、基础提示词。没有充分依据时仍可能强行回答。
- **candidate**：更合理的中文段落分块与标题保留、查询归一化与同义词扩展、Top-K候选和轻量重排、带证据ID的上下文、严格要求引用来源并在依据不足时拒答。

系统只把检索到的片段提供给 `deepseek-flash` 生成回答。两版使用相同生成模型、温度与最大token，主要差异是检索/上下文组织和拒答提示。回答要求以JSON返回：`answer`、`citations`、`refused`、`confidence`。

## 3. 评测集

- 路径：`datasets/knowledge_base/*.md`、`datasets/eval/rag_eval_v1.jsonl`。
- 规模：60条，版本`v1`，不采集隐私数据。
- 约48条可回答：单条款事实、数字/日期/期限、主体区分、相近条款、跨条款/跨文档组合。
- 约12条不可回答/信息不足：知识库没有答案或问题预设了错误前提，期望正确拒答或澄清。
- 每条字段：`id`、`question`、`answerable`、`reference_answer`、`expected_docs`（证据文档ID列表，可不填章节）、`required_facts`（标准答案必须出现的关键数字/对象/条件，用同义词组表达）、`forbidden_facts`可选、`category`、`difficulty`、`notes`。
- 评测集人工基于知识库编写；不能把测试问题直接泄漏进提示词。小样本、合成数据只用于工程演示，不宣称代表真实生产分布。

## 4. 指标体系

### 4.1 DeepEval原生语义指标（真实LLM裁判）

按安装后的4.3.7实际API选择并固定版本，候选：
- Faithfulness：回答是否由检索上下文支持；
- Answer Relevancy：回答是否切题；
- Contextual Precision / Contextual Recall：检索上下文相关性和对参考答案的覆盖。

使用自定义DeepEval模型适配器接入DeepSeek OpenAI兼容接口，模型名`deepseek-flash`。若某原生指标不适用于拒答题，只在可回答子集统计，不伪造分数。裁判提示/模型/版本写入运行元数据；承认同模型自评偏差，将原生指标与确定性指标并列而非当唯一真相。

### 4.2 自研确定性指标（继承/扩展DeepEval指标接口或独立规则）

- **Evidence Hit@K / MRR**：预期证据文档是否进入Top-K，以及首个命中排名。
- **Citation Validity**：回答引用ID是否存在于本次检索上下文及语料；引用真实、可追溯。
- **Expected Fact Coverage**：标准答案的必含事实组是否命中；数字、时限必须精确匹配，中文同义表达按配置匹配。
- **Refusal Correctness**：不可回答应拒答/澄清；可回答不应误拒答。
- **Answer Non-empty / Schema Valid**：结构化输出与API返回是否合法。
- 运行遥测：延迟、输入/输出Token、估算成本、API错误/重试次数。

### 4.3 聚合与通过规则

- 报告按版本输出：用例总数、可回答/不可回答、各指标平均分或命中率、P50/P95延迟、Token、错误率。
- 对DeepEval指标输出阈值与原因；确定性指标输出每项逻辑的命中明细。
- **Gate**：绝对阈值 + 相对回退容忍。例：候选Refusal Accuracy>=0.90，Citation Validity>=0.90，Faithfulness>=基线-0.05且>=设定下限；如某指标不适用/样本不足必须标N/A，不以0分混淆。
- 返回码：0通过，非0不通过。阈值在`configs/gate.json`配置，不藏在代码中。

## 5. 架构与组件

```text
rag-quality-studio/
  src/rag_quality_studio/
    config.py             # 配置、路径、密钥只从环境/.env读取
    knowledge_base.py     # 文档加载、分块、稳定chunk id
    retrieval.py          # baseline/candidate检索器与可解释打分配置
    llm.py                # DeepSeek OpenAI兼容客户端、重试、超时、用量
    model_under_test.py   # RAG回答生成、结构化解析、拒答判定
    deepeval_adapter.py   # DeepEval模型适配器、原生指标构建（依版本实测）
    metrics.py            # 自研指标：Evidence/Citation/FactCoverage/Refusal等
    evaluation.py         # 批量评测、缓存、逐条记录、版本元数据
    gate.py               # 质量门禁
    report.py             # JSON/Markdown/HTML报告
    cli.py                # smoke/eval/compare/gate/report入口
  datasets/knowledge_base/  # 虚构制度文档
  datasets/eval/            # rag_eval_v1.jsonl
  configs/                  # baseline.json candidate.json gate.json
  tests/                    # 离线单元/模拟API集成测试
  reports/                  # 生成结果（真实API运行产物）
  docs/                     # 设计、架构、面试讲解、简历素材
  .github/workflows/ci.yml
  .env.example .gitignore pyproject.toml README.md Dockerfile
```

### 数据流

`知识库文档 -> 分块 -> 两版检索 -> 上下文拼接 -> DeepSeek生成JSON回答 -> 保存回答/引用/上下文 -> 自研确定性指标 -> DeepEval原生指标 -> 聚合 -> 版本比较/Gate -> JSON/Markdown/HTML报告`

### 关键边界与可解释性

- `retrieval.py`只负责检索，不调用LLM；结果带chunk_id、doc_id、score、source path/title。
- `generator`只使用传入的检索上下文；不在生成层偷加知识库答案。
- `metrics.py`对每条回答可独立调用、可单测；数值与规则可解释。
- `deepeval_adapter.py`隔离上游API变化，其他模块不直接依赖DeepEval内部结构。
- `evaluation.py`对已生成回答和指标分层保存，报告可从缓存重放，不要求重复付费。

## 6. 错误处理与成本控制

- API key仅通过环境变量/本地`.env`注入，`.env`在`.gitignore`；日志、异常、报告脱敏，不打印完整key或Authorization。
- 生成请求按场景设最大token、温度（生成0为主）；设置超时、有限重试与指数退避；处理429/5xx/网络错误；失败样本记录错误状态不计为成功；必要时继续余下样本而非整批崩溃。
- 响应缓存：以模型、提示词/上下文、温度、参数内容哈希为键；相同请求直接复用；报告可离线重跑。缓存目录在`.cache`或`reports/cache`并gitignore，不保存API key。
- 并发低（默认2，可配置1），先小样本smoke确认接口与格式，再跑全量。调用预算/计数显式记录，防止重复评测浪费。
- 解析LLM输出JSON时允许去除代码块围栏，失败则记录schema错误和安全回退，不把原始响应硬当正确结构。
- DeepSeek模型名使用已验证的`deepseek-flash`；DeepEval内置适配若不支持该模型名，则通过自定义模型适配器实现。

## 7. 测试与验证

- 离线单测：文档分块与chunk稳定ID；baseline/candidate检索在fixture上排序；事实覆盖（数字、同义词、缺失）；引用真实性；拒答判定；gate通过/失败边界；缓存键、JSON解析、报告生成。
- 无密钥/Mock API集成测试：用伪响应跑通完整evaluation流程与报告，确保CI无需外网/费用即可验证。
- 真实API smoke：少量问题调用`deepseek-flash`，确认模型名、鉴权、JSON输出与DeepEval判分适配可用。
- 真实全量：60条×2版本；保存每案答案、上下文、指标、耗时、Token与原始版本元数据；若API/配额异常，记录真实失败，不以编造结果替代。
- CI：pytest离线套件 + lint/compile检查；不在CI中放API key或调用付费模型。
- 质量自检：结果文件schema验证、报告数值与原始result重新聚合一致、无密钥泄漏扫描（`git grep`/脚本）。

## 8. 交付与简历边界

- README：项目价值、架构图、两版配置、指标定义、真实API结果摘要、复现命令、局限。
- 真实产物：`reports/`下两版结果JSON、对比summary、HTML报告、Bad Case。
- 面试讲解：为什么不是纯测试/纯算法；RAG检索评价与答案评价区别；LLM-as-a-Judge偏差与非确定性；拒答评测；门禁如何防回退；如何处理API错误、缓存、安全与成本。
- 简历只列真实完成并验证的增量；明确DeepEval是上游开源底座；“二开”指下游扩展：领域知识库/评测集、DeepSeek适配、自研指标、版本对比与门禁、报告与CLI。真实数字在运行完成后填写，不预设虚假提升。
- API key曾出现在对话中，项目完成后建议用户在控制台轮换；仓库不保存密钥历史。
