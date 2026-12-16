# v2 在线交互平台 + MultiHop-RAG 端到端评测设计

日期：2026-12-16
状态：已由用户批准（推荐方案 A）

## 1. 目标与边界

本设计补 v2 路线图里两个最大的真实缺口，不把阶段性版本说成最终可投递版本：

1. 把本地只读控制台升级为可创建真实任务、查看进度/证据、编辑门禁并导出的在线交互平台。
2. 在冻结的 160 条 MultiHop-RAG e2e 子集上，跑通真实 `deepseek-flash` 的完整 RAG 流程，并如实报告结果、失败和局限。

不做：分布式/多租户/高可用、生产 SLA、跨供应商 exactly-once 计费保证。SQLite 平台限定单机使用；估算 token/cost 不是账单。

## 2. 在线平台

### 2.1 结构

- 继续用 FastAPI。`webapp.py` 保留读侧 API/现有只读快照控制台。
- 新增 `studio_store.py`：SQLite（WAL、外键、`BEGIN IMMEDIATE`）持久化 `jobs`、`job_items`、`usage_ledger`、`events`、`gate_profiles`。不存 API key。
- 新增 `studio_worker.py`：独立可运行的轮询 worker；本地启动 FastAPI 时可显式开启进程内后台 worker。启动/租约过期后自动回收 `running` 任务，逐条从 `job_items` 跳过已完成项。
- 新增 `studio.html`：同一服务下的 `/studio` 交互页；`/` 继续是可公开静态报告风格的只读快照页，两页互相链接。新页面无外部 CDN。

### 2.2 任务流程

1. `POST /api/studio/jobs` 只入队，不直接执行。输入做白名单与范围校验：任务类型、预设范围、调用上限、token 上限。重复提交可带 `idempotency_key`。
2. worker 原子领取任务并持有租约；每个用例的生成与裁判阶段完成后立即写 `job_items`，事件写 `events`。进程中断后过期租约可被重新领取，已完成阶段不重新调用。`BudgetedLLM` 除了有界指数退避重试外，还对同一任务的真实调用开始时间强制可配置最小间隔（新任务默认 0.5 秒、可设 0–5 秒）；单worker串行执行本身也限制并发。
3. 每次真实网络尝试前在 `usage_ledger` 预留保守最坏 token；成功按供应商返回的 usage 结算，失败保留保守占用并标为未知。达到调用或 token 上限时不发下一次请求，任务进入 `budget_exhausted`，保留已有结果。
4. `GET /api/studio/jobs`、`GET /api/studio/jobs/{id}` 返回状态、进度、汇总、用例列表；`POST .../cancel` 请求取消；`POST .../resume` 仅重排未完成阶段。
5. 首版真实执行器为 `multihop_e2e`。现有 v1 运行继续在只读控制台对比；平台结果在同一交互页看汇总、Bad Case/Trace 和导出。

### 2.3 门禁与导出

- `GET /api/studio/gate` 返回当前有效门禁及版本；`PUT` 校验数值范围、键集合、`expected_version` 乐观锁，写新历史版本。修改只影响之后的门禁计算，不改写历史运行 JSON。
- `GET /api/studio/jobs/{id}/export?format=json|csv|markdown` 导出已保存结果；不触发模型调用。

### 2.4 离线测试

- 使用临时 SQLite、TestClient、独立 worker 线程和注入的 Fake 模型；绝不在 CI 调真实 API。
- 覆盖：创建/幂等、进度、逐条续跑、租约过期崩溃回收、取消、429 重试不超调用预算、token 预算耗尽不发包、失败保留、门禁并发冲突/不追溯、导出、静态页关键控件与 API 安全校验。

## 3. MultiHop-RAG 真实端到端评测

### 3.1 样本与公平性

- 只评 `split_manifest_v1.json` 中 `e2e_eval=true` 的 160 条：四类各 40，来自 test；120 条可答、40 条 null。
- 数据、manifest、模板、配置与提交记录存档并保存实际 SHA-256；不在观察到正式结果后改样本、提示或指标。
- 真实 API 冒烟只用 dev split 的小子集；正式评测不再调参。缓存/断点只为减少重复费用，不改变样本。

### 3.2 单套真实 RAG 流程

- 检索：同一公开语料的 BM25 word tokens（title+body），取 Top-5；检索结果及证据召回只作诊断，不是最终答案正确率。
- 证据整理：只按 query 与检索到的文档正文选句，使用语料 IDF、轻量词干与文档标题降权做全局句子排序；每篇最多 4 句、总证据不超过 12 段并限长。**gold evidence/fact 绝不进入生成提示**。
- 生成：`deepseek-flash`、temperature=0、JSON mode、max_tokens=1200，输出 `{answer, refused, claims:[{text, passage_ids}]}`；要求不足时拒答，逐 claim 引用所给段落编号。裁判另行分配 max_tokens=1600。
- 基线/候选不再做未经验证的高分算法宣传：正式主实验只跑一套预注册的 strict-grounded 流程；如以后做提示消融，单独报告，本次不把结果归功于检索提升。

### 3.3 指标（分报，不合成假总分）

- 生成：总数、完成数、API/预算/格式失败数、schema 合法率、截断情况。
- 拒答：40 条 null 的正确拒答率；120 条可答的误拒答率，分母固定写清。
- 答案：可答的闭式 Yes/No 子集用透明规范化规则算 label accuracy；开放推理题用固定 rubric 的 `deepseek-flash` 裁判判断与参考答案语义等价，明示同模型裁判有偏。错误/拒答按未答对计入对应分母，同时报可评分子集，不偷换分母。
- 引用与 groundedness：规则检查 claim 的非空 passage 编号均在本次证据里；裁判逐 claim 判断是否有引用段落支持。引用合法不等于内容被支持，两者分开。
- 汇总按题型给 n、分子/分母、百分比与确定性 bootstrap 95% 区间；失败保留，不删坏样本、不把 N/A 当 0，不合成“总分”。

### 3.4 预算与续跑

- 用户已选：冻结 160 条，在硬上限内跑完。正式任务硬上限：400 次真实网络尝试、2,000,000 token（成功按实际 usage 结算，未知/失败按保守预留占用）。当前未配置单价，不编造金额；有单价时才累计估算成本。
- 先跑 dev 小冒烟确认 API/JSON/证据格式，再跑正式 160。每次请求前原子检查预算，超限立即停；响应、usage、重试与错误全部保留。
- 已有 `llm.py` 客户端保留给 v1；新引擎使用预算化的调用适配层，避免把坏 schema 响应当成功缓存。

### 3.4.1 dev 冒烟后的工程校准记录

正式 test 结果产生前，仅用 dev 4 条真实冒烟暴露并修复了工程问题：① 初版 max_tokens=320 被隐藏推理耗尽，返回空 content/finish_reason=length；提高到生成 1200、裁判 1600 后 4/4 生成 schema 合法、2/2 必要裁判调用完成。② 初版等额每文档选句会漏掉长文中的证据；改为 IDF 加权、轻词干、标题降权并全局选句（dev 诊断可见 TechCrunch/Epoch 两篇的有用句被选入）。裁判输入亦补齐生成时已可见的来源元数据，避免把“文中未写来源”误判成无依据。以上只基于 dev，不查看或据 test 结果调参；最终数字无论好坏均报告。

### 3.5 影响文件

- 新增：`src/rag_quality_studio/multihop_e2e.py`、`studio_store.py`、`studio_worker.py`、`static/studio.html`、对应测试、`reports/v2/multihop_e2e_v1*.json/md`。
- 修改：`webapp.py`（挂载 studio API/页面）、`cli.py`（评测/worker 入口）、`.gitignore`（运行库）、README/路线图/验证边界。

## 4. 验收

1. 本地离线/CI 全绿，新增测试覆盖上述状态机与预算规则。
2. 真实 FastAPI 服务 + 浏览器端到端演示一次任务创建、状态进度、结果/Trace、门禁编辑和导出；截图入档。
3. 真实 MultiHop API 冒烟与正式运行有原始响应、usage、预算账本、汇总；不足/失败如实报告。
4. 才继续收尾多裁判/人工一致性边界、Docker（仅在真实守护进程可用时实测）、README、3 分钟视频与 v2.0 标签；未实现的仍明确列缺口。
