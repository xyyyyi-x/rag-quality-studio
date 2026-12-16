# 实施计划

> 目标：交付一个可复现、经真实API验证的 RAG Quality Studio MVP。按垂直切片推进，每阶段都可测试。
>
> **完成状态（2026-12-16）**：M0–M4全部完成。真实两版各60条完成、最终生成错误0；四项DeepEval原生裁判每项n=48、errors=0；门禁9/9 PASS；离线pytest 38 passed。实际对比数字与局限见 `reports/summary.md`、`README.md`、`docs/resume-and-interview.md`。过程中修复了裁判空/非法JSON并补跑、复核修正了RAG-026过严必含事实标注且仅离线重算规则指标；未修改门禁或伪造结果。Docker守护进程未启动，Dockerfile为未实测的可选交付。

## M0 仓库与密钥基线（进行中）
- Git初始化并提交设计文档。
- `.gitignore`隔离`.venv/`、`.env`、缓存、中间原始响应、IDE文件。
- 本地`.env`从环境读取`DEEPSEEK_API_KEY`，示例文件只给变量名。
- Python 3.12 venv + `deepeval==4.3.7` + pytest/requests/dotenv/rank-bm25/jieba/openpyxl。
- 验证DeepSeek可用模型`deepseek-flash`。

## M1 知识库、检索与生成
- 编写12篇虚构中文员工制度文档；每篇有稳定`doc_id`、标题、章节。
- 加载成chunk：稳定`chunk_id`、doc标题、section、文本。
- baseline检索：简单分词+BM25，Top1上下文，基础回答提示。
- candidate检索：查询归一化+同义扩展、段落分块TopK；可解释重排。
- DeepSeek OpenAI兼容客户端：超时、重试、缓存、Token/延迟记录，不记录密钥。
- RAG生成JSON schema：answer、citations、refused；解析容错。
- 真实小样本验证两版输出。

## M2 评测集与指标
- 人工构建60条评测集（48可回答、12不可回答），含标准答案、证据文档、必含事实。
- 自研指标：Evidence Hit@K/MRR、Citation Validity、Expected Fact Coverage、Refusal Correctness、Schema Valid、latency/token统计。
- 离线单测自研指标边界。
- 实测DeepEval4.3.7导入路径、模型适配、RAG指标类；封装适配层，确保deepseek-flash可用于生成及裁判。
- 设计缓存：生成/裁判均按请求哈希缓存，同输入不重复收费。
- 先在少量可回答/不可回答样本验证原生指标，再扩展全量。

## M3 编排、对比、门禁、报告
- `evaluate`：运行版本，保存逐条答案/上下文/自研指标/DeepEval指标/元数据。
- `compare`：baseline vs candidate总体差值、分类指标、P50/P95延迟。
- `gate`：阈值与回退容忍，输出每项Pass/Fail/NA及退出码。
- `report`：JSON+Markdown+自包含HTML（无外部CDN依赖），含总览表、指标条形、Bad Case、差异。
- CLI子命令：check-config、smoke、eval、compare、gate、report（保持简洁）。

## M4 真实全量验证与交付
- 真实DeepSeek小样本smoke，检查JSON和成本；确认后跑60×2全量。
- 依据真实结果如实记录；不改标准答案去美化模型/版本。
- 运行离线pytest全绿；CI只跑离线测试。
- 泄漏扫描：git tracked files不得含真实key或.env；报告无敏感数据。
- README：价值、架构、指标、真实结果摘要、复现步骤、限制；简历与面试素材。
- 最终git提交并汇报真实结果。

## 验收命令（目标）
```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m rag_quality_studio.cli check-config
.\.venv\Scripts\python.exe -m rag_quality_studio.cli smoke
.\.venv\Scripts\python.exe -m rag_quality_studio.cli eval --config baseline --with-deepeval
.\.venv\Scripts\python.exe -m rag_quality_studio.cli eval --config candidate --with-deepeval
.\.venv\Scripts\python.exe -m rag_quality_studio.cli compare --baseline baseline --candidate candidate
.\.venv\Scripts\python.exe -m rag_quality_studio.cli gate --baseline baseline --candidate candidate
.\.venv\Scripts\python.exe -m rag_quality_studio.cli report
```
