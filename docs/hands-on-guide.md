# RAG Quality Studio 实练手册：从跑通到讲清

> 目标：你亲自完成一次“运行验证 → 看结果 → 追一条真实样例 → 读核心代码 → 做小实验 → 口头讲解”。全程约2–3小时。已有真实结果和缓存，前面基础操作通常不再产生API费用。

## 0. 打开终端与统一变量

按 `Win+X`，打开“终端”或“Windows PowerShell”，复制整段：

```powershell
Set-Location 'D:\重新出发\rag-quality-studio'
$py = '.\.venv\Scripts\python.exe'
```

后续命令都在同一个终端窗口执行。若中间关了窗口，重新执行上面两行即可。

> 不要激活`.venv`也可以，`& $py ...`直接调用项目解释器，避免PowerShell执行策略问题。  
> `.env`含真实密钥：不要打开给别人看、不要截图、不要运行`git add -f .env`。你已在聊天中暴露过key，建议先去DeepSeek控制台轮换，再在本地编辑`.env`替换新key。

---

## 第1关：5分钟确认项目和证据都在

### 1.1 环境检查

```powershell
& $py --version
& $py -m rag_quality_studio.cli check-config
```

**应看到**（关键行）：

```text
Python 3.12.16
RAG Quality Studio 配置检查
  root: D:\重新出发\rag-quality-studio
  API key configured: YES (value hidden)
  base_url: https://api.deepseek.com
  model: deepseek-flash; judge_model: deepseek-flash; offline: False
  docs: 12; chunks: 62; eval cases: 60
  answerable: 48; unanswerable: 12
  baseline: strategy=char_bm25 top_k=1 prompt=basic
  candidate: strategy=jieba_weighted_bm25 top_k=3 prompt=strict_grounded
  gate: 5 absolute floors, 4 regression tolerances
```

只要`check-config`正常，说明环境与数据没坏。`API key configured: YES`只检查存在，不显示值。

### 1.2 运行离线测试

```powershell
& $py -m pytest --disable-warnings
```

**应看到**：`38 passed in ...`。约1秒内完成，不调用API、不花钱。  
这些测试是理解项目的“可执行说明书”，先不用全读，后面会按主题运行。

### 1.3 重放门禁

```powershell
& $py -m rag_quality_studio.cli gate
Write-Output "gate exit=$LASTEXITCODE"
```

**应看到**：`gate_passed=True (9/9)`、9行PASS，最后`gate exit=0`。  
这一步只读已保存的两版结果，不调用模型，不再付费。

### 1.4 打开最终报告

```powershell
Start-Process (Resolve-Path '.\reports\report.html').Path
```

浏览器应打开自包含报告。你要亲手指出：

- 顶部绿色`GATE PASS`和`9/9通过`；
- 指标对比表中哪些提升/持平/下降（Answer Relevancy是唯一红色下降）；
- 门禁表：5个绝对下限、4个相对回退容忍；
- “修复/回退/残余问题”区域。

然后在编辑器打开`reports\summary.md`或运行：

```powershell
Get-Content '.\reports\summary.md' -Encoding UTF8 -TotalCount 60
```

**本关通过标准**：你能不看文档说出“两版各60条完成、生成错误0、38测试通过、门禁9/9”。

---

## 第2关：用真实缓存跑一小批，观察运行机制

下面只挑2条已有真实缓存的题，输出到单独的`practice_*.json`，不会覆盖正式结果。加`--no-deepeval`跳过新的LLM裁判调用，只跑规则指标；生成回答通常直接命中`.cache`，不产生新费用。正式的原生裁判分数直接查看已保存的`reports/runs/baseline.json`、`candidate.json`。

```powershell
& $py -m rag_quality_studio.cli eval --config baseline --ids RAG-010,RAG-049 --output-name practice_baseline --no-deepeval
& $py -m rag_quality_studio.cli eval --config candidate --ids RAG-010,RAG-049 --output-name practice_candidate --no-deepeval
```

**应看到**两行`eval finished ... completed 2/2, errors 0`，并打印`custom:`的规则指标均值；因为本次加了`--no-deepeval`，`native:`为N/A。正式原生裁判分数从已保存的完整结果读取。

> 说明：完整缓存位于`.cache/llm/`，被`.gitignore`忽略；不要删除它来“测试是否真调用”——删了会重新花API费用。练习输出`practice_*.json`不纳入正式报告；练习后可删除：
>
> ```powershell
> Remove-Item '.\reports\runs\practice_baseline.json','.\reports\runs\practice_candidate.json'
> ```

### 2.1 追踪全项目最有价值的两条真实样例

直接运行只读检查脚本（保持`$py`已在当前窗口设置）。之前用PowerShell把here-string通过管道传给`python -`时，Windows PowerShell可能添加UTF-8 BOM `\ufeff`，导致`SyntaxError: invalid non-printable character U+FEFF`；改用脚本文件最稳：

```powershell
& $py scripts\inspect_case.py RAG-010 RAG-049
```

脚本本身就是一个小型Python文件，可顺便阅读`scripts/inspect_case.py`。它只读`reports/runs/baseline.json`和`candidate.json`，不调用任何模型。也可以传其他案例ID，例如`RAG-026 RAG-030 RAG-044`。

### 样例A：RAG-010“常规远程办公通常应至少提前多久提交？”

**真实观察**：

| 版本 | 检索结果 | 回答/引用 | 规则分 |
|---|---|---|---|
| baseline | 仅`KB-003#s1`（适用范围），得分21.12排第一 | 误拒答“资料未提及申请提前多久”，还引用错章节 | refusal/evidence/fact全0，native Contextual Precision/Recall 0 |
| candidate | 同时带入`KB-003#s1`和`KB-003#s2`（申请频率与审批），模型引用`s2` | 正确答“至少提前1个工作日通过OA提交…” | refusal/evidence/fact都1，Faithfulness1、Contextual Recall1 |

**你要能解释的问题**：

1. 为什么字符二元组BM25会把“适用范围”排第一？问题里“常规远程办公申请…提前”与s1/s2都有词面重合，简单词面相似度并不等于“能回答问题”。
2. 候选为什么保留两个context而不是一个？s2重排后的分数达到Top×0.8阈值，因此被保留。多召回修复了证据覆盖，但多带了一个不够相关的s1，所以`Contextual Precision=0.50`下降——这是真实的precision/recall权衡。
3. 为什么RAG-010候选Answer Relevancy只有0.1667，明明答案正确？这正是LLM裁判噪声/偏好需要关注的现象；不能只因这个分数就断言回答不相关。需要人工复核、重复采样或跨模型校准。报告保留它，没有篡改。

### 样例B：RAG-049“公司是否为正式员工提供股票期权或员工持股计划？”

知识库没有股权激励，两版都正确拒答。但：

- baseline拒答后仍给`citations=['KB-006#s2']`（办公电脑标准配置），这是不相关引用；`refusal_correctness=1`但`citation_validity=0`。
- candidate拒答文案更标准，`citations=[]`；两个规则分都为1。这是`Citation Validity`从0.8667升到1.0的重要原因，属于自定义的拒答引用纪律。

**本关通过标准**：你能用自己的话复述RAG-010的检索→误拒答→漏证据→候选修复，以及RAG-049的“拒答了但乱附引用”。

---

## 第3关：按依赖顺序读代码（约90–120分钟）

打开整个项目文件夹，建议VS Code。没有VS Code就用任意代码编辑器打开。

```powershell
code .
# 如果code不在PATH，用：explorer.exe .
```

**不要从`report.py`的HTML/CSS开始读**。按下面顺序，配合测试文件看。

### 3.1 先读配置差异（5分钟）

打开`configs/baseline.json`、`configs/candidate.json`、`configs/gate.json`。

只用回答：

- baseline和candidate在retrieval里哪些键不同？
- `gate.json`中绝对下限和相对回退各有哪些？
- 为什么不能把阈值写死在`gate.py`？——配置和逻辑分离，调整可审计。

### 3.2 `knowledge_base.py` + 数据集（10分钟）

读`datasets/knowledge_base/KB-004_差旅与费用报销制度.md`的一篇，然后读`src/rag_quality_studio/knowledge_base.py`的`load_documents`、`chunk_documents`。

- 为什么用`##`二级标题切分？制度条款按章节语义完整，`chunk_id=KB-004#s3`能回溯证据。
- 打开`datasets/eval/rag_eval_v1.jsonl`第一行（编辑器可能显示为一行JSON）。找字段：`question`、`reference_answer`、`expected_docs`、`expected_chunks`、`required_facts`、`answerable`。
- 看RAG-049（不可回答）：`answerable=false`、`expected_docs=[]`、`required_facts=[]`，为什么要设计这类反例？

同步读测试：`tests/test_knowledge_base.py`。可以只跑这组：

```powershell
& $py -m pytest tests/test_knowledge_base.py --disable-warnings
```

### 3.3 `retrieval.py`（20–30分钟，最重要之一）

打开`src/rag_quality_studio/retrieval.py`，按顺序读：

- `char_bigram_tokens`：baseline为什么不需要深度学习，只是字符二元组词频+BM25；
- `jieba_tokens`、`expand_query_tokens`：中文分词、停用词、受控同义词扩展；
- `BaselineCharRetriever.retrieve`：排序取TopK；
- `CandidateWordRetriever.__init__`：标题词重复3、章节词重复2、正文1，BM25索引如何体现字段权重；
- `CandidateWordRetriever.retrieve`：BM25初排→候选池→标题/章节重合bonus→重排→**只保留分数≥Top×0.8的额外命中**。

同步读`tests/test_retrieval.py`，运行：

```powershell
& $py -m pytest tests/test_retrieval.py -v --disable-warnings
```

**口头检查**：为什么“更复杂检索”可能提升召回但降低上下文精确率？候选上下文大小分布如何？（基线固定1；候选大多数1、少数2–3）。字段加权/同义词扩展/重排序/裁剪是一次组合改动，能否把整体提升只归给同义词？不能，需要单因子消融。

### 3.4 `llm.py` + `model_under_test.py`（20–30分钟）

读`llm.py`的`DeepSeekClient.chat`与`make_key`：

- 缓存key包含什么？为什么prompt变化不能复用旧结果？
- 哪些错误重试，哪些不重试？超时/429/5xx与401/400区别；
- `redact`如何避免异常日志泄漏密钥。

读`model_under_test.py`的`build_messages`、`parse_rag_payload`、`RAGSystem.answer`：

- baseline与strict提示词差异是什么？为什么两版用同模型/温度/最大token，才更接近公平对照；
- 模型输出是JSON，Pydantic如何校验？偶尔带Markdown围栏如何容错？
- 响应的`retrieved`、`citations`、`refused`、`prompt_tokens`、`wall_latency_ms`最终保存在哪？

### 3.5 `deepeval_adapter.py`（20分钟，AI测试开发的关键）

先知道上游接口：

- DeepEval内置`DeepSeekModel`的模型价格表不包含当前`deepseek-flash`，所以自定义`DeepSeekFlashEvalModel(DeepEvalBaseLLM)`；
- 必须实现`load_model`、`generate`、`a_generate`、`get_model_name`；指标要求`generate(prompt, schema=...)`返回`(对象, cost)`；
- `a_measure`是异步接口，我们用`asyncio.to_thread`把同步客户端放进线程，避免阻塞事件循环；
- `evaluate_native_metrics`构造四个原生指标；每个指标独立try/except，失败记`error`且`score=None`，不能悄悄当0分；
- JSON修复：裁判偶尔空/非法JSON，增加修复提示+新缓存key重试；候选RAG-023后来把最大输出从1800提高到4096才成功。`repair-native`只补失败指标，保留原始生成延迟/Token。

同步读`tests/test_adapter_repair.py`，运行：

```powershell
& $py -m pytest tests/test_adapter_repair.py -v --disable-warnings
```

**口头检查**：为什么不能直接把`DeepSeekModel(model="deepseek-flash")`丢进去？（实测内置表只有deepseek-chat/reasoner等，不含flash）。你的适配器与上游边界是什么？

### 3.6 `metrics.py`（20–30分钟，第二重要）

打开`src/rag_quality_studio/metrics.py`，先看`_DeterministicMetric(BaseMetric)`如何设置`score/reason/success`并实现`measure/a_measure`，再逐个：

- `EvidenceRecallMetric`：命中比例 + detail中MRR；
- `CitationValidityMetric`：可回答引用非空且全在检索chunks；不可回答正确拒答且不附会引用；
- `ExpectedFactCoverageMetric`：同义词组任一命中；为什么是词面规则、可能漏传统字形/同义改写；RAG-026标注修正故事；
- `RefusalCorrectnessMetric`：flag与文本短语任一表明拒答；可回答误拒答=0；
- `SchemaValidityMetric`。

运行：

```powershell
& $py -m pytest tests/test_metrics.py -v --disable-warnings
```

打开`tests/test_metrics.py`，每条断言对应什么业务错误？尤其Citation fake id、unanswerable citation hygiene、Fact partial0.5。

### 3.7 `evaluation.py` → `gate.py` → `report.py` → `cli.py`（20–30分钟）

按一次调用顺序读：

1. `load_eval_cases`：一行一题；
2. `run_evaluation`：每题生成→构造`LLMTestCase`→规则指标→仅可回答跑原生裁判→异常隔离→每5条原子checkpoint→最终汇总；
3. `summarize_results`：均值只对有效分数/n求，缺失记None；MRR单独从details汇总；延迟只统计新生成；Token/缓存统计；
4. `retry_failed_native_metrics`与`recompute_custom_metrics_from_saved`：为什么只补失败裁判/只重算规则不重复花生成费用；
5. `gate.py`：绝对下限与相对回退公式，缺失即失败；
6. `report.py`：修复/回退/残余问题如何判定（`case_issues`把任何低于阈值的指标都列入）；
7. `cli.py`：同一函数既可终端调用也可被测试调用；退出码0通过/1门禁失败/2异常。

### 3.8 `tests/`整体（10分钟）

```powershell
& $py -m pytest -v --disable-warnings
```

不必背38个测试名，但要能分类：知识库/数据校验、检索、规则指标、生成解析与缓存、DeepSeek适配器修复、Mock端到端、门禁与报告。CI配置`.github/workflows/ci.yml`只跑离线套件，不放密钥。

**第3关通过标准**：你可以在纸上画出数据流，并在每个箭头旁写出对应文件和函数名。

---

## 第4关：做两个安全小实验，把知识变成手感

### 实验A：验证门禁真的会拦截（不改模型、不花钱）

先备份或确认git干净：

```powershell
git status --short
```

编辑`configs/gate.json`，临时把`absolute_min`里的`answer_relevancy`从`0.70`改成`0.95`。保存后运行：

```powershell
& $py -m rag_quality_studio.cli gate
Write-Output "gate exit=$LASTEXITCODE"
```

**应看到**：Answer Relevancy候选0.8934<0.95 → FAIL，`gate_passed=False`，`gate exit=1`。这证明门禁不是永远PASS。

然后恢复配置（不要把这个临时实验提交）：

```powershell
git restore -- configs/gate.json
& $py -m rag_quality_studio.cli gate | Select-Object -First 1
```

应恢复`gate_passed=True (9/9)`。如果你用的是PowerShell并接`Select-Object`，看输出即可；要单独检查退出码可用：
```powershell
& $py -m rag_quality_studio.cli gate > $null; Write-Output "exit=$LASTEXITCODE"
```

### 实验B：修改`report.py`一个小文案/颜色并重放报告

例如把`src/rag_quality_studio/report.py`里`RAG Quality Studio`标题的某处CSS颜色改一下。运行：

```powershell
& $py -m rag_quality_studio.cli report
```

应看到`report written ... gate_passed=True`，重新打开HTML看到变化。这一步**不调用模型**，只读保存JSON重渲染。完成后用`git restore -- src/rag_quality_studio/report.py`撤销。

### 可选实验C：为RAG-026写一条额外回归测试

在`tests/test_metrics.py`加一个测试：必需事实仅两组`[["12位","十二位"],["90天","九十天"]]`时，回答“VPN密码至少12位，每90天更换一次”应为满分；回答只说12位应为0.5。运行`pytest tests/test_metrics.py`。这个实验体会“发现标注问题→补测试防回归”。若不熟悉pytest可跳过，不勉强。

---

## 第5关：按面试素材练讲解（约45分钟）

打开`docs/resume-and-interview.md`并配`reports/report.html`。

### 5.1 三遍口述法

1. **读一遍**30秒/90秒参考稿，把不懂的句子标出来；不懂的不要背。
2. **合上稿讲两遍**，用手机录音，每遍计时。听自己是否讲了：场景、你的增量、真实结果、局限。
3. **只画图复述**：画知识库→检索→生成→规则+裁判→报告/门禁，在每一步写文件名，再讲给同学或AI听，让对方追问。

### 5.2 必须能脱口而出的数字

先背这组，别一开始背全部小数表：

- 数据：12篇制度、62个chunk、60题=48可回答+12不可回答；
- 版本：V1 vs V2，同`deepseek-flash`，两版各60/60、生成错误0；
- 工程：38个离线测试通过；四项原生裁判每项n=48、errors=0；门禁9/9通过；
- 变化：引用有效性0.8667→1.0000；拒答正确率0.9833→1.0000；证据召回0.9792→1.0000；事实覆盖0.9792→1.0000；Faithfulness0.9917→1.0000；ContextualRecall0.9792→1.0000；
- 必须主动说的不足：AnswerRelevancy0.9132→0.8934小幅回退；MRR/ContextualPrecision持平；合成小样本、单次运行、同模型自评、无置信区间/人工Kappa、Dockerfile未实测。

### 5.3 随机抽题自测

让同学/AI随机问以下问题，你限时回答：

1. 这个项目和纯功能测试的区别？
2. 哪些是DeepEval有的，哪些是你做的？
3. Recall@K和MRR公式、结果，为什么Recall升MRR没变？
4. 为什么候选引用得分高，是不是你设计规则偏心？规则具体怎么定义、局限是什么？
5. AnswerRelevancy为什么降？你怎么证明因果？
6. LLM当裁判有什么风险，如何缓解？
7. 什么是RAG？检索上下文、引用、拒答和幻觉如何关联？
8. 你遇到的两个异常/标注问题是什么？怎么保证没有改数据造假？
9. 缓存、重试、裁判缺失、成本如何工程化？
10. 如果再给一个月，优先做什么？为什么不是先加K8s/前端？

### 5.4 简历填写

可以参考`docs/resume-and-interview.md`第2或第3节，但先通读再按自己真实理解改词，不要整段复制自己都讲不出的术语。简历不要写“自研DeepEval内核”“准确率98%”“全面领先”“已上线生产”。

---

## 常见问题排查

| 情况 | 处理 |
|---|---|
| `& $py`报找不到exe | 确认`Set-Location`与`$py`已在本窗口设置；`Test-Path .\.venv\Scripts\python.exe`应为True |
| 中文输出乱码 | 执行`$env:PYTHONIOENCODING='utf-8'`，再重跑 |
| `git status`出现报告修改 | 运行`report`会更新生成时间，可`git restore reports`恢复；不是代码坏了 |
| 想验证真实API但key已失效 | 在本地编辑`.env`换新key；不要把key写进代码/聊天/commit |
| 担心再次花费 | `check-config`、`pytest`、`compare`、`gate`、`report`不调用模型；同prompt的`eval`通常命中缓存；只有在改变prompt/参数或缓存缺失才会新增API调用 |
| Dockerfile | 本机Docker守护进程当时未启动，未做容器实测；不用Docker也能完成全部验证 |
| 想继续加功能 | 先把5关完成并能讲清；随后优先补重复采样、人工标注一致性、单因子消融，而不是堆框架 |

## 最后：你应该留下的“作品集三件套”

1. GitHub仓库（`README.md`+代码+测试+报告，**不提交.env/.cache**）；
2. 打开就能看的`reports/report.html`或2–3分钟录屏；
3. 一页简历里的真实项目描述 + 自己能讲清30秒/90秒版本和追问。

完成这5关后，你才算真正“拥有”这个项目，而不只是电脑里有一堆文件。
