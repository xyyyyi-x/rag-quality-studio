# RAG Quality Studio v1.0 强化路线（已批准）

> 背景：v1.0-mvp已真实运行并可面试讲解，但作为竞争较强的通用AI测试开发实习主项目，仍存在六项短板：工程完整度、真实数据规模、Agent/AI深度、实验严谨性、公开证明、个人掌握度。用户选择每天全职7–8小时，目标12个全职工作日升级后开始首批正式投递，第13天为缓冲/首发反馈日。

## 1. 最终可投递标准

- **真实数据**：使用许可证清晰的公开真实数据（主Benchmark：MultiHop-RAG，ODC-BY），合成中文HR语料只保留为回归/演示夹具；规模与难度足以让简单基线不接近满分，并有冻结holdout。
- **AI深度**：除RAG外，新增企业服务Agent：多轮澄清、工具选择/参数、状态变化、任务完成、轨迹追踪、安全红队（越权/注入/误导上下文）。
- **工程平台**：FastAPI + 持久化数据库 + 异步任务/限流/重试/断点续跑/预算保护 + Web控制台，浏览器可创建任务、查看对比、点开Bad Case/Trace、编辑门禁阈值、导出。
- **实验可信**：预注册消融；确定性指标全量、语义裁判在分层子集重复/跨模型；报告均值、bootstrap 95%置信区间、配对差值；人工标注校准一致性（κ）；负结果保留。
- **公开证明**：公开GitHub、真实运行的CI、Docker实测（若本机Docker守护进程可启动）、免费在线Demo、3分钟视频、README/GIF/截图、Tag v2.0。
- **本人掌握**：每天3分钟无稿验收，最后白板设计+独立手改一个小功能；简历只写真实贡献，不冒称DeepEval为自研。

## 2. 12+1天计划

| 天 | 任务 | 交付/验收 |
|---:|---|---|
| D1 | 冻结v1；选定真实公开数据源；公开GitHub | v1.0-mvp标签；公开仓库敏感扫描通过；MultiHop-RAG许可证/哈希/字段盘点 |
| D2–D3 | 建真实Benchmark v2、分层采样、开发/测试隔离、协议/冒烟 | 2556条查询/609文档盘点；按四类型分层冻结；生成新ID，gold evidence/facts；检索基线不再满分 |
| D4–D5 | 企业服务Agent+工具DB+多轮+安全红队 | ≥50–80场景、真实Trace；工具/参数/越权/注入判分 |
| D6 | 异步评测引擎v2、限流预算、缓存、断点续跑、Agent/RAG双任务 | 并发运行；故障恢复；单测/集成测试；预算账本 |
| D7–D8 | FastAPI后端、SQLite/Postgres、任务/结果/轨迹/门禁API | Swagger可操作；DB持久化；接口测试全过 |
| D9–D10 | Web控制台：任务创建/状态、版本对比、Trace回放、BadCase筛选、门禁、导出 | 浏览器完整演示；视觉产品化；前后端联调 |
| D11 | 正式实验冻结：消融/重复或跨裁判/置信区间/人工一致性/安全 | 真实结果与不确定性；保留负结果；可复算 |
| D12 | Docker/CI/README/在线Demo/视频/简历V2/模拟面试 | 公开可访问证据；讲解验收通过；开始准备首批投递 |
| D13 | 缓冲+首批投递反馈 | 完成未收尾项；小批验证，不无限加功能 |

## 3. 每日7–8小时节奏

- 1h 当日学习/设计（先懂再改）
- 4–4.5h 实现（模块边界与验收先行）
- 1h 自己动手验收（运行/看DB、日志、测试；自己改一条测试或参数）
- 0.5–1h 结果记录/文档
- 0.5h 3分钟无稿讲授，讲不出当天补

## 4. 主Benchmark：MultiHop-RAG（真实公开数据）

- 论文：MultiHop-RAG: Benchmarking Retrieval-Augmented Generation for Multi-Hop Queries，COLM 2024，arXiv:2401.15391。
- 来源：HuggingFace数据集`yixuantt/MultiHopRAG`（通过hf-mirror.com取得），卡声明`license: odc-by`。GitHub代码仓库`yixuantt/MultiHop-RAG` README亦声明ODC-BY。
- 原始快照：`datasets/public/multihop_rag/`；保留原 DATASET_CARD.md 与 SHA256SUMS.txt。
- 盘点：queries=2556，corpus=609。
  - 问题类型：comparison_query 856、inference_query 816、temporal_query 583、null_query 301。
  - evidence_list长度：2篇1079条、3篇778条、4篇398条、0篇301条（null）。
  - 每条query含`query, answer, question_type, evidence_list`；evidence含title/author/url/source/category/published_at/fact。
  - corpus每条含`title, author, source, published_at, category, url, body`。
- 许可合规：ODC-BY要求署名/注明来源与许可；保留数据集卡、论文引用、下载URL与SHA256。原始新闻内容版权归各自出版者，仅用于非商业公开作品集评测研究；若后续商用须法务评估。不得删除上游署名或称数据自创。
- 使用计划：全量确定性检索指标可覆盖2556；生成与LLM裁判采用预先按四类分层的冻结子集（控制费用与时间）；任何调参只用dev split，最终报告用holdout。精确采样数量以D2可行性/成本预算确定后写入数据协议，不事后根据结果更换样本。

## 5. 禁止事项

- 不再加Spring全家桶、K8s、多租户、模型微调、多个评测框架叠加等低ROI内容。
- 不拿v1合成小样本结果去夸大通用效果；不编造指标或经历。
- 不在Git中提交.env/.cache/.venv或真实密钥；推送前强制执行敏感路径与值扫描。
- 不因追求完美无限延期：D12硬门禁，未完成项区分must-have/nice-to-have，负结果真实报告。

## 6. 当前基础设施恢复记录

- v1真实结果与`.cache`（855个API响应缓存文件）保留；公开仓库重建时曾因`--orphan`误带`.env`等开发文件，已立即删除误推仓库、从本地提交对象恢复缓存、清除本地坏对象并重建无父干净提交；新公开仓库只包含经过扫描的源码/文档/报告，共59个文件。
- 该事件再次说明此前对话中出现的DeepSeek密钥应立即在控制台轮换；本仓库任何时点均不应保存真实key。
- 2026-12-16：已执行`gh auth refresh -h github.com -s workflow`完成浏览器设备授权，GitHub CLI token现已包含`workflow` scope；离线CI已从暂存模板移回`.github/workflows/ci.yml`并启用GitHub Actions。该CI只验证无密钥离线套件，不代表真实API评测、Docker实测或v2最终交付已完成。

## 7. 2026-12-16 后续真实进度（仍非最终可投递）

- **持久化交互平台已实现并可本地运行**：`studio_store.py` SQLite任务/逐条检查点/预算账本/门禁版本；`studio_worker.py` 原子领取、租约心跳、过期回收、取消续跑；`multihop_e2e.py` 真实预算化调用；`webapp.py` 新增 `/studio` 与任务/门禁/导出API；真实Edge浏览器联调创建dev任务、查看Trace、保存门禁新版本成功。它是本地单机平台，**公网持久在线Demo仍未部署**，不能把GitHub Pages只读报告说成在线交互服务。
- **真实RAG端到端评测v1已跑完并保留失败**：冻结160条，真实`deepseek-flash`生成160次+同模型裁判58次=218次网络尝试，491,940 token，硬上限400次/2,000,000 token内完成。160条均收到响应，144条schema合法；16条因隐藏推理耗尽生成max_tokens=1200被截断。null正确拒答40/40；可答误拒答46/120；闭式Yes/No规则33/75；开放题同模型裁判23/45；groundedness仅在57条可评分子集为56/57，不能当作全量正确率。证据在`reports/v2/multihop_e2e_v1.json/.md`。
- **v1.1为经用户明确批准的flash-only输出预算修订版**：预注册在调用前提交；仅生成max_tokens 1200→2400、同模型裁判1600→3200，其余提示/检索/证据/样本/模型不变。真实使用233次网络尝试、535,390 token（flash生成160+flash裁判73），在400次/200万token内、0失败未知。schema合法144→158，截断16→2；null正确拒答40/40；可答误拒答46→45；闭式规则33→36/75；开放题同模型裁判23→29/45；总体答对56→65/120；groundedness可评分子集56/57→72/73（98.6%仅限73条可评，不是全量）。这是看到v1结果后的事后探索性单次复跑，不是独立confirmatory，两个预算同时改不能全归因生成，也不宣称显著；v1仍原样保留为主结果。证据`reports/v2/multihop_e2e_v1_1.json/.md`与[对比图](../docs/v2-e2e-v1-v1.1-comparison.png)。
- **可信度只部分补强**：v1/v1.1开放题与groundedness仍为同模型AI裁判，没有完成跨模型或独立人工κ；已新增**自包含离线网页盲评器**与Cohen κ评分工具，从v1 58条可评分子集按固定种子分层抽30条生成`runtime/human_calibration/rate_A.html`/`rate_B.html`（逐条点选、自动保存、导出CSV、无网络请求、不含AI标签），并保留CSV备选。真实Edge/Chromium验证点击、刷新恢复、30条导出全流程零JS错误；**待两位真人分别填写，κ尚未产生**。不伪造人工标签，不把AI当第二人。
- **Docker真实离线实测已完成**：用户手动启动Docker Desktop后，实际构建`rag-quality-studio:v2-offline-test`（约617MB，Linux容器），容器内`175 passed in 5.23s`、默认`check-config` exit0、offline True、API key NO、确认`.env`未入镜像。此前服务权限失败是事实，经用户启动后已解决；实测仅离线容器验证，不是真实API容器化或生产安全审计。详见[记录](v2-docker-verification.md)。
- **交付证据仍只到阶段性**：用户确认“视频无需录音，有字幕讲解即可”后，已产出3分10秒1080p H.264 30fps、**无音轨/无旁白**的[中文字幕讲解视频](rag-quality-studio-v2-subtitled-demo.mp4)与[逐句脚本](v2-demo-subtitle-script.md)，画面/字幕已更新v1.1真实对比、Docker通过175项离线测试及剩余边界；[截帧预览](v2-demo-subtitled-preview.png)。旧3分07秒合成旁白版及[v1阶段脚本](v2-demo-video-script.md)保留为历史初稿。字幕片不冒充本人出镜或人工验收已完成。公网持久交互托管暂缓；仍需两位真人各自完成网页盲评（κ未产生）、本人脱稿试讲与最终验收；最终简历定稿与`v2.0`标签仍未完成，不因v1.1有提升就冒称最终可投递。
