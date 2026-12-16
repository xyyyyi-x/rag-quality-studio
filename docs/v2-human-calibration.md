# v1 人工校准工具与流程（用户已明确决定跳过；κ未产生）

> **最终决定（2026-12-16）：用户选择跳过独立人工κ。** 原因是英文材料阅读负担大，且用户不希望用另一个AI模型冒充真人。因此不再要求用户/朋友填写30条，真实评分表保持空白、κ永远不在此次结果中报告；以下只记录已备好的工具与操作方法，供未来可选使用。现有v1/v1.1所有指标仍清楚标明为同模型AI裁判，不冒称人工金标。

## 目的

v1的开放题与groundedness目前只有同模型`deepseek-flash`AI裁判，不是独立人工金标，也不算人工双录κ。为补这个可信度缺口，提供可实际执行的**离线网页盲评器**（比填Excel方便）与κ工具。**AI不代替人填写；未收回两份独立评分前不得声称κ已产生。**

## 已经准备好的材料

来源：`reports/v2/multihop_e2e_v1.json` 中可答、schema合法、未拒答的58条（比较25、推理21、时间12）。固定种子`rqs-human-v1`，按题型分层、确定性哈希顺序抽30条；清单在`runtime/human_calibration/manifest.json`（本机忽略目录）。

### 推荐：单个离线HTML，逐条点选

- 你本人：[rate_A.html](<D:\重新出发\rag-quality-studio\runtime\human_calibration\rate_A.html>)
- 朋友/第二位评分者：[rate_B.html](<D:\重新出发\rag-quality-studio\runtime\human_calibration\rate_B.html>)
- 双击用Edge/Chrome打开即可。每个文件**完全自包含、不发网络请求、不含AI裁判结论/理由/标签**；页面只显示问题、金标短答案、候选最终答案、候选claims与模型当时可见的证据。
- 每次只显示1条，下面直接点两组按钮：
  1. 最终答案对吗：`正确` / `错误` / `不确定`；
  2. claims都有证据支持吗：`全部有支持` / `有过度推断或无支持` / `不确定`。
  3. 备注可选。填完点“下一条”；浏览器本机自动保存，关闭再开可继续；顶部进度条/下拉框可跳转。
- 30条全部填完后点绿色“导出我的评分表 CSV”，浏览器会下载类似 `rater_A_ratings.csv` / `rater_B_ratings.csv`。把两个下载文件发回给项目负责人即可，不需要手工整理格式。
- 真Edge/Chromium无头浏览器已实测：首条点击→进度1/30→刷新后自动恢复→完成30条→导出CSV，零JS错误；真实runtime的空白评分表未被测试数据污染。截图见[盲评网页](v2-human-rater-ui.png)。

### 备选：Excel/WPS填CSV

`runtime/human_calibration/rater_A.csv`、`rater_B.csv` 留作备选；只填后三列，保存为CSV UTF-8即可。网页版不需要装软件，更适合大多数人。

## 收回后如何算κ（离线、不调用模型）

（仅当未来真的由两位真人填写后才需要）推荐导出的文件名若为 `rater_A_ratings.csv`、`rater_B_ratings.csv`，运行：

```powershell
.\.venv\Scripts\python.exe -m rag_quality_studio.cli calibration-score `
  --a runtime\human_calibration\rater_A_ratings.csv `
  --b runtime\human_calibration\rater_B_ratings.csv `
  --manifest runtime\human_calibration\manifest.json `
  --out runtime\human_calibration\kappa_result.json
```

备选Excel表则把`--a/--b`换成`rater_A.csv/rater_B.csv`。工具报告两项二元评分的有效配对数、一致率、期望一致率、Cohen κ、不确定/缺失清单；不确定/空白剔除并报告覆盖，不强迫猜。小样本30条仅作工程校准，不能称大样本人工金标。**最终状态：用户决定跳过；真实评分表保持空白，κ未产生且不报告。**
