# v1 人工校准盲评流程（待两位真人独立完成）

## 目的

v1 的开放题与 groundedness 目前只有同模型 `deepseek-flash` AI 裁判，不是独立人工金标，也不算人工双录 κ。为补这个可信度缺口，提供可实际执行的双人盲评工具；**AI 不代替人填写标签，未收回两份独立评分前不得声称 κ 已产生。**

## 已经准备好的盲评材料

- 来源：`reports/v2/multihop_e2e_v1.json` 中可答、schema 合法、未拒答的 **58条**（比较25、推理21、时间12）。
- 固定种子 `rqs-human-v1`，按题型分层、确定性哈希顺序抽取 **30条**；抽样清单在 `runtime/human_calibration/manifest.json`（本地忽略目录，不进Git）。
- `runtime/human_calibration/rater_A.csv` 与 `rater_B.csv`：两位评分者各自独立打开自己的一份，只包含问题、金标短答案、候选最终答案、候选claims与本次候选证据。**不包含主AI裁判的结论/理由/任何AI标签**。
- 每人只填两列：`rating_answer_correct`（correct / incorrect / uncertain）；`rating_claims_grounded`（all_supported / some_unsupported / uncertain）。空白或 uncertain 在计算时剔除并报告覆盖，不强迫猜。

## 操作

1. 你本人与另一位同学/朋友分别填写 A、B 两份，各自保存为 UTF-8 CSV；填写时不要互看、不看AI裁判输出、不运行会显示AI裁判理由的页面。
2. 收回两份后运行（离线、不调用模型、不花钱）：
   ```powershell
   .\.venv\Scripts\python.exe -m rag_quality_studio.cli calibration-score `
     --a runtime\human_calibration\rater_A.csv `
     --b runtime\human_calibration\rater_B.csv `
     --manifest runtime\human_calibration\manifest.json `
     --out runtime\human_calibration\kappa_result.json
   ```
3. 工具报告两个二元问题的有效配对数、一致率、期望一致率、Cohen κ、不确定/缺失清单。随后再把κ与覆盖情况如实写入实验记录；小样本30条只作工程校准，不能称大样本人工金标。

如需重新生成盲评表（原表空白时）：`python -m rag_quality_studio.cli calibration-export --source reports/v2/multihop_e2e_v1.json --out-dir runtime/human_calibration --size 30 --seed rqs-human-v1`。导出与评分算法均有离线单测。当前状态：**材料已准备，两份人工评分尚未填写，κ未产生。**
