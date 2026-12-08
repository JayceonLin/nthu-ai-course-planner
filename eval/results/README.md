# 測試結果檔案

每個測試的報告（.md）、原始數據（.json／.jsonl）與執行紀錄（.log）。整理後的說明在 [`docs/testing.md`](../../docs/testing.md)。

| 檔案 | 內容 | 產生的程式 |
|---|---|---|
| `validation_20261201-0935.*` | 不需要模型的驗證：時間碼、檢查器 20 例、候選課、規定檢索、錯誤處理、匯出重播、prompt 快取、隱私 | `eval/validate.py` |
| `validation_20261201-1031.*`、`validate_rag.log` | 規定檢索：關鍵字 vs 關鍵字＋bge-m3 向量 | `eval/validate.py --only rag --vectors` |
| `agent_tests_20261201-0946.*` | 各 Agent 行為第一輪（需求轉條件、對話工具、規定分析、審查） | `eval/agent_tests.py` |
| `agent_tests_20261201-1000.*`、`-1002.*`、`agent_tests2/3.log` | 修正後重測（需求轉條件、對話工具、審查） | `eval/agent_tests.py --only …` |
| `transcript_tests_*.md`、`transcript_tests*.log` | 成績單讀圖（合成樣本）：35B、放大欄位圖後、9B | `eval/transcript_tests.py` |
| `bench_35B-cpumoe99_*.json` | 11/30 第一次 bench | `scripts/bench_llm.py` |
| `bench_tune-*.json` | 9 種伺服器參數的速度 | `scripts/tune_server.py speed` |
| `bench_repeat1–3_*.json` | 最佳設定（ubatch 2048）重複 3 次完整 bench | `scripts/tune_server.py repeat` |
| `bench_small-9B_*.json`、`small_V2_R1.*` | 備援小模型 Qwen3.5-9B | `scripts/tune_server.py small` |
| `budget_<預算>_R1.*` | 推理預算 0／1024／2048／4096／不限，各跑一次 V2 | `scripts/tune_server.py budget` |
| `server_tuning_20261201-1038.md`、`tune_server.log`、`tune_all.log` | 伺服器調校的彙整報告與執行紀錄 | `scripts/tune_server.py all` |
| `ablation_20261201-1146.*` | **消融實驗** V1／V2／V3 × P1–P6 × 3 次 | `eval/run_ablation.py` |
| `ablation_20261201-1146_repair.*` | 關掉換課建議（V2N）、修正不推理（V2T），各 1 次 | 同上 |
| `ablation_20261201-p6fix.*` | 互斥指定課修正後，P6 重跑 V1／V2／V3 × 3 次 | 同上 |
| `ablation_20261201-repairthink.*` | 修正輪推理開／關：V2、V2T、V3、V3T × P1–P6＋R1 × 2 次 | 同上 |
| `ablation_20261202-adaptive.*` | 再加折衷（V2A、V3A），P5 六種設定都補到 5 次；含上一份的 56 次，共 102 次 | 同上 |
| `*_reasons.csv` | 每個方案每門課的選課理由，給人工評分（理由正確 1/0、方案 1–5 分） | 同上 |
| `runs/` | 單次執行的完整紀錄（訊息、各節點、方案），可在介面重播 | `scripts/run_v2.py`、`run_v3.py` |

JSONL 每一行是一次執行：人物、版本、第幾次、是否通過、第一次／最終違規、排課次數、各節點秒數、生成 tokens、
審查建議數、是否改回上一版、理由錯誤數（程式抓）、推理順序、最終方案（後兩個欄位只有 12/1 晚上之後的紀錄才有）。
