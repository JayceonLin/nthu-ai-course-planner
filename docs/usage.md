# 安裝與使用說明

README 只寫最短的啟動步驟，這裡是完整的說明。指令都在專案資料夾執行（Windows PowerShell）。

- [1. 環境](#1-環境)
- [2. 模型服務（llama-server）](#2-模型服務llama-server)
- [3. 資料](#3-資料)
- [4. 介面](#4-介面)
- [5. 命令列](#5-命令列)
- [6. 設定檔](#6-設定檔)
- [7. 測試與實驗](#7-測試與實驗)

## 1. 環境

Python 3.12（3.14 對 PyTorch 等套件的支援還不完整）：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest          # 279 個單元測試，不需要模型
```

若 `Activate.ps1` 被執行原則擋下，先執行一次 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。
`sentence-transformers`（向量檢索）是選用的，沒裝也能跑。

## 2. 模型服務（llama-server）

啟動腳本會自動找專案旁邊的 `llama.cpp` 和 `models` 資料夾：

```
<上層資料夾>\
├─ course-planner\   這個專案
├─ llama.cpp\        llama-server.exe 與 CUDA DLL（測試用 b12859，CUDA 13.5）
└─ models\           模型下載位置（第一次啟動時自動下載，約 21 GB）
```

1. 到 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 下載 `llama-<版本>-bin-win-cuda-13.x-x64.zip`
   和 `cudart-llama-bin-win-cuda-13.x-x64.zip`，解壓到 `llama.cpp\`。
2. 開一個 PowerShell 視窗啟動模型，看到 `server is listening` 就完成，這個視窗保持開著：

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\start_server.ps1
   ```

   預設：Qwen3.6-35B-A3B Q4_K_M＋視覺投影檔、32k context、MoE 專家全放 CPU（`-CpuMoe 99`）、`-UBatch 2048`、推理預算 4096。
   加 `-DryRun` 只顯示會執行的指令。8 GB 顯卡約用 6.5 GB。
3. 測速度與功能（約 10–20 分鐘，結果在 `eval/results/bench_*.json`）：

   ```powershell
   .\.venv\Scripts\python.exe scripts\bench_llm.py --label test
   ```

其他參數：`-UBatch 0`（llama.cpp 原本的 512）、`-NoVision`（不載入視覺，省 0.85 GB，但不能讀成績單圖片）、
`-ReasoningBudget:<n>`、`-Model <gguf> -MmProj <gguf>`（用本機模型檔）。各參數的實測比較見 [testing.md](testing.md#d-模型服務與速度)。

35B 跑不動時可以改用 Qwen3.5-9B（較快但讀截圖較差、VRAM 用到 7.8 GB）：

```powershell
.\.venv\Scripts\python.exe scripts\download_extras.py small
powershell -ExecutionPolicy Bypass -File scripts\start_server.ps1 -Model ..\models\Qwen3.5-9B\Qwen3.5-9B-Q4_K_M.gguf `
    -MmProj ..\models\Qwen3.5-9B\mmproj-F16.gguf -CpuMoe 0
```

## 3. 資料

repo 已經附上建好的 `data/courses.db`、`data/demo.db` 和 `data/rules_index/`，可以直接用。要重建：

```powershell
.\.venv\Scripts\python.exe scripts\import_courses.py --proxy 11520=11320   # 清大開課資料（111 上～115 上；115 下先用 113 下代替）
.\.venv\Scripts\python.exe scripts\import_requirements.py                  # 工工系科目表（111–114 學年度）
.\.venv\Scripts\python.exe scripts\build_rule_index.py --no-vectors        # 教務章則檢索索引（幾秒）；拿掉 --no-vectors 會加 bge-m3 向量
```

資料來源與 115 下課表公布後怎麼更新，見 [`data/raw/README.md`](../data/raw/README.md)。

- **適用哪一屆科目表**：學號前三碼＝學年度（例如 112034501 → 112 學年度科目表）。學號只在程式裡用，不會送進模型。
  轉學生年級和學號對不上時，可以在確認步驟改年級（學分上下限依年級）。
- **重疊採計**：同一門課能算在兩個區塊時（例如經濟學原理一＝系定必修，也是核心通識），學分只算一邊，在確認步驟讓學生選。
- **Ａ版代替Ｂ版（單向）**：科目表要求Ｂ版（例如微積分Ｂ一）時修Ａ版可以，反過來不行；新舊課名的雙向抵免另外記錄。

## 4. 介面

模型要先開著：

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

1. **學生資料**：上傳成績單（PDF 或圖片），或選測試人物；用自己的話寫需求，對話協調 Agent 會轉成條件。
2. **需求確認**：刪改條件、切換「一定／盡量」、確認年級、重疊的課算哪區、這學期修課中的課、抵免的必修。
3. **排課結果**：三個方案的課表、理由、審查建議、相關規定。右邊可以問助理（比較方案、沒抽到換什麼、改條件後重排）。
   可以下載 CSV、匯出 .ics 行事曆、把結果存成 JSON（模型沒開時可以載入重播）。

成績單只在記憶體處理，不會存檔。

## 5. 命令列

```powershell
.\.venv\Scripts\python.exe scripts\run_v2.py --persona P2                              # V2：排課 → 檢查 → 退回修正（示範資料）
.\.venv\Scripts\python.exe scripts\run_v2.py --persona P2 --no-check                   # V1：只排一次
.\.venv\Scripts\python.exe scripts\run_v3.py --persona R1 --db data\courses.db          # V3 完整流程（真實資料）
.\.venv\Scripts\python.exe scripts\run_v3.py --transcript 成績單.pdf --db data\courses.db   # 用真的成績單（預設不存紀錄）
.\.venv\Scripts\python.exe scripts\try_coordinator.py                                  # 只試對話協調 Agent（幾十秒）
```

沒加 `--db` 時用示範資料（`data/demo.db`）。每次執行的完整紀錄存在 `eval/results/runs/`。

## 6. 設定檔

`config.yaml` 重要的設定：

| 設定 | 預設 | 說明 |
|---|---|---|
| `target_semester` | `11520` | 要排的學期（115 學年度第 2 學期） |
| `llm.base_url`、`llm.timeout` | `http://127.0.0.1:8080/v1`、600 秒 | 模型服務位址與逾時 |
| `agents.scheduler.thinking` | `true` | 排課是否推理 |
| `agents.scheduler.repair_thinking` | `true` | 修正輪是否推理：`true`／`false`／`"after_first"` |
| `graph.max_rounds` | 3 | 修正輪數上限（檢查與審查共用） |
| `graph.enable_check／enable_review／enable_rules` | 全部 `true` | 消融實驗用的開關 |
| `checker.suggest_replacements` | `true` | 退回時附程式算好的換課建議 |
| `checker.credit_limits` | 一到三年級 16–25、四年級起 9–25 | 學則第十二條 |
| `calendar.first_monday` | `2027-02-22`（暫定） | 匯出 .ics 用的開學週星期一 |

## 7. 測試與實驗

見 [testing.md](testing.md#怎麼重現)。消融實驗的版本代號：

| 代號 | 內容 |
|---|---|
| V1 | 純 LLM，只排一次 |
| V2 | ＋程式檢查與退回修正 |
| V3 | ＋規定分析與審查（完整系統） |
| V3R | V3 拿掉規定分析 |
| V3P | V3 換審查模型（`agents.reviewer.base_url` 指到第二個伺服器） |
| V2N | V2 拿掉換課建議 |
| V2T／V3T | 修正輪不推理 |
| V2A／V3A | 第一次修正不推理、之後才推理 |
