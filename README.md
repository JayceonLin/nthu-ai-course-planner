# AI 排課助理（清大工工系）

生成式 AI 課程期末專題。在自己電腦上執行的多 Agent 排課系統：輸入成績單和下學期的需求，
排出三個不衝堂、符合學分與畢業缺口的課表方案，附上選課理由，並可以用對話調整。

## 系統怎麼運作

```mermaid
flowchart TD
    A["成績單＋需求（自然語言）"] --> B["分析缺口、篩選候選課（程式）"]
    B --> C["學生確認條件"]
    C --> D["規定分析 Agent（教務章則 RAG）"]
    D --> E["排課 Agent：方案 A／B／C"]
    E --> F{"程式檢查"}
    F -->|"違規：退回＋換課建議"| E
    F -->|"通過"| G{"審查 Agent"}
    G -->|"重要問題：退回"| E
    G -->|"沒問題"| H["三個方案＋理由<br/>對話調整、匯出行事曆"]
```

- 模型：Qwen3.6-35B-A3B（llama.cpp，本機 8 GB 顯卡），流程用 LangGraph 串起來。
- 衝堂、先修、學分、畢業缺口都由程式計算與檢查；模型負責理解需求、排課、寫理由、審查。
- 成績單只在記憶體處理，學號不會送進模型。

詳細架構與流程圖：[docs/architecture.md](docs/architecture.md)

## 快速開始（Windows）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File scripts\start_server.ps1   # 啟動模型（第一次會下載約 21 GB），視窗保持開著
.\.venv\Scripts\streamlit.exe run app.py                            # 另開視窗啟動介面
```

需要先把 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) 解壓到專案旁邊的 `llama.cpp\` 資料夾。
完整說明（命令列、設定、重建資料）：[docs/usage.md](docs/usage.md)

## 專案內容

| 路徑 | 內容 |
|---|---|
| `app.py` | Streamlit 介面 |
| `planner/` | 系統本體：LangGraph 流程、4 個 Agent、程式工具（成績單、缺口、候選課、檢查器、規定檢索） |
| `scripts/` | 啟動模型、匯入資料、建索引、命令列執行、速度測試與伺服器調校 |
| `data/` | 清大開課資料、工工系科目表、教務章則彙輯（原始檔與建好的資料庫、檢索索引） |
| `eval/` | 測試人物、成績單合成樣本、驗證與消融實驗腳本、[測試清單](eval/最終測試清單.md) |
| `eval/results/` | 所有測試與實驗的報告和原始數據（[檔案說明](eval/results/README.md)） |
| `tests/` | 277 個單元測試與介面測試（不需要模型） |
| `docs/` | [架構](docs/architecture.md)、[測試與驗證](docs/testing.md)、[安裝與使用](docs/usage.md) |

## 測試結果

消融實驗（6 個測試人物 × 3 次）：純 LLM 通過 11%，加上程式檢查 100%，完整系統 94%。
各 Agent 測試、成績單讀圖、速度調校與所有實驗的過程和數據：[docs/testing.md](docs/testing.md)
