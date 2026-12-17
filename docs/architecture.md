# 系統架構

本地端的多 Agent 排課系統：四個 LLM Agent 負責需要語意判斷的事，確定性的規則（衝堂、先修、學分、缺口）全部交給程式。
模型是在自己電腦上跑的 Qwen3.6-35B-A3B（llama.cpp `llama-server`，OpenAI 相容 API），流程用 LangGraph 串起來。

- [1. 系統總覽](#1-系統總覽)
- [2. 排課流程（LangGraph）](#2-排課流程langgraph)
- [3. 排課與修正迴圈](#3-排課與修正迴圈)
- [4. 成績單解析](#4-成績單解析)
- [5. 對話協調與重排](#5-對話協調與重排)
- [6. 各 Agent 與程式元件](#6-各-agent-與程式元件)
- [7. 資料](#7-資料)
- [8. 程式模組對照](#8-程式模組對照)
- [9. 設計原則](#9-設計原則)

## 1. 系統總覽

```mermaid
flowchart LR
    U(["學生"]) <--> UI["Streamlit 介面<br/>app.py"]
    UI -->|"需求文字、提問"| CO["對話協調 Agent"]
    CO -->|"條件／改條件重排"| G["LangGraph 排課流程<br/>規定分析 → 排課 → 程式檢查 → 審查<br/>（見第 2 節）"]
    UI -->|"成績單<br/>（只在記憶體）"| G
    G -->|"三個方案、理由、<br/>規定、審查意見"| UI
    UI --> OUT["CSV／.ics 行事曆<br/>JSON 存檔（可重播）"]

    subgraph LOCAL["本機"]
        LLM[("llama-server<br/>Qwen3.6-35B-A3B")]
        DB[("courses.db<br/>開課資料、科目表")]
        IDX[("rules_index<br/>教務章則索引")]
    end

    CO -.-> LLM
    G -.-> LLM
    G -.-> DB
    G -.-> IDX
```

三欄介面：左邊輸入學生資料與需求，中間確認條件與看課表，右邊顯示流程進度；排好後右邊最上面是對話框，
對話紀錄在固定高度的框裡上下捲動，可以直接對話調整。
存成 JSON 的結果可以在模型沒開的時候直接重播（demo 用）。

## 2. 排課流程（LangGraph）

8 個節點、2 個迴圈。狀態用 `InMemorySaver` 保存，確認步驟用 `interrupt` 暫停等學生回答。

```mermaid
flowchart TD
    S(["開始"]) --> intake["intake 讀取資料<br/>成績單解析或測試人物"]
    intake --> analyze["analyze 分析<br/>學分上下限、畢業缺口、候選課（程式）"]
    analyze --> confirm{"confirm 學生確認<br/>（interrupt）"}
    confirm -->|"改了年級、採計區塊、<br/>修課中、抵免"| analyze
    confirm -->|"確認"| rules["rules 規定分析 Agent<br/>檢索教務章則、附出處"]
    rules --> schedule["schedule 排課 Agent<br/>產出方案 A／B／C"]
    schedule --> check{"check 程式檢查器"}
    check -->|"有違規且還有輪數<br/>（附違規說明＋換課建議）"| schedule
    check -->|"通過"| review{"review 審查 Agent"}
    check -->|"輪數用完"| finalize
    review -->|"有 high 問題且還有輪數"| schedule
    review -->|"沒有 high 問題"| finalize["finalize 整理結果<br/>審查後改壞就改回上一版"]
    finalize --> E(["三個方案＋理由＋規定＋審查意見"])

    intake -.->|"錯誤"| finalize
    analyze -.->|"錯誤"| finalize
    schedule -.->|"模型失敗"| finalize
```

- 修正輪數上限 `graph.max_rounds: 3`（檢查與審查共用），所以最多排 4 次。
- 審查不能推翻程式檢查：依審查意見改完反而沒通過檢查時，`finalize` 改回最後一個通過檢查的版本（`fell_back`）。
- 對話裡「改條件後重排」會帶 `skip_confirm`，並沿用上一次的規定分析，直接從排課開始。
- 消融實驗用同一份程式切換開關：`enable_check`（關 = V1 純 LLM）、`enable_review`（關 = V2）、`enable_rules`。

## 3. 排課與修正迴圈

修正時沿用前面的對話（前綴不變），llama-server 的 prompt 快取只需要讀新加的回饋。

```mermaid
sequenceDiagram
    participant G as LangGraph
    participant S as 排課 Agent（推理開）
    participant C as 程式檢查器
    participant H as 換課建議（程式）
    participant R as 審查 Agent（推理開）

    G->>S: 學生條件＋缺口＋候選課表＋相關規定
    S-->>G: 方案 A／B／C（JSON schema 限制格式與長度）
    G->>C: 檢查 9 種規則
    alt 有違規
        C-->>H: 違規的課
        H-->>G: 同一缺口、不衝堂的替代課
        G->>S: 違規說明＋換課建議（修正輪）
        S-->>G: 修正後的方案
        G->>C: 再檢查
    end
    C-->>G: 通過
    G->>R: 方案＋程式提示（理由的時段／類別、上課日、必修有沒有排、偏好主題）
    R-->>G: 問題清單（preference／workload／rule／reason × high／low）
    opt 有 high 問題且還有輪數
        G->>S: 審查意見（修正輪）
    end
```

程式檢查器的規則：

| 代碼 | 檢查內容 |
|---|---|
| UNKNOWN_COURSE | 科號不在本學期開課資料或候選清單中 |
| TIME_CONFLICT | 同一方案內兩門課時段重疊 |
| DUPLICATE_SUBJECT | 同一科目（或可互相抵免）放了兩個班別，或科號重複 |
| ALREADY_PASSED | 已修過並及格（含可抵免的舊課） |
| PREREQ_MISSING | 先修科目還沒及格 |
| CREDIT_OVER／CREDIT_UNDER | 超過上限或低於下限（學校規定與學生設定取較嚴者） |
| HARD_CONSTRAINT | 違反學生的硬性限制 |
| PLANS_TOO_SIMILAR | 兩個方案科目重複率超過 0.8 |

## 4. 成績單解析

```mermaid
flowchart TD
    UP["上傳成績單<br/>PDF 或圖片"] --> TL{"PDF 有可靠的文字層？"}
    TL -->|"有"| TXT["直接讀文字<br/>（文字層路徑）"]
    TL -->|"沒有（掃描檔）／圖片"| CUT{"切圖"}
    CUT -->|"PDF：表頭下方起切左右欄"| VLM
    CUT -->|"圖片：左右欄整欄切"| VLM
    VLM["模型看圖<br/>表頭一次＋每欄一次"] --> FIX["程式校正<br/>接續段的課搬回正確學期（實得學分對得上才搬）"]
    FIX --> MERGE["合併各頁"]
    TXT --> RES
    MERGE --> RES["用開課資料修正科號（課名相似度）<br/>每學期實得學分核對"]
    RES --> PROF["修課紀錄 StudentProfile<br/>休學自動調整年級、抵免學分待學生確認"]
    PROF --> CONF["確認步驟顯示，讓學生修正"]
```

成績單內容只在記憶體處理，不寫進檔案或資料庫；學號只在程式裡用來找適用的科目表（前三碼＝學年度），不會送進模型。

## 5. 對話協調與重排

```mermaid
flowchart LR
    T["學生的話<br/>「週五要打工、早八起不來、想修 AI」"] --> P["對話協調 Agent<br/>（推理關）"]
    P --> N["Need 結構<br/>星期只能是 一～日"]
    N --> V["程式用原話核對<br/>星期、上午／下午以原話為準"]
    V --> C["條件 Constraint<br/>硬性／軟性"]

    Q["排完之後的提問"] --> CHAT["對話協調 Agent＋工具"]
    CHAT --> T1["explain_course<br/>這門課是什麼、何時上"]
    CHAT --> T2["compare_plans<br/>比較兩個方案"]
    CHAT --> T3["find_alternatives<br/>沒抽到可以換什麼"]
    CHAT --> T4["update_constraints＋replan<br/>改條件後重排"]
    T4 --> RE["重新跑排課流程<br/>跳過確認、沿用規定分析"]
```

需要推理的事（時間碼是星期幾、哪天哪個時段有課、替代課衝不衝堂）都由程式先算好，放在提示或工具結果裡，
對話協調 Agent 只負責轉換與轉述，所以可以關掉推理、每句 1–10 秒。

## 6. 各 Agent 與程式元件

| 元件 | 種類 | 推理 | 輸入 | 輸出 |
|---|---|---|---|---|
| 對話協調 Agent | LLM | 關 | 學生的話、目前的方案 | 條件；對話回答與工具呼叫 |
| 規定分析 Agent | LLM＋RAG | 關 | 學生處境、檢索到的條文 | 相關規定（只能用條文編號引用，對不上的丟掉） |
| 排課 Agent | LLM | 開（預算 4096） | 條件、缺口、候選課表、規定 | 方案 A／B／C、每門課的理由、取捨說明 |
| 審查 Agent | LLM | 開 | 通過檢查的方案、程式提示 | 問題清單（high 會退回重排） |
| 成績單解析 | 程式＋VLM | 關 | PDF／圖片 | 修課紀錄 |
| 缺口計算 | 程式 | — | 科目表、修課紀錄 | 各區塊還差幾學分、哪些必修 |
| 候選課篩選 | 程式 | — | 本學期開課、缺口、條件 | 約 50–60 門候選課（違反硬性條件的先排除） |
| 程式檢查器 | 程式 | — | 三個方案 | 違規清單＋換課建議 |

模型設定都在 `config.yaml`（`agents.*`），例如 `scheduler.repair_thinking` 控制修正輪要不要推理
（`true`／`false`／`"after_first"`，測試結果見 [testing.md](testing.md#c-各-agent-行為)）。

## 7. 資料

| 資料 | 位置 | 說明 |
|---|---|---|
| 清大開課資料 | `data/raw/courses/` → `data/courses.db` | 111 上～115 上，約 2.4 萬門；115 下還沒公布，先用 113 下代替 |
| 工工系科目表 | `data/raw/requirements/*.pdf` → `data/requirements/IEEM-BS.json` | 111–114 學年度，人工整理成 JSON |
| 教務章則彙輯 | `data/raw/rules/*.pdf` → `data/rules_index/` | 切成「一條一段」274 段，BM25 關鍵字檢索（可加 bge-m3 向量） |
| 示範資料 | `data/demo.db`（`planner/demo.py` 產生） | 虛構課表，給測試人物 P1–P6 用 |
| 測試人物 | `eval/personas/` | P1–P6 示範情境、R1 真實課號（修課紀錄虛構） |

資料庫表格：`courses`、`course_slots`、`prerequisites`、`programs`、`requirement_groups`、`group_courses`、
`equivalences`（新舊課名雙向抵免）、`substitutions`（Ａ版可代替Ｂ版，單向）、`repeatable_subjects`。

## 8. 程式模組對照

```
app.py                     Streamlit 三欄介面
planner/
├─ graph.py                LangGraph 流程（8 個節點、確認、修正迴圈、改回上一版）
├─ pipeline.py             V1／V2 的排課→檢查迴圈（命令列與消融實驗用）
├─ llm.py                  llama-server 呼叫（JSON schema、推理開關、重試、逾時、tokens 與快取統計）
├─ models.py               Pydantic 資料格式（條件、方案、修課紀錄、缺口…）
├─ db.py、nthu_import.py   資料庫與清大開課資料匯入
├─ timecode.py             上課時間碼解析（M1M2、R5R6R7、a–c 節…）
├─ equiv.py、prereq.py     抵免與先修判斷
├─ agents/                 coordinator（對話協調）、rules_analyst（規定分析）、scheduler（排課）、reviewer（審查）
├─ tools/                  transcript（成績單）、gap（缺口）、candidates（候選課）、checker（檢查器）、
│                          repair（換課建議）、rules_rag（規定檢索）、plan_tools（對話查詢工具）
├─ ui/                     課表格子、CSV／.ics 匯出、介面標籤
└─ prompts/                排課、審查、規定分析的系統提示
scripts/                   啟動模型、匯入資料、建索引、命令列執行、速度測試、伺服器參數調校
eval/                      驗證與實驗腳本、測試人物、成績單合成樣本、結果（見 testing.md）
tests/                     單元測試與介面測試（279 個，不需要模型）
```

## 9. 設計原則

1. **確定性的事交給程式**：衝堂、先修、學分、重複、缺口、時間碼都由程式計算或檢查，模型只做需要語意判斷的部分。
   消融實驗裡純 LLM（V1）只有 11% 通過，加上程式檢查（V2）後 100%。
2. **模型只能從程式給的範圍裡選**：排課只能用候選課表裡的課，規定分析只能引用檢索到的條文編號，對話回答要從工具查。
3. **審查不能推翻檢查**：審查改壞了就改回上一版通過檢查的方案。
4. **做不到的事要說清楚**：互相衝堂的指定課自動改成「盡量修」並說明；修正輪數用完還有違規，就在結果頁標出來。
5. **隱私**：全部在本機執行；成績單只在記憶體；學號不進模型。
