# 原始資料

原始檔放這裡，`scripts/` 底下的匯入程式從這裡讀。個人成績單不要放這裡。

## courses/：開課資料（清大教務處課務組）

來源頁面：課務組「課程資料 JSON 格式下載」<https://curricul.site.nthu.edu.tw/p/406-1208-111356,r7883.php?Lang=zh-tw>

| 檔案 | 內容 | 下載網址 |
|---|---|---|
| open_course_data_latest.json | 當學期（11/30 下載時為 115 上），每天更新 | https://www.ccxp.nthu.edu.tw/ccxp/INQUIRE/JH/OPENDATA/open_course_data.json |
| 11410_course_data.xlsx | 114 上 | https://curricul.site.nthu.edu.tw/var/file/208/1208/img/1350/11410_course_data_fin.xlsx |
| 111-113_all_courses.xlsx | 111 上 ～ 113 下 | https://curricul.site.nthu.edu.tw/var/file/208/1208/img/1657/111all-113all_courses_redo.xlsx |
| 11120-11220.json | 111 下 ～ 112 下 | https://curricul.site.nthu.edu.tw/var/file/208/1208/img/474/11120-11220JSON.json |

114 下的課表網路上已經換成 115 上，抓不到，所以 115 下（11520）先用 113 下暫代：

```powershell
.\.venv\Scripts\python.exe scripts\import_courses.py --proxy 11520=11320
```

**115 下課表公布後**（課務組 JSON 會換成新學期），重新下載 `open_course_data_latest.json`，
不加 `--proxy` 再跑一次 `import_courses.py`，暫代資料就會被真的課表取代。

## requirements/：工工系必修科目表

| 檔案 | 來源 |
|---|---|
| IEEM110.pdf、IEEM111.pdf、IEEM112.pdf | 工工系網站 https://ieem.site.nthu.edu.tw/var/file/310/1310/img/4429/… |
| 113、114 學年度 | 收在 rules/ 的教務章則彙輯附錄（113 第 166 頁、114 第 177 頁） |

人工整理成 `data/requirements/IEEM-BS.json`（111–114 學年度內容相同），再用 `scripts/import_requirements.py` 匯入。

## rules/：修課規定文字

教務處「教務章則彙輯」112、113、114 學年度版（含學則、各系科目表附錄），第 3 週建規定檢索索引用。
學分上下限出自學則第十二條：學士班一到三年級每學期 16–25 學分，第四學年（含延長修業）9–25 學分。
