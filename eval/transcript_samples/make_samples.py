"""產生虛構的清大成績表圖片（給 VLM 讀圖測試用，需要 playwright 與 Chrome）：乾淨整頁、手機翻拍、局部截圖，並輸出正確答案 truth.json。學號、姓名、成績全部是虛構的。"""
import asyncio, json, random
from pathlib import Path
from PIL import Image, ImageFilter, ImageDraw, ImageEnhance

OUT = Path(__file__).resolve().parent
random.seed(7)
# 虛構學生：113 入學、轉學生？不是；有一學期休學、一筆抵免、暑修、一門不及格、一門停修
TERMS = [
    {"term": "113學年度第1學期(113年9月至114年1月)", "transfer": 0, "leave": False, "courses": [
        ("IEEM101000", "工業工程導論", 2, "A"), ("MATH103001", "微積分Ｂ一", 3, "B+"), ("PHYS113302", "普通物理Ｂ一", 3, "B"),
        ("CL 101003", "大學中文", 2, "A-"), ("LANG101005", "大一英文一", 2, "#A"), ("PE 111021", "大一體育", 0, "A"),
        ("*", None, None, None), ("GE 168200", "鑑識科學的奧妙", 2, "A+")]},
    {"term": "113學年度第2學期(114年2月至114年6月)", "transfer": 0, "leave": False, "courses": [
        ("MATH104002", "微積分Ｂ二", 3, "@D"), ("PHYS114301", "普通物理Ｂ二", 3, "C+"), ("ECON100104", "經濟學原理一", 3, "A"),
        ("IEEM201000", "線性代數", 3, "#A-"), ("LANG102003", "大一英文二", 2, "B+"), ("PE 112033", "大一體育", 0, "A-"),
        ("*", None, None, None), ("CS 135500", "計算機程式設計一", 3, "$A+"), ("GEC 112300", "漢代歷史與思想", 2, "W")]},
    {"term": "113學年度暑期課程(114年7月至114年8月)", "transfer": 0, "leave": False, "courses": [
        ("MATH104090", "微積分Ｂ二", 3, "B")]},
    {"term": "114學年度第1學期(114年9月至115年1月)", "transfer": 0, "leave": True, "courses": []},
    {"term": "114學年度第2學期(115年2月至115年6月)", "transfer": 0, "leave": False, "courses": [
        ("IEEM203000", "機率論", 3, "B+"), ("IEEM204000", "工程統計", 3, "A"), ("IEEM208000", "製造程序", 3, "A-"),
        ("IEEM281000", "工程經濟", 3, "#B+"), ("*", None, None, None), ("QF 322600", "操盤人講堂", 2, "A+"),
        ("PE 206087", "重量訓練", 0, "B+")]},
]
PASS = {"A+","A","A-","B+","B","B-","C+","C","C-"}

def grade_core(g): return g.lstrip("#$@*")

def earned(t):
    return t["transfer"] + sum(c[2] for c in t["courses"] if c[0] != "*" and grade_core(c[3]) in PASS and "@" not in c[3])

def row_html(c):
    if c[0] == "*":
        return '<tr><td></td><td class="sep">**以下選修**</td><td></td><td></td><td></td></tr>'
    t = f"{random.uniform(40, 62):.2f}" if grade_core(c[3]) not in ("W",) else ""
    return f"<tr><td>{c[0]}</td><td>{c[1]}</td><td class='n'>{c[2]}</td><td class='n'>{c[3]}</td><td class='n'>{t}</td></tr>"

def term_html(t, cum):
    head = f"<tr><td colspan=5 class='term'>{t['term']}</td></tr>"
    if t["leave"]:
        return head + "<tr><td></td><td>本學期休學</td><td></td><td></td><td></td></tr>"
    body = "".join(row_html(c) for c in t["courses"])
    e = earned(t)
    stats = (f"<tr><td colspan=5 class='st'>等級制成績平均：3.{random.randint(10,99)}　班排名：{random.randint(5,60)} / 72<br>"
             f"實得學分：{e:g}　累計學分數：{cum:g}　操行：A</td></tr>")
    return head + body + stats

cum = 0; blocks = []
for t in TERMS:
    if not t["leave"]:
        cum += earned(t)
    blocks.append(term_html(t, cum))
left, right = "".join(blocks[:2]), "".join(blocks[2:])
HTML = f"""<html><head><meta charset='utf-8'><style>
body{{font-family:'Noto Serif CJK TC';width:1240px;padding:40px 50px;color:#111;background:white}}
h1{{text-align:center;font-size:30px;margin:0 0 14px}}
table{{border-collapse:collapse;width:100%;font-size:17px}}
.hdr td{{border:1px solid #333;padding:4px 8px}}
.cols{{display:flex;gap:0;border:1px solid #333;margin-top:-1px}}
.col{{width:50%;border-right:1px solid #333}} .col:last-child{{border-right:none}}
.col table td{{padding:3px 6px;vertical-align:top}} .n{{text-align:center}}
.term{{font-weight:bold;padding-top:10px!important}} .sep{{text-align:center}} .st{{font-size:15px;color:#333}}
.cap th{{border-bottom:1px solid #333;font-weight:normal;padding:4px}}
.foot{{border:1px solid #333;border-top:none;padding:6px 8px;font-size:15px}}
</style></head><body>
<h1>國立清華大學學生歷年成績表</h1>
<table class='hdr'><tr><td>學號</td><td>113999123</td><td>姓名</td><td>王小明</td><td>累計平均GPA</td><td>3.71</td></tr>
<tr><td>學院</td><td>工學院</td><td>系所組別</td><td>工業工程與工程管理學系</td><td>累計排名</td><td>系：21/80</td></tr>
<tr><td>入學年月</td><td>113年9月</td><td>學制</td><td>學士班</td><td>畢業年月</td><td></td></tr></table>
<div class='cols'>
<div class='col'><table class='cap'><tr><th>科號</th><th>科目名稱</th><th>學分</th><th>等級制成績</th><th>T分數</th></tr>{left}</table></div>
<div class='col'><table class='cap'><tr><th>科號</th><th>科目名稱</th><th>學分</th><th>等級制成績</th><th>T分數</th></tr>{right}</table></div>
</div>
<div class='foot'>備註：書卷獎：113上。<br>說明：1.TR抵免 2.暑修成績不列入當學期之平均 3.@不及格 4.#英文授課 5.*成績未到 6.W停修 12.$遠距教學課程</div>
</body></html>"""
(OUT / "fake_transcript.html").write_text(HTML, encoding="utf-8")

truth = {"student_id": "113999123", "entry": "113年9月", "terms": []}
cum = 0
for t in TERMS:
    truth["terms"].append({"term": t["term"].split("(")[0], "leave": t["leave"],
                           "earned": None if t["leave"] else earned(t),
                           "courses": [{"code": c[0], "title": c[1], "credits": c[2], "grade": c[3]}
                                       for c in t["courses"] if c[0] != "*"]})
(OUT / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")

async def shot():
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = await b.new_page(viewport={"width": 1340, "height": 1800})
        await pg.goto(f"file://{OUT/'fake_transcript.html'}")
        await pg.wait_for_timeout(800)
        await pg.screenshot(path=str(OUT / "1_clean_page.png"), full_page=True)
        await b.close()
asyncio.run(shot())

img = Image.open(OUT / "1_clean_page.png").convert("RGB")
# 手機翻拍：放進較大的灰色背景、旋轉 2.5 度、透視變形、左上到右下的陰影、輕微模糊與 JPEG 壓縮
W, H = img.size
bg = Image.new("RGB", (W + 160, H + 200), (120, 116, 108))
bg.paste(img, (80, 100))
rot = bg.rotate(2.5, resample=Image.BICUBIC, fillcolor=(120, 116, 108))
w2, h2 = rot.size
coeffs = [1.0, 0.02, -10, 0.0, 1.0, -5, 0.00002, 0.00001]
persp = rot.transform((w2, h2), Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=(120, 116, 108))
shade = Image.new("L", (w2, h2))
d = ImageDraw.Draw(shade)
for y in range(h2):
    d.line([(0, y), (w2, y)], fill=int(255 - 70 * (y / h2)))
dark = ImageEnhance.Brightness(persp).enhance(0.72)
photo = Image.composite(persp, dark, shade).filter(ImageFilter.GaussianBlur(0.8))
photo = photo.resize((int(w2 * 0.75), int(h2 * 0.75)))
photo.save(OUT / "2_phone_photo.jpg", quality=70)
# 單欄截圖（橫的，只有右欄的一部分）→ 不切欄的路徑
col = img.crop((W // 2, int(H * 0.17), W, int(H * 0.17) + int(W * 0.42)))
col.save(OUT / "3_partial_screenshot.png")
print(img.size, photo.size, col.size)
