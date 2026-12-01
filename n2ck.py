# -*- coding: utf-8 -*-
"""94AI-003 課程小幫手（新課 2：還在用眼睛QC：AI深度學習幫你找出問題）
學員不用看懂。由筆記本步驟 0 自動下載。
資料：Amazon VisA 精簡修改版（CC BY 4.0），https://registry.opendata.aws/visa/
"""
__version__ = "0.2.0"

import json
import os
import time
import urllib.request
import zipfile

import numpy as np

BRAND = "94AI-003_QC@Abel_Wang"
COURSE = "還在用眼睛QC：AI深度學習幫你找出問題"
DATA_URL = "https://github.com/94ai-001/n2-data/releases/download/v1/visa_n2_v1.zip"
DATA_DIR = os.environ.get("N2_DATA_DIR", os.path.expanduser("~/n2data"))
ATTRIBUTION = ("照片資料：Amazon VisA（Zou et al., ECCV 2022），CC BY 4.0，"
               "https://registry.opendata.aws/visa/ ；本課程縮小、挑選後使用。")
PERSONAS = ("上班族", "高中生", "新鮮人")

# 商品名稱（資料夾 → 故事裡的叫法）
PRODUCT = {"candle": "香氛蠟燭", "cashew": "腰果", "chewinggum": "口香糖", "pcb1": "電路板", "capsules": "膠囊"}

# ImageNet 一千類裡，本課程照片常被認成的類別（英文 → 中文）；其他類別顯示英文
ZH = {
    "face_powder": "蜜粉盒", "switch": "開關", "ping-pong_ball": "乒乓球", "spotlight": "聚光燈",
    "saltshaker": "鹽罐", "flatworm": "扁蟲", "slug": "蛞蝓", "hook": "鉤子", "banana": "香蕉", "clog": "木屐",
    "paper_towel": "紙巾", "toilet_tissue": "衛生紙", "rubber_eraser": "橡皮擦", "loudspeaker": "喇叭",
    "strainer": "濾網", "binoculars": "望遠鏡", "packet": "包裝袋", "cassette_player": "卡帶隨身聽",
    "hair_slide": "髮夾", "chain": "鍊子", "buckle": "扣環", "screw": "螺絲", "bell_pepper": "甜椒",
    "candle": "蠟燭", "pill_bottle": "藥罐", "modem": "數據機", "hard_disc": "硬碟", "honeycomb": "蜂巢",
    "envelope": "信封", "nematode": "線蟲", "tray": "托盤", "mousetrap": "捕鼠器", "radiator": "暖氣片",
}

# 每一節依身分調整的文字：intro（開頭）、discover（寫下發現的題目）、wrapup（結尾）
TEXT = {
    "N2C1U1": {
        "intro": (
            "想一想：你的工作裡，有沒有一堆「先分類、再處理」的東西？請現成 AI 先分，你只看它沒把握的。",
            "想一想：整理社團活動照片、分類回收物，如果 AI 先分好一大半，你會省下多少時間？",
            "面試時被問「沒有資料、沒時間訓練，AI 怎麼上工」，今天的「樣品對照」就是答案。",
        ),
        "discover": (
            "你的工作上，有哪一件事可以用「樣品對照」：每一類先放一個樣品，其他的比誰最像？不像任何樣品的，你會交給誰處理？",
            "門檻 0.95 和 0.2 差在哪裡？如果是幫學校分類失物招領的照片，你會把門檻放多少？為什麼？",
            "如果面試官問「現成模型把腰果叫成扁蟲，還能用嗎」，你會怎麼用今天的結果回答？",
        ),
        "wrapup": (
            "把「人工從 160 張變 4 張」寫進 AI 學習卡，再寫一句「我們部門哪一件事可以這樣分」。",
            "把樣品對照的結果寫進自主學習紀錄，記下「名字叫錯，為什麼還分得對」。",
            "把今天的做法整理進作品集：用了哪個現成模型、樣品怎麼挑、門檻怎麼選。",
        ),
    },
    "N2C1U2": {
        "intro": (
            "想一想：你的工作裡，有哪一個檢查是「看久了就會漏」的？讓 AI 當第二雙眼睛，你只複檢它沒把握的。",
            "想一想：考試考九十分，代表每一種題目都會嗎？今天你會發現「準確率」也會騙人。",
            "面試時被問「你的 AI 準確率多少」，今天學會：還要說清楚抓到幾成瑕疵、誤報幾個。",
        ),
        "discover": (
            "你的工作上，漏掉一個瑕疵和多一個誤報，哪一個代價比較大？門檻你會放在 0.3、0.5 還是 0.9？為什麼？",
            "標籤貼反時，準確率變成多少？為什麼「資料標錯」比「模型不夠厲害」更可怕？",
            "如果面試官問「你的 AI 準確率八成，夠不夠」，你會怎麼用抓到瑕疵的比例和誤報來回答？",
        ),
        "wrapup": (
            "把品檢單和「抓到幾成瑕疵、誤報幾個」寫進 AI 學習卡，再寫一句「我們部門可以用在哪一關檢查」。",
            "把準確率和抓到瑕疵的比例都寫進自主學習紀錄，記下「準確率為什麼會騙人」。",
            "把品檢單、模型檔和考試結果放進作品集，寫清楚門檻怎麼選。",
        ),
    },
    "N2C1U3": {
        "intro": (
            "想一想：你的部門來了新產品、新表單，是不是每次都要從頭教？今天學「借前輩的經驗」，少少的資料也能上手。",
            "想一想：會騎腳踏車的人學騎機車，為什麼比較快？今天的 AI 也一樣。",
            "面試時被問「資料很少怎麼辦」，今天的遷移學習就是標準答案。",
        ),
        "discover": (
            "你的工作上，有哪一件新任務可以「借用」以前的經驗？資料只有一點點時，你會先試哪一招？",
            "從零訓練和遷移學習，成績單差在哪裡？為什麼「沒凍結前輩的層」反而變差？",
            "如果面試官問「只有二十張瑕疵照片能做品檢嗎」，你會怎麼用今天的成績單回答？",
        ),
        "wrapup": (
            "把成績單（從零訓練 vs 遷移學習）貼進 AI 學習卡，寫一句「我們部門的新品可以這樣上手」。",
            "把成績單寫進自主學習紀錄，用「腳踏車和機車」說明遷移學習。",
            "把蠟燭品檢單、模型檔和成績單放進作品集，寫清楚為什麼要凍結前輩的層。",
        ),
    },
    "N2C1U4": {
        "intro": (
            "想一想：你的工作裡，有沒有「出事的案例太少，新人學不會」的情況？今天學把少少的案例變多。",
            "想一想：考前只有十題練習題，你會怎麼練？同一題換個方式再做一次，也是一種方法。",
            "面試時被問「瑕疵資料只有十幾張怎麼辦」，今天的增強和合成就是答案。",
        ),
        "discover": (
            "你的工作上，哪一種「很少發生、但一發生就很麻煩」的案例，可以用增強或合成多做幾份來練習？",
            "亮度變化放到 0.8，為什麼一個瑕疵也抓不到？增強要「像真的」，你會怎麼判斷有沒有過頭？",
            "如果面試官問「合成出來的照片可信嗎」，你會怎麼用今天的成績單和誤報數字回答？",
        ),
        "wrapup": (
            "把成績單（10 張瑕疵 → 增強 → 合成）貼進 AI 學習卡，寫一句「我們部門哪一種少見的問題可以這樣練」。",
            "把成績單寫進自主學習紀錄，用「同一題換個方式多練」說明資料增強。",
            "把蠟燭品檢單、模型檔和成績單放進作品集，寫清楚合成照片怎麼做、合成多少張最划算。",
        ),
    },
    "N2C1U5": {
        "intro": (
            "想一想：同事說「這批有問題」卻講不出哪裡有問題，你敢照做嗎？今天讓 AI 把它看的地方指出來。",
            "想一想：考試猜對答案，和真的會解題，差在哪裡？今天你會抓到一個「猜對」的 AI。",
            "面試時被問「你怎麼知道 AI 學對了」，今天的熱力圖就是你的證據。",
        ),
        "discover": (
            "你的工作上，有沒有「結果對了、理由卻錯了」的例子？用熱力圖檢查 AI，可以幫你避開哪一種風險？",
            "1-2 的 CNN 抓到 20 個瑕疵，為什麼說它其實沒學會？熱力圖和「只看亮度」告訴你什麼？",
            "如果面試官問「準確率很高就可以上線嗎」，你會怎麼用今天的熱力圖和成績單回答？",
        ),
        "wrapup": (
            "把熱力圖（CNN vs 遷移學習）貼進 AI 學習卡，寫一句「上線前，我會先檢查 AI 看哪裡」。",
            "把熱力圖和成績單寫進自主學習紀錄，記下「AI 為什麼會偷看亮度」。",
            "把熱力圖、成績單和品檢單放進作品集，寫清楚你怎麼發現 AI 偷看亮度、怎麼修好。",
        ),
    },
    "N2C1U6": {
        "intro": (
            "想一想：新產品剛上線，還沒出過包，你要怎麼知道哪一件「怪怪的」？今天只看正常的，就能抓異常。",
            "想一想：每天走同一條路上學，哪天多了一個坑，你一眼就看得出來，為什麼？",
            "面試時被問「完全沒有瑕疵資料，AI 還能品檢嗎」，今天的異常偵測就是答案。",
        ),
        "discover": (
            "你的工作上，哪一件事「正常的樣子很多、出錯的例子很少」？如果用今天的方法，門檻你會怎麼定？",
            "門檻放在良品分數的中間，為什麼誤報滿天飛？用「良品最不像的那一張」當門檻，好處和代價是什麼？",
            "如果面試官問「沒有瑕疵照片怎麼做品檢」，你會怎麼用今天的分數分布圖和成績單回答？",
        ),
        "wrapup": (
            "把分數分布圖和異常清單貼進 AI 學習卡，寫一句「我們部門哪一件新業務可以先這樣把關」。",
            "把分數分布圖寫進自主學習紀錄，用「每天走同一條路」說明異常偵測。",
            "把異常清單、分數分布圖和成績單放進作品集，寫清楚門檻怎麼定、誤報怎麼控制。",
        ),
    },
    "N2C1HW": {
        "intro": (
            "作業 1：把第 1 章的招式用在新商品上，做一張可以給主管看的品檢報告卡。",
            "作業 1：把第 1 章的招式用在新商品上，做一份放進學習歷程的品檢報告。",
            "作業 1：把第 1 章的招式用在新商品上，做一份放進作品集的品檢報告。",
        ),
        "discover": (
            "如果要把今天的品檢站用在你們部門，你會先用在哪一關？選哪一招？為什麼？",
            "這一章哪一招最讓你驚訝？用電路板的成績單說明你為什麼選這一招。",
            "用一段話向面試官介紹你的品檢站：用了哪一招、成績多少、怎麼確認 AI 學對了。",
        ),
        "wrapup": (
            "把「品檢報告卡.pdf」交給主管或放進 AI 學習卡，第 1 章完成！",
            "把「品檢報告卡.pdf」放進學習歷程檔案，第 1 章完成！",
            "把「品檢報告卡.pdf」放進作品集，第 1 章完成！",
        ),
    },
    "N2C2U1": {
        "intro": (
            "想一想：你的工作有沒有「很少出錯、所以沒有練習材料」的情況？今天學自己做出有答案的練習題。",
            "想一想：考前沒有考古題，你會不會自己出題給自己練？今天讓程式幫你出題。",
            "面試時被問「沒有標記資料怎麼訓練」，今天的「自己做壞片＋答案卷」就是答案。",
        ),
        "discover": (
            "你的工作上，哪一種錯誤可以「自己做出來」當練習材料？答案卷要記哪些欄位？",
            "畫面大小寫反時，影片為什麼打不開？你怎麼確認寫出來的影片是好的？",
            "如果面試官問「你的訓練資料從哪裡來」，你會怎麼用今天的壞片和答案卷回答？",
        ),
        "wrapup": (
            "把練習影片和答案卷放進 AI 學習卡，寫一句「我們部門可以這樣自己出練習題」。",
            "把壞片時間軸放進自主學習紀錄，記下 VideoWriter 寬高寫反的教訓。",
            "把壞片產生器和答案卷放進作品集，寫清楚四種壞法怎麼做。",
        ),
    },
    "N2C2U2": {
        "intro": (
            "想一想：店裡的螢幕黑掉一秒，有人發現嗎？今天讓程式一秒都不漏。",
            "想一想：亮度是一個數字，電腦怎麼用它判斷「黑掉了」？",
            "面試時被問「最簡單的影片 QC 怎麼做」，今天的亮度門檻就是起點。",
        ),
        "discover": (
            "你的工作上，哪一種「一個數字就能判斷」的異常可以先用門檻抓？門檻怎麼定？",
            "門檻 30 為什麼把夜景也當黑畫面？你怎麼從曲線圖挑門檻？",
            "如果面試官問「門檻怎麼定才不會誤報」，你會怎麼用今天的亮度曲線回答？",
        ),
        "wrapup": (
            "把亮度曲線和成績單貼進 AI 學習卡，寫一句「我們哪一台螢幕可以這樣監控」。",
            "把亮度曲線寫進自主學習紀錄，說明夜景為什麼被誤判。",
            "把黑畫面偵測器和成績單放進作品集，寫清楚門檻怎麼選。",
        ),
    },
    "N2C2U3": {
        "intro": (
            "想一想：同一個標準套在不同情況，會不會冤枉人？今天的模糊偵測就會遇到。",
            "想一想：照片拍糊了，電腦怎麼知道？今天學「銳利分數」。",
            "面試時被問「固定門檻不好用怎麼辦」，今天的「跟前後比」就是答案。",
        ),
        "discover": (
            "你的工作上，有沒有「每個人標準不一樣，要跟他自己平常比」的情況？",
            "為什麼柔焦的蠟燭廣告會被當成模糊？「跟前 2 秒比」怎麼解決？",
            "如果面試官問「固定門檻和相對門檻差在哪」，你會怎麼用今天的成績單回答？",
        ),
        "wrapup": (
            "把銳利分數曲線貼進 AI 學習卡，寫一句「我們哪一個指標應該跟自己平常比」。",
            "把銳利分數曲線寫進自主學習紀錄，記下「跟前後比」的想法。",
            "把模糊偵測器和成績單放進作品集，說明固定門檻和相對門檻的差別。",
        ),
    },
    "N2C2U4": {
        "intro": (
            "想一想：同一份考卷考兩次，第二次高分算真的會嗎？今天的 CNN 就會考出假高分。",
            "想一想：雜訊和花屏，你怎麼分？AI 又要看哪裡？",
            "面試時被問「怎麼確認模型不是死背」，今天的「換一支沒看過的影片」就是答案。",
        ),
        "discover": (
            "你的工作上，有沒有「考自己出的題當然會」的陷阱？你會怎麼找一份真正沒看過的考題？",
            "同一支影片考 0.99、換一支掉到 0.17，為什麼？「看前後格的差」為什麼有用？",
            "如果面試官問「你的模型換場景還準嗎」，你會怎麼用今天的逐格成績單回答？",
        ),
        "wrapup": (
            "把逐格成績單貼進 AI 學習卡，寫一句「換場景之前，我會先用沒看過的資料考」。",
            "把逐格成績單寫進自主學習紀錄，說明為什麼要看前後格的差。",
            "把逐格 CNN 和成績單放進作品集，寫清楚怎麼避免假高分。",
        ),
    },
    "N2C2U5": {
        "intro": (
            "想一想：你的工作有沒有一直流過眼前、看久就漏的東西？今天讓 AI 盯輸送帶。",
            "想一想：影片其實就是一張一張照片，第 1 章的模型能不能直接用？",
            "面試時被問「照片模型怎麼接到產線」，今天的逐格偵測＋冷卻時間就是答案。",
        ),
        "discover": (
            "你的工作上，哪一條「流水線」可以加一個 AI 檢查框？要怎麼避免同一件一直報？",
            "照片考 18/20，影片只抓到 5/8，差在哪裡？冷卻時間有什麼用？",
            "如果面試官問「照片模型上產線要注意什麼」，你會怎麼用今天的時間軸回答？",
        ),
        "wrapup": (
            "把輸送帶瑕疵清單貼進 AI 學習卡，寫一句「我們哪一條流程可以加檢查框」。",
            "把時間軸寫進自主學習紀錄，記下照片和影片成績的差別。",
            "把瑕疵清單和截圖放進作品集，寫清楚感測器和冷卻時間的設計。",
        ),
    },
    "N2C2U6": {
        "intro": (
            "想一想：你每天要交的報表，有沒有一半時間花在整理格式？今天一鍵產出。",
            "想一想：給老闆看的報告，第一眼要看到什麼？",
            "面試時被問「你的 AI 怎麼交付成果」，今天的一頁 QC 報告就是答案。",
        ),
        "discover": (
            "你的工作上，哪一份報告可以「一鍵產出」？老闆第一眼最想看到哪一個數字？",
            "手寫 QC 報告和一鍵報告，差在哪裡？報告為什麼要「一頁就懂」？",
            "如果面試官問「你怎麼把多個模型串成系統」，你會怎麼用今天的流程和報告回答？",
        ),
        "wrapup": (
            "把 QC 報告貼進 AI 學習卡，寫一句「我們部門哪一份報告可以自動化」。",
            "把 QC 報告放進自主學習紀錄，記下三種檢查怎麼串起來。",
            "把 QC 報告和流程圖放進作品集，這是你的第一套 AI 品檢系統。",
        ),
    },
    "N2C2HW": {
        "intro": (
            "作業 2：把第 2 章的檢查串起來，交出一份可以給主管看的影片 QC 報告。",
            "作業 2：把第 2 章的檢查串起來，交出一份放進學習歷程的影片 QC 報告。",
            "作業 2：把第 2 章的檢查串起來，交出一份放進作品集的影片 QC 報告。",
        ),
        "discover": (
            "如果要把今天的影片 QC 小幫手用在你們部門，你會先檢查哪一種影片？用哪幾種檢查？",
            "這一章哪一招最讓你驚訝？用作業影片的成績說明你為什麼這樣組合。",
            "用一段話向面試官介紹你的影片 QC 小幫手：串了哪些檢查、成績多少、報告長什麼樣子。",
        ),
        "wrapup": (
            "把「影片QC報告卡.pdf」交給主管或放進 AI 學習卡，第 2 章完成！",
            "把「影片QC報告卡.pdf」放進學習歷程檔案，第 2 章完成！",
            "把「影片QC報告卡.pdf」放進作品集，第 2 章完成！",
        ),
    },
}


def _in_colab():
    return os.path.exists("/content")


class _CK:
    def __init__(self):
        self.unit, self.version, self.persona, self.nick = None, None, None, ""
        self.store = os.path.expanduser("~/.n2_progress.json")
        self.prog = {}

    # ================= 共用 =================
    def start(self, unit, version):
        self.unit, self.version = unit, version
        self._load()
        self.persona = self.prog.get("_persona")
        self.nick = self.prog.get("_nick", "")
        print(f"✔ 課程小幫手 {__version__} 已載入｜{unit}｜筆記本 {version}")
        self.cjk_font()
        self.data_dir()

    def cjk_font(self):
        """讓圖表正確顯示中文（Colab 預設沒有中文字型）。"""
        import glob
        import subprocess
        import matplotlib as mpl
        import matplotlib.font_manager as fm
        pats = ["/usr/share/fonts/**/NotoSansCJK*.tt*", "/usr/share/fonts/**/NotoSansTC*.tt*",
                "/usr/share/fonts/**/*CJK*.tt*"]
        cands = [p for pat in pats for p in glob.glob(pat, recursive=True)]
        if not cands and _in_colab():
            print("⏳ 第一次使用，正在安裝中文字型（約 30 秒）…")
            subprocess.run("apt-get -qq update > /dev/null 2>&1; apt-get -qq install -y fonts-noto-cjk > /dev/null 2>&1",
                           shell=True)
            cands = [p for pat in pats for p in glob.glob(pat, recursive=True)]
        if not cands:
            print("⚠ 找不到中文字型，圖表標題可能顯示成方框，不影響練習。")
            return
        cands.sort(key=lambda p: 0 if "Regular" in p else 1)
        fm.fontManager.addfont(cands[0])
        mpl.rcParams["font.sans-serif"] = [fm.FontProperties(fname=cands[0]).get_name()] + mpl.rcParams["font.sans-serif"]
        mpl.rcParams["axes.unicode_minus"] = False

    def data_dir(self):
        """課程照片：第一次自動下載（約 26 MB），之後直接用。"""
        root = os.path.join(DATA_DIR, "visa_n2")
        if not os.path.exists(os.path.join(root, "counts.json")):
            os.makedirs(DATA_DIR, exist_ok=True)
            z = os.path.join(DATA_DIR, "visa_n2_v1.zip")
            print("⏳ 第一次使用：下載課程照片（約 26 MB）…")
            urllib.request.urlretrieve(DATA_URL, z)
            with zipfile.ZipFile(z) as f:
                f.extractall(DATA_DIR)
            os.remove(z)
        print("✔ 課程照片已載入（" + ATTRIBUTION.split("，")[0] + "，CC BY 4.0）")
        return root

    def _load(self):
        try:
            with open(self.store, encoding="utf-8") as f:
                self.prog = json.load(f)
        except Exception:
            self.prog = {}

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.store), exist_ok=True)
            with open(self.store, "w", encoding="utf-8") as f:
                json.dump(self.prog, f, ensure_ascii=False, indent=1)
        except Exception:
            pass

    def _text(self, key):
        vals = TEXT.get(self.unit, {}).get(key)
        if not vals:
            return ""
        i = PERSONAS.index(self.persona) if self.persona in PERSONAS else 0
        return vals[i]

    def health_check(self, 身分, 暱稱, 連接雲端硬碟保存進度, pinned=None):
        import platform
        if 連接雲端硬碟保存進度 and _in_colab():
            try:
                from google.colab import drive
                drive.mount("/content/drive")
                old = self.prog
                self.store = "/content/drive/MyDrive/94AI-003/progress.json"
                self._load()
                self.prog = {**old, **self.prog}
            except Exception:
                print("⚠ 沒有連上雲端硬碟，進度先存在這次的 Colab 裡（關掉就不見）。")
        if 身分 != "沿用上次的選擇":
            self.persona = 身分
        if self.persona not in PERSONAS:
            self.persona = "上班族"
            print("⚠ 還沒選過身分，先用「上班族」；要換請從下拉選單選，再按一次 ▶。")
        if 暱稱:
            self.nick = 暱稱
        self.prog["_persona"], self.prog["_nick"] = self.persona, self.nick
        rows = [("Python", platform.python_version(), True)]
        try:
            import tensorflow as tf
            import keras
            rows.append(("TensorFlow／Keras", f"{tf.__version__}／{keras.__version__}", True))
        except Exception:
            rows.append(("TensorFlow／Keras", "沒有安裝", False))
        n = len([1 for _, _, fs in os.walk(os.path.join(DATA_DIR, "visa_n2")) for f in fs if f.endswith(".jpg")])
        rows.append(("課程照片", f"{n} 張", n > 0))
        rows.append(("身分", self.persona + (f"（{self.nick}）" if self.nick else ""), True))
        print("🩺 環境健檢")
        for k, v, ok in rows:
            print(f"  {'✔' if ok else '✘'} {k}：{v}")
        intro = self._text("intro")
        if intro:
            print("\n💡 " + intro)
        self.done(f"{self.unit}-01", self.persona)

    def done(self, pid, value=""):
        rec = self.prog.setdefault(pid, {"first": time.strftime("%Y-%m-%d %H:%M")})
        rec.update(last=time.strftime("%Y-%m-%d %H:%M"), value=str(value))
        self._save()
        print(f"\n✔ 完成 {pid}")

    def prompt(self, text):
        print("\n🤖 想多了解，請複製下面這段話，貼到右下角的 Gemini：")
        print("─" * 30)
        print(text)
        print("─" * 30)

    def ask(self, pid, 我的發現, min_len=20):
        print("✏️ 題目：" + self._text("discover"))
        if len(我的發現.strip()) < min_len:
            print(f"\n⚠ 還沒寫完：請在上面的格子寫至少 {min_len} 個字，再按一次 ▶。")
            return
        self.done(pid, 我的發現.strip())

    def report(self, rows):
        print(f"📋 {self.unit} 學習進度（{self.persona}）")
        left = 0
        for pid, name in rows:
            ok = pid in self.prog
            left += not ok
            print(f"  {'✔' if ok else '□'} {pid} {name}")
        print("\n🎉 全部完成！" if left == 0 else f"\n還有 {left} 項沒完成，回到那一步按 ▶ 就好。")
        if left == 0 and self._text("wrapup"):
            print("💡 " + self._text("wrapup"))
        print("\n" + ATTRIBUTION)

    # ================= 畫圖 =================
    def _grid(self, photos, titles, colors=None, cols=8, size=1.6, suptitle=""):
        import matplotlib.pyplot as plt
        rows = (len(photos) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * size * 1.05))
        for i, ax in enumerate(np.array(axes).reshape(-1)):
            ax.axis("off")
            if i < len(photos):
                ax.imshow(photos[i])
                ax.set_title(titles[i], fontsize=8, color=(colors[i] if colors else "black"))
                if colors:
                    for s in ax.spines.values():
                        s.set_visible(True); s.set_color(colors[i]); s.set_linewidth(3)
                    ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
        if suptitle:
            fig.suptitle(suptitle, fontsize=11)
        plt.tight_layout()
        plt.show()

    # ================= 1-1 =================
    def box_photos(self):
        """進貨箱：4 種商品各 40 張，混進 4 張沒見過的新品，打亂順序（PIL 圖片，大小不一）。"""
        from PIL import Image
        import random
        root = os.path.join(DATA_DIR, "visa_n2")
        items = []
        for c in ["candle", "cashew", "chewinggum", "pcb1"]:
            fs = sorted(os.listdir(os.path.join(root, c, "good")))[:40]
            items += [(c, os.path.join(root, c, "good", f)) for f in fs]
        fs = sorted(os.listdir(os.path.join(root, "capsules", "good")))[:4]
        items += [("capsules", os.path.join(root, "capsules", "good", f)) for f in fs]
        random.Random(94).shuffle(items)
        self._box_truth = [c for c, _ in items]
        photos = [Image.open(p).convert("RGB") for _, p in items]
        print(f"✔ 打開進貨箱：{len(photos)} 張照片（標籤都掉了，商品混在一起）")
        return photos

    def show_photos(self, photos, n=24):
        self._grid(photos[:n], [f"第 {i + 1} 張" for i in range(n)], cols=8,
                   suptitle=f"進貨箱的前 {n} 張（大小不一樣、商品混在一起）")

    def _names(self):
        if not hasattr(self, "_en"):
            path = os.environ.get("N2_IMAGENET_JSON")
            if path:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
                self._en = {int(k): v[1] for k, v in d.items()}
            else:
                from keras.applications import imagenet_utils
                dummy = np.arange(1000, dtype="float32")[np.newaxis]
                rows = imagenet_utils.decode_predictions(dummy, top=1000)[0]
                self._en = {int(p): n for _, n, p in rows}
        return self._en

    def _zh(self, en):
        return ZH.get(en, en.replace("_", " "))

    def top3(self, model, photo):
        """辨識一張：小幫手先縮成 224 × 224、換成模型習慣的數字範圍，印出前三名。"""
        from keras.applications.mobilenet_v2 import preprocess_input
        x = preprocess_input(np.array(photo.convert("RGB").resize((224, 224)), "float32")[np.newaxis])
        probs = model.predict(x, verbose=0)[0]
        en = self._names()
        print("現成模型的答案（前三名）：")
        for k, i in enumerate(np.argsort(-probs)[:3], 1):
            p = float(probs[i])
            print(f"  第 {k} 名：{self._zh(en[i])}（{en[i]}） 信心 {p:.2f} {'█' * int(round(p * 20))}")
        return probs

    def name_table(self, photos, probs):
        """整箱的答案：每一種商品，現成模型最常叫它什麼。"""
        en = self._names()
        top = [int(np.argmax(p)) for p in probs]
        conf = [float(np.max(p)) for p in probs]
        print("每一種商品，現成模型叫它什麼（前兩名）：")
        right = 0
        for c in ["candle", "cashew", "chewinggum", "pcb1"]:
            idx = [i for i, t in enumerate(self._box_truth) if t == c]
            cnt = {}
            for i in idx:
                cnt[top[i]] = cnt.get(top[i], 0) + 1
            best = sorted(cnt.items(), key=lambda kv: -kv[1])[:2]
            s = "、".join(f"{self._zh(en[k])} {v} 張" for k, v in best)
            right += sum(v for k, v in cnt.items() if en[k] == c)
            print(f"  {PRODUCT[c]}（{len(idx)} 張）→ {s}")
        print(f"\n叫對名字的：{right} 張；平均信心只有 {np.mean(conf):.2f}")
        show = [next(i for i, t in enumerate(self._box_truth) if t == c) for c in ["candle", "cashew", "chewinggum", "pcb1"]]
        self._grid([photos[i] for i in show],
                   [f"{PRODUCT[self._box_truth[i]]}\nAI：{self._zh(en[top[i]])} {conf[i]:.2f}" for i in show],
                   cols=4, size=2.4, suptitle="現成模型叫的名字（數字是信心分數）")
        return right

    def sample_sort(self, model, batch, 門檻):
        """樣品對照：每種商品放一張樣品，其他照片比「看起來最像哪一個樣品」。
        相似度低於門檻（不像任何樣品）的交給人看。"""
        import keras
        if getattr(self, "_feat_src", None) is not batch:
            eye = keras.Model(model.input, model.layers[-2].output)      # 只用模型的「眼睛」：最後一層之前的特徵
            f = eye.predict(batch, verbose=0)
            self._feat = f / np.linalg.norm(f, axis=1, keepdims=True)
            self._feat_src = batch
        cats = ["candle", "cashew", "chewinggum", "pcb1"]
        samples = [self._box_truth.index(c) for c in cats]             # 每種商品第一張當樣品
        sims = self._feat @ self._feat[samples].T
        best, score = sims.argmax(1), sims.max(1)
        rest = [i for i in range(len(batch)) if i not in samples]
        auto = [i for i in rest if score[i] >= 門檻]
        human = [i for i in rest if score[i] < 門檻]
        right = sum(cats[best[i]] == self._box_truth[i] for i in auto)
        print(f"樣品：第 {'、'.join(str(i + 1) for i in samples)} 張（每種商品一張）")
        print(f"相似度門檻 {門檻}：")
        print(f"  ✔ 自動分好：{len(auto)} 張，分對 {right}/{len(auto)}" + ("（全部都對！）" if right == len(auto) and auto else ""))
        print(f"  ⚠ 交給人看：{len(human)} 張（人工從 {len(rest)} 張變成 {len(human)} 張）")
        new = [i for i in rest if self._box_truth[i] == "capsules"]
        caught = [i for i in new if i in human]
        print(f"  沒見過的新品：{len(new)} 張，交給人看的有 {len(caught)} 張")
        for i in auto:
            if cats[best[i]] != self._box_truth[i]:
                print(f"  ✘ 第 {i + 1} 張{PRODUCT[self._box_truth[i]]}被分成「{PRODUCT[cats[best[i]]]}」（相似度 {score[i]:.2f}）")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 2.2))
        ax.barh(["交給人看", "自動分好"], [len(human), len(auto)], color=["#E65100", "#388E3C"])
        for y, v in enumerate([len(human), len(auto)]):
            ax.text(v, y, f" {v} 張", va="center")
        ax.set_title(f"相似度門檻 {門檻}")
        plt.tight_layout(); plt.show()
        self._sorted = dict(cats=cats, samples=samples, best=best, score=score, 門檻=門檻)
        return len(auto), len(human), right

    def export_sorted(self, photos, 資料夾="分類結果"):
        """交出成果：照片分進各商品的資料夾（不確定的放「交給人看」），加一份 Excel 打得開的分類清單，打包成 zip。"""
        import csv
        import shutil
        r = self._sorted
        if os.path.exists(資料夾):
            shutil.rmtree(資料夾)
        rows, count = [], {}
        for i, ph in enumerate(photos):
            if i in r["samples"]:
                where, note = PRODUCT[self._box_truth[i]], "樣品"
            elif r["score"][i] >= r["門檻"]:
                where, note = PRODUCT[r["cats"][r["best"][i]]], "自動分好"
            else:
                where, note = "交給人看", "不像任何樣品"
            os.makedirs(os.path.join(資料夾, where), exist_ok=True)
            name = f"第{i + 1:03d}張.jpg"
            ph.save(os.path.join(資料夾, where, name), quality=90)
            rows.append([name, where, f"{float(r['score'][i]):.2f}", note])
            count[where] = count.get(where, 0) + 1
        with open(os.path.join(資料夾, "分類清單.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["照片", "分到", "相似度", "說明"])
            w.writerows(rows)
        shutil.make_archive(資料夾, "zip", 資料夾)
        print(f"✔ 已經把 {len(photos)} 張照片分進資料夾「{資料夾}」：")
        for k in [PRODUCT[c] for c in r["cats"]] + ["交給人看"]:
            print(f"  📁 {k}：{count.get(k, 0)} 張")
        print(f"✔ 分類清單：{資料夾}/分類清單.csv（Excel 打得開）")
        print("前 5 列：")
        for row in rows[:5]:
            print("  " + "｜".join(row))
        print(f"✔ 打包好了：{資料夾}.zip（左邊「檔案」圖示裡，按右鍵下載）")
        try:
            from google.colab import files
            files.download(f"{資料夾}.zip")
        except Exception:
            pass
        return count


    # ================= 1-4 =================
    def defect_masks(self):
        """阿珠圈出的瑕疵位置（遮罩）：和練習用的瑕疵照片一張對一張，True＝瑕疵的地方。"""
        from PIL import Image
        c, n = self._product, self._n_bad
        root = os.path.join(DATA_DIR, "visa_n2", c, "mask")
        fs = sorted(os.listdir(root))[:n]
        m = np.stack([np.array(Image.open(os.path.join(root, f)).convert("L").resize((224, 224))) > 0 for f in fs])
        print(f"✔ 瑕疵位置（遮罩）：{len(m)} 張，平均每張瑕疵只佔畫面的 {m.mean() * 100:.1f}%")
        return m[..., np.newaxis]

    def show(self, X, 標題, n=8, 說明=""):
        """看幾張照片（增強、合成後的樣子）。"""
        X = np.clip(np.asarray(X)[:n], 0, 255).astype("uint8")
        self._grid(list(X), [f"{標題} {i + 1}" for i in range(len(X))], cols=8, size=1.8, suptitle=說明)

    def transfer(self, X, y, 名稱, 遍數=10, 熱力圖=False):
        """1-3 的遷移學習（凍結的 MobileNetV2＋新的最後一層）：訓練、考試、記進成績單，傳回模型。"""
        import io
        import contextlib
        import keras
        from keras import layers
        from keras.applications import MobileNetV2
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        keras.utils.set_random_seed(94)
        full = MobileNetV2(weights="imagenet")
        if 熱力圖:      # 眼睛輸出 7×7 的特徵圖，才畫得出熱力圖
            base = keras.Model(full.input, full.get_layer("out_relu").output)
            base.trainable = False
            m = keras.Sequential([layers.Input((224, 224, 3)), layers.Rescaling(1 / 127.5, offset=-1), base,
                                  layers.GlobalAveragePooling2D(), layers.Dense(1, activation="sigmoid")])
        else:
            base = keras.Model(full.input, full.layers[-2].output)
            base.trainable = False
            m = keras.Sequential([layers.Input((224, 224, 3)), layers.Rescaling(1 / 127.5, offset=-1), base,
                                  layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        y = np.asarray(y)
        print(f"練習題：良品 {int((y == 0).sum())} 張＋瑕疵 {int((y == 1).sum())} 張，用 1-3 的遷移學習訓練 {遍數} 遍…")
        m.fit(np.asarray(X, "float32"), y, epochs=遍數, batch_size=16, verbose=0, callbacks=[self.fit_bar(遍數, 名稱)])
        with contextlib.redirect_stdout(io.StringIO()):
            acc, hit, false = self.exam(m, 0.5, show_wrong=False)
        print(f"考試：準確率 {acc:.2f}｜瑕疵 20 個抓到 {hit} 個｜誤報 {false} 個\n")
        self.scoreboard(名稱, acc, hit, false)
        self._model = m
        return m


    # ================= 1-5 =================
    def _cam(self, model, X):
        """Grad-CAM：算出 AI 判斷「瑕疵」時，照片上每個地方有多重要（0～1）。"""
        import tensorflow as tf
        from PIL import Image
        h = tf.constant(np.asarray(X, "float32"))
        with tf.GradientTape() as t:
            feats = None
            for ly in model.layers:
                h = ly(h)
                if len(h.shape) == 4:
                    feats = h
                    t.watch(feats)
            score = tf.reduce_sum(h[:, 0])
        g = t.gradient(score, feats).numpy()
        f = feats.numpy()
        cams = np.maximum((f * g.mean(axis=(1, 2), keepdims=True)).sum(-1), 0)
        out = []
        for c in cams:
            c = c / (c.max() + 1e-9)
            out.append(np.array(Image.fromarray(c.astype("float32")).resize((224, 224), Image.BILINEAR)))
        return np.stack(out)

    def heatmaps(self, model, 透明度=0.5, n=8, 標題="AI 看哪裡"):
        """熱力圖：考試題裡的瑕疵照片，紅色＝AI 最在意的地方，綠圈＝阿珠圈出的真正瑕疵。"""
        import matplotlib.pyplot as plt
        from PIL import Image
        X, y = self._exam
        idx = list(range(50, 50 + n))
        H = self._cam(model, X[idx])
        root = os.path.join(DATA_DIR, "visa_n2", self._product, "mask")
        allf = sorted(os.listdir(root))
        fs = [allf[j] for j in getattr(self, "_mask_idx", range(40, 60))[:n]] if self._n_bad == 40 and hasattr(self, "_mask_idx") else allf[40:40 + n]
        M = [np.array(Image.open(os.path.join(root, f)).convert("L").resize((224, 224))) > 0 for f in fs]
        show = getattr(self, "_exam_raw", X)
        fig, axes = plt.subplots(1, n, figsize=(n * 1.9, 2.3))
        for k, ax in enumerate(np.array(axes).reshape(-1)):
            ax.imshow(show[idx[k]].astype("uint8"))
            ax.imshow(H[k], cmap="jet", alpha=透明度, vmin=0, vmax=1)
            ax.contour(M[k], levels=[0.5], colors="lime", linewidths=1.2)
            ax.set_title(f"瑕疵 {k + 1}", fontsize=8)
            ax.axis("off")
        fig.suptitle(f"{標題}（紅＝AI 最在意、綠圈＝阿珠圈的瑕疵）", fontsize=11)
        plt.tight_layout(); plt.show()
        self._heat = (H, M)
        return H

    def brightness_judge(self, X, y):
        """只看「整張照片有多亮」一個數字，能當品檢員嗎？"""
        import matplotlib.pyplot as plt
        b = np.asarray(X).mean(axis=(1, 2, 3))
        y = np.asarray(y)
        best = max(((float(((b >= t) == y).mean()), float(t)) for t in np.unique(b)))
        Xe, ye = getattr(self, "_exam_raw", None), self._exam[1]
        be = (Xe if Xe is not None else self._exam[0]).mean(axis=(1, 2, 3))
        pred = (be >= best[1]).astype(int)
        acc = float((pred == ye).mean()); hit = int(((pred == 1) & (ye == 1)).sum()); false = int(((pred == 1) & (ye == 0)).sum())
        print(f"平均亮度：良品 {b[y == 0].mean():.0f}、瑕疵 {b[y == 1].mean():.0f}（0＝全黑、255＝全白）")
        print(f"規則：亮度 ≥ {best[1]:.1f} 就判瑕疵 → 練習題準確率 {best[0]:.2f}")
        print(f"考試：準確率 {acc:.2f}｜瑕疵 20 個抓到 {hit} 個｜誤報 {false} 個\n")
        fig, ax = plt.subplots(figsize=(6, 2.6))
        ax.hist(b[y == 0], bins=20, alpha=0.7, color="#388E3C", label="良品")
        ax.hist(b[y == 1], bins=20, alpha=0.7, color="#E53935", label="瑕疵")
        ax.axvline(best[1], color="black", ls="--")
        ax.set_xlabel("整張照片的平均亮度"); ax.set_ylabel("張數"); ax.legend()
        ax.set_title("只看亮度，良品和瑕疵分得開嗎？")
        plt.tight_layout(); plt.show()
        self.scoreboard("只看亮度（一個數字）", acc, hit, false)
        return acc, hit, false

    def exam_apply(self, 處理):
        """考試題也做同樣的處理（例如亮度調成一樣），才公平。"""
        if not hasattr(self, "_exam_raw"):
            self._exam_raw = self._exam[0]
        self._exam = (處理(self._exam_raw), self._exam[1])
        print("✔ 考試題也做了同樣的處理")

    def compare_heat(self, cnn, model, 看第幾張=1):
        """同一張瑕疵照片，兩個模型的熱力圖並排比一比。"""
        import matplotlib.pyplot as plt
        from PIL import Image
        i = 50 + 看第幾張 - 1
        raw = getattr(self, "_exam_raw", self._exam[0])
        root = os.path.join(DATA_DIR, "visa_n2", self._product, "mask")
        f = sorted(os.listdir(root))[40 + 看第幾張 - 1]
        m = np.array(Image.open(os.path.join(root, f)).convert("L").resize((224, 224))) > 0
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
        axes[0].imshow(raw[i].astype("uint8")); axes[0].contour(m, levels=[0.5], colors="lime"); axes[0].set_title("阿珠圈的瑕疵")
        for ax, mm, X, t in [(axes[1], cnn, raw, "1-2 的 CNN（原本照片）"), (axes[2], model, self._exam[0], "遷移學習（亮度一樣）")]:
            h = self._cam(mm, X[i:i + 1])[0]
            ax.imshow(raw[i].astype("uint8")); ax.imshow(h, cmap="jet", alpha=0.5, vmin=0, vmax=1)
            ax.contour(m, levels=[0.5], colors="lime"); ax.set_title(t, fontsize=9)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"考試題瑕疵第 {看第幾張} 張：AI 看哪裡？", fontsize=11)
        plt.tight_layout(); plt.show()


    # ================= 1-6 =================
    def good_photos(self, c="chewinggum", n_good=100):
        """只有良品：練習題只有良品；考試題照舊（良品 50＋瑕疵 20，先收起來）。"""
        good = self._imgs(c, "good", n_good)
        self._exam = (np.concatenate([self._imgs(c, "good", 50, 100), self._imgs(c, "bad", 20, 40)]),
                      np.r_[np.zeros(50), np.ones(20)].astype(int))
        self._product, self._n_bad = c, 0
        self.__dict__.pop("_exam_raw", None)
        self.__dict__.pop("_mask_idx", None)
        print(f"✔ 練習題：良品 {len(good)} 張（一張瑕疵照片也沒有）")
        print("✔ 考試題：良品 50 張＋瑕疵 20 張（先收起來，訓練時不給 AI 看）")
        self._grid([g.astype("uint8") for g in good[:8]], ["良品"] * 8, ["#388E3C"] * 8, cols=8, size=1.8,
                   suptitle=f"{PRODUCT[c]}：只有良品照片")
        return good

    def ae_check(self, ae, X_good):
        """自編碼器：重畫得越不像，越可能是瑕疵。門檻＝練習良品裡最大的重畫差距。"""
        e = ((ae.predict(self.small(self._exam[0]), verbose=0) - self.small(self._exam[0])) ** 2).mean(axis=(1, 2, 3))
        g = ((ae.predict(self.small(X_good), verbose=0) - self.small(X_good)) ** 2).mean(axis=(1, 2, 3))
        t = float(g.max())
        return self._judge(e, t, "自編碼器（重畫差距）")

    def _judge(self, score, t, 名稱):
        y = self._exam[1]
        pred = (score >= t).astype(int)
        acc = float((pred == y).mean()); hit = int(((pred == 1) & (y == 1)).sum()); false = int(((pred == 1) & (y == 0)).sum())
        print(f"門檻 {t:.3g}（分數 ≥ 門檻就判異常）")
        print(f"考試：準確率 {acc:.2f}｜瑕疵 20 個抓到 {hit} 個｜誤報 {false} 個\n")
        self.scoreboard(名稱, acc, hit, false)
        self._last = dict(p=score, pred=pred, y=y, 門檻=t)
        return acc, hit, false

    def eye(self):
        """1-1 前輩的眼睛：MobileNetV2 去掉最後一層，把照片變成 1280 個特徵數字。"""
        import keras
        from keras.applications import MobileNetV2
        full = MobileNetV2(weights="imagenet")
        e = keras.Model(full.input, full.layers[-2].output)
        return lambda X: e.predict(np.asarray(X, "float32") / 127.5 - 1, verbose=0)

    def odd_scores(self, 眼睛, X_good):
        """不像分數：和每一張良品比，最像的那一張有多遠。越大越不像正常。"""
        Fg = 眼睛(X_good)
        Fe = 眼睛(self._exam[0])
        Dg = np.linalg.norm(Fg[:, None] - Fg[None], axis=2)
        np.fill_diagonal(Dg, np.inf)
        self._good_score = Dg.min(1)
        self._exam_score = np.linalg.norm(Fe[:, None] - Fg[None], axis=2).min(1)
        print(f"✔ 良品練習題的不像分數：最小 {self._good_score.min():.1f}、中間 {np.median(self._good_score):.1f}、最大 {self._good_score.max():.1f}")
        return self._good_score

    def odd_judge(self, 門檻, 名稱=None):
        """用門檻判異常，畫出分數分布：綠＝良品、紅＝瑕疵（考試題）、黑線＝門檻。"""
        import matplotlib.pyplot as plt
        e, y = self._exam_score, self._exam[1]
        fig, ax = plt.subplots(figsize=(7, 2.8))
        bins = np.linspace(min(e.min(), self._good_score.min()), max(e.max(), self._good_score.max()), 30)
        ax.hist(e[y == 0], bins=bins, alpha=0.7, color="#388E3C", label="考試良品")
        ax.hist(e[y == 1], bins=bins, alpha=0.7, color="#E53935", label="考試瑕疵")
        ax.axvline(門檻, color="black", ls="--", label=f"門檻 {門檻:.1f}")
        ax.set_xlabel("不像分數（越大越不像良品）"); ax.set_ylabel("張數"); ax.legend(fontsize=8)
        ax.set_title("黑線右邊＝判成異常")
        plt.tight_layout(); plt.show()
        return self._judge(e, 門檻, 名稱 or f"只學良品（門檻{門檻:.1f}）")

    def export_odd(self, 檔名="口香糖異常清單"):
        """交出成果：異常清單（每一張的不像分數、判定）＋被抓出來的照片，打包成 zip。"""
        import csv
        import shutil
        from PIL import Image
        r = self._last
        if os.path.exists(檔名):
            shutil.rmtree(檔名)
        os.makedirs(os.path.join(檔名, "異常照片"), exist_ok=True)
        name = PRODUCT[self._product]
        with open(os.path.join(檔名, "異常清單.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["編號", "AI 判定", "不像分數", "門檻"])
            for i, (pp, pr) in enumerate(zip(r["p"], r["pred"])):
                w.writerow([f"{name}{i + 1:03d}", "異常" if pr else "正常", f"{pp:.2f}", f"{r['門檻']:.2f}"])
                if pr:
                    Image.fromarray(self._exam[0][i].astype("uint8")).save(os.path.join(檔名, "異常照片", f"{name}{i + 1:03d}.jpg"))
        shutil.make_archive(檔名, "zip", 檔名)
        n = int(r["pred"].sum())
        print(f"✔ 異常清單：{檔名}/異常清單.csv（{len(r['p'])} 筆，Excel 打得開）")
        print(f"✔ 判成異常的照片：{n} 張，放在 {檔名}/異常照片/")
        print(f"✔ 打包好了：{檔名}.zip（左邊「檔案」圖示裡，按右鍵下載）")
        try:
            from google.colab import files
            files.download(f"{檔名}.zip")
        except Exception:
            pass
        return n


    # ================= 作業 1 =================
    CH1 = [("N2C1U1", "1-1 商品種類分不清？現成 AI 模型先分類"), ("N2C1U2", "1-2 好壞全靠人眼？CNN 幫你判瑕疵"),
           ("N2C1U3", "1-3 新品又要重教？遷移學習快速學會"), ("N2C1U4", "1-4 瑕疵照片太少？增強合成變出樣本"),
           ("N2C1U5", "1-5 AI 說不良卻不說哪？熱力圖指出來"), ("N2C1U6", "1-6 只有良品照片？學會正常就能抓異常")]

    def gate(self):
        """作業閘門：檢查第 1 章每一節有沒有完成（沒完成也可以先寫作業，只是提醒）。"""
        print("🚪 第 1 章進度檢查")
        left = 0
        for u, name in self.CH1:
            n = sum(1 for k in self.prog if k.startswith(u + "-"))
            ok = f"{u}-09" in self.prog
            left += not ok
            print(f"  {'✔' if ok else '□'} {name}（完成 {n} 項）")
        print("\n🎉 第 1 章全部完成，開始寫作業！" if left == 0 else
              f"\n還有 {left} 節沒完成。可以先寫作業，但建議回去補完，報告卡的學習歷程才會完整。")
        return left

    def homework_photos(self, c="pcb1"):
        """作業照片：良品、瑕疵各自打亂後再分練習題和考試題（不讓前後拍的照片偷偷不一樣）。"""
        good, bad = self._imgs(c, "good", 150), self._imgs(c, "bad", 60)
        r = np.random.default_rng(94)
        gi, bi = r.permutation(150), r.permutation(60)
        X = np.concatenate([good[gi[:100]], bad[bi[:40]]])
        self._exam = (np.concatenate([good[gi[100:]], bad[bi[40:]]]), np.r_[np.zeros(50), np.ones(20)].astype(int))
        self._product, self._n_bad = c, 40
        self._mask_idx = bi[40:]
        self.__dict__.pop("_exam_raw", None)
        print(f"✔ {PRODUCT[c]}：練習題 良品 100＋瑕疵 40；考試題 良品 50＋瑕疵 20（先收起來）")
        self._grid([X[i].astype("uint8") for i in [0, 1, 2, 3, 100, 101, 102, 103]], ["良品"] * 4 + ["瑕疵"] * 4,
                   ["#388E3C"] * 4 + ["#E53935"] * 4, cols=8, size=1.8, suptitle=f"{PRODUCT[c]}：前四張良品、後四張瑕疵")
        return X, 100, 40

    def report_card(self, 我的選擇, 檔名="品檢報告卡"):
        """品檢報告卡（PDF）：第 1 頁成績單＋熱力圖，第 2 頁學習歷程。"""
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        board = sorted(getattr(self, "_board", []), key=lambda r: (-r[2], r[3]))
        H, M = getattr(self, "_heat", (None, None))
        who = self.persona + (f"｜{self.nick}" if self.nick else "")
        with PdfPages(f"{檔名}.pdf") as pdf:
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.5, 0.95, "AI 照片品檢報告卡", ha="center", fontsize=22, weight="bold")
            fig.text(0.5, 0.92, f"{COURSE}｜作業 1｜{who}｜{time.strftime('%Y-%m-%d')}", ha="center", fontsize=9)
            fig.text(0.08, 0.87, f"商品：{PRODUCT[self._product]}　考試題：良品 50＋瑕疵 20", fontsize=12)
            fig.text(0.08, 0.84, f"我選的做法：{我的選擇}", fontsize=12, color="#1565C0", weight="bold")
            ax = fig.add_axes([0.08, 0.55, 0.84, 0.26]); ax.axis("off")
            rows = [[n, f"{a:.2f}", f"{h}/20", f"{f}"] for n, a, h, f in board]
            tb = ax.table(cellText=rows, colLabels=["做法", "準確率", "抓到瑕疵", "誤報"], loc="upper center", cellLoc="center")
            tb.scale(1, 1.6); tb.set_fontsize(10)
            for (i, j), cell in tb.get_celld().items():
                if i > 0 and rows[i - 1][0] == 我的選擇:
                    cell.set_facecolor("#E3F2FD")
            if H is not None:
                raw = getattr(self, "_exam_raw", self._exam[0])
                for k in range(min(4, len(H))):
                    a = fig.add_axes([0.08 + k * 0.215, 0.3, 0.2, 0.2])
                    a.imshow(raw[50 + k].astype("uint8")); a.imshow(H[k], cmap="jet", alpha=0.5, vmin=0, vmax=1)
                    a.contour(M[k], levels=[0.5], colors="lime"); a.axis("off"); a.set_title(f"瑕疵 {k + 1}", fontsize=8)
                fig.text(0.08, 0.27, "熱力圖：紅＝AI 最在意、綠圈＝真正的瑕疵", fontsize=9)
            fig.text(0.08, 0.06, ATTRIBUTION, fontsize=6, wrap=True)
            fig.text(0.92, 0.03, BRAND, fontsize=7, ha="right", color="gray")
            pdf.savefig(fig); plt.close(fig)
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.5, 0.95, "第 1 章學習歷程", ha="center", fontsize=20, weight="bold")
            y = 0.89
            for u, name in self.CH1 + [("N2C1HW", "作業 1 打造我的 AI 照片品檢站")]:
                recs = [v for k, v in self.prog.items() if k.startswith(u + "-")]
                first = min((r["first"] for r in recs), default="（還沒做）")
                note = self.prog.get(f"{u}-09" if u != "N2C1HW" else "N2C1HW-08", {}).get("value", "")
                fig.text(0.08, y, name, fontsize=11, weight="bold")
                fig.text(0.08, y - 0.022, f"學習日期：{first[:10]}　完成 {len(recs)} 項", fontsize=9, color="gray")
                fig.text(0.08, y - 0.045, "我的發現：" + (note[:60] + ("…" if len(note) > 60 else "") if note else "（還沒寫）"), fontsize=9)
                y -= 0.11
            fig.text(0.92, 0.03, BRAND, fontsize=7, ha="right", color="gray")
            pdf.savefig(fig); plt.close(fig)
        print(f"✔ 品檢報告卡：{檔名}.pdf（2 頁：成績單＋熱力圖、學習歷程）")
        try:
            from google.colab import files
            files.download(f"{檔名}.pdf")
        except Exception:
            pass
        return f"{檔名}.pdf"


    # ================= 第 2 章：影片 =================
    VIDEO_URL = "https://github.com/94ai-001/n2-data/releases/download/v2/video_n2_v1.zip"

    def video_dir(self):
        """課程影片：第一次自動下載，之後直接用。"""
        root = os.path.join(DATA_DIR, "video_n2")
        if not os.path.exists(os.path.join(root, "README.txt")):
            os.makedirs(DATA_DIR, exist_ok=True)
            z = os.path.join(DATA_DIR, "video_n2_v1.zip")
            print("⏳ 第一次使用：下載課程影片…")
            urllib.request.urlretrieve(self.VIDEO_URL, z)
            with zipfile.ZipFile(z) as f:
                f.extractall(DATA_DIR)
            os.remove(z)
        return root

    def video(self, 名稱):
        """讀影片：傳回 (所有畫格, 每秒幾格)。畫格是 numpy 陣列（格數, 高, 寬, 3），顏色 RGB。"""
        import cv2
        path = 名稱 if os.path.exists(名稱) else os.path.join(self.video_dir(), 名稱)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 15
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        if not frames:
            print(f"⚠ 讀不到任何畫格：{os.path.basename(path)}（檔案壞了，或寫入時畫面大小不對）")
            return np.zeros((0, 1, 1, 3), np.uint8), fps
        frames = np.stack(frames)
        print(f"✔ {os.path.basename(path)}：{len(frames)} 格、每秒 {fps:.0f} 格、長度 {len(frames) / fps:.1f} 秒、畫面 {frames.shape[2]}×{frames.shape[1]}")
        return frames, fps

    def show_frames(self, frames, fps, 秒數清單, 標題=""):
        """看影片裡幾個時間點的畫面。"""
        if len(frames) == 0:
            print("⚠ 影片沒有任何畫格，沒辦法顯示。請回到上一步檢查。")
            return
        idx = [min(int(s * fps), len(frames) - 1) for s in 秒數清單]
        self._grid([frames[i] for i in idx], [f"{s:.1f} 秒" for s in 秒數清單], cols=len(idx), size=2.4, suptitle=標題)

    def timeline(self, fps, 答案卷=None, 偵測=None, 長度=None, 標題="時間軸"):
        """時間軸：上排答案卷（哪幾秒真的壞了）、下排程式抓到的。"""
        import matplotlib.pyplot as plt
        colors = {"黑畫面": "#212121", "模糊": "#1E88E5", "雜訊": "#8E24AA", "花屏": "#E65100", "雜訊花屏": "#AB47BC", "瑕疵品": "#E53935", "異常": "#E53935"}
        fig, ax = plt.subplots(figsize=(9, 1.8 if 偵測 is None else 2.4))
        rows = [("答案卷", 答案卷 or [])] + ([("程式抓到", 偵測)] if 偵測 is not None else [])
        for r, (name, segs) in enumerate(rows):
            for s in segs:
                ax.broken_barh([(s["開始"], max(s["結束"] - s["開始"], 0.15))], (len(rows) - 1 - r - 0.35, 0.7),
                               color=colors.get(s.get("種類", ""), "#757575"))
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for n, _ in rows][::-1])
        ax.set_xlim(0, 長度 or max([s["結束"] for _, segs in rows for s in segs] + [1]))
        ax.set_xlabel("秒"); ax.set_title(標題)
        hs = [plt.Rectangle((0, 0), 1, 1, color=c) for k, c in colors.items() if any(s.get("種類") == k for _, segs in rows for s in segs)]
        ls = [k for k, c in colors.items() if any(s.get("種類") == k for _, segs in rows for s in segs)]
        if hs:
            ax.legend(hs, ls, fontsize=7, loc="upper right", ncol=len(ls))
        plt.tight_layout(); plt.show()

    def segments(self, flags, fps, 種類="異常", 最少格數=1):
        """把每一格的 True/False 變成「從幾秒到幾秒」的段落；少於最少格數的段落不算。"""
        segs, start = [], None
        for i, v in enumerate(list(flags) + [False]):
            if v and start is None:
                start = i
            if not v and start is not None:
                if i - start >= 最少格數:
                    segs.append({"開始": round(start / fps, 2), "結束": round(i / fps, 2), "種類": 種類})
                start = None
        return segs

    def merge(self, 段落, 間隔=0.5):
        """同一種問題、間隔不到幾秒的段落合成一段（報告比較好讀）。"""
        out = []
        for s in sorted(段落, key=lambda s: (s["種類"], s["開始"])):
            if out and out[-1]["種類"] == s["種類"] and s["開始"] - out[-1]["結束"] < 間隔:
                out[-1]["結束"] = max(out[-1]["結束"], s["結束"])
            else:
                out.append(dict(s))
        return sorted(out, key=lambda s: s["開始"])

    def score_segments(self, 答案卷, 偵測, 名稱="", 種類=None):
        """對答案：答案卷的每一段有沒有被抓到（時間有重疊就算）；誤報秒數＝抓到、但答案卷沒有壞的秒數。"""
        ans = [a for a in 答案卷 if 種類 is None or a["種類"] == 種類]
        hit = sum(any(d["開始"] < a["結束"] and a["開始"] < d["結束"] for d in 偵測) for a in ans)
        false = 0.0
        for d in 偵測:
            cut = sum(max(0, min(d["結束"], a["結束"]) - max(d["開始"], a["開始"])) for a in ans)
            false += max(0, d["結束"] - d["開始"] - cut)
        false = round(false, 1)
        print(f"📋 對答案：{種類 or '壞掉的段落'} {len(ans)} 段，抓到 {hit} 段；誤報 {false} 秒（沒壞卻被說壞）")
        self._seg_board = [r for r in getattr(self, "_seg_board", []) if r[0] != 名稱] + [(名稱, len(ans), hit, false)]
        import unicodedata
        pad = lambda t, w: t + " " * max(0, w - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in t))
        print("\n📊 影片成績單（同一支影片、同一份答案卷）")
        print("  " + pad("做法", 26) + "抓到幾段   誤報秒數")
        for n, na, h, f in self._seg_board:
            print("  " + pad(n, 26) + f"{h:>3}/{na:<5}  {f:>6}")
        return hit, false

    # ================= 2-1 做壞片 =================
    def playlist(self, 名稱清單):
        """看板播放清單：好幾支廣告片接在一起。"""
        import io
        import contextlib
        parts = []
        with contextlib.redirect_stdout(io.StringIO()):
            for n in 名稱清單:
                f, fps = self.video(n)
                parts.append(f)
        frames = np.concatenate(parts)
        print(f"✔ 看板播放清單：{'＋'.join(名稱清單)}，共 {len(frames)} 格、{len(frames) / fps:.1f} 秒")
        return frames, fps

    def make_bad(self, frames, fps, 壞法, 段數=6, 種子=94, 秒數範圍=(1.0, 2.0)):
        """在影片裡隨機挑幾段弄壞，傳回（壞片, 答案卷）。答案卷：每一段從幾秒到幾秒、哪一種壞法。"""
        rng = np.random.default_rng(種子)
        bad = frames.copy()
        names = list(壞法)
        n = len(frames)
        ans, used = [], np.zeros(n, bool)
        tries = 0
        while len(ans) < 段數 and tries < 500:
            tries += 1
            L = int(rng.uniform(*秒數範圍) * fps)
            s = int(rng.integers(int(fps), n - L - int(fps)))
            if used[max(0, s - int(fps)):s + L + int(fps)].any():
                continue
            kind = names[len(ans) % len(names)]
            used[s:s + L] = True
            for i in range(s, s + L):
                bad[i] = 壞法[kind](frames[i])
            ans.append({"開始": round(s / fps, 2), "結束": round((s + L) / fps, 2), "種類": kind})
        ans.sort(key=lambda a: a["開始"])
        print(f"✔ 弄壞了 {len(ans)} 段：" + "、".join(f"{a['種類']} {a['開始']:.1f}～{a['結束']:.1f} 秒" for a in ans))
        return bad, ans

    def save_answers(self, 答案卷, 檔名):
        import csv
        with open(檔名, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["開始秒數", "結束秒數", "種類"])
            for a in 答案卷:
                w.writerow([a["開始"], a["結束"], a["種類"]])
        print(f"✔ 答案卷：{檔名}（{len(答案卷)} 段，Excel 打得開）")

    def write_video(self, 檔名, frames, fps):
        """寫出影片（2-1 學過的 VideoWriter，畫面大小要給 寬, 高）。"""
        import cv2
        h, w = frames.shape[1:3]
        vw = cv2.VideoWriter(檔名, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()

    def bad_video(self, 種子=94, 清單=("ad_candle.mp4", "ad_candle_night.mp4", "ad_nuts.mp4"), 段數=8, 種類=("黑畫面", "模糊", "雜訊", "花屏")):
        """第 2 章共用：做一支有答案卷的壞片（黑畫面、模糊、雜訊、花屏各幾段）。"""
        import io
        import contextlib
        import cv2
        rng = np.random.default_rng(種子 + 1000)
        def glitch(f):
            g = f.copy()
            h, w = g.shape[:2]
            for _ in range(12):
                y, x = int(rng.integers(0, h - 40)), int(rng.integers(0, w - 80))
                g[y:y + 40, x:x + 80] = rng.integers(0, 255, 3)
            return g
        壞法 = {"黑畫面": lambda f: (f * 0.02).astype(np.uint8),
               "模糊": lambda f: cv2.GaussianBlur(f, (21, 21), 0),
               "雜訊": lambda f: np.clip(f + rng.normal(0, 40, f.shape), 0, 255).astype(np.uint8),
               "花屏": glitch}
        with contextlib.redirect_stdout(io.StringIO()):
            frames, fps = self.playlist(list(清單))
            bad, ans = self.make_bad(frames, fps, {k: 壞法[k] for k in 種類}, 段數, 種子)
        print(f"✔ 看板影片（種子 {種子}）：{len(bad) / fps:.1f} 秒，答案卷 {len(ans)} 段（先收起來）")
        self._bad = (bad, fps, ans)
        return bad, fps, ans


    # ================= 2-2～2-4 共用 =================
    def plot_signal(self, 值, fps, 門檻=None, 答案卷=None, 標題="", y名稱="", 種類=None, 比較="低於"):
        """畫每一格的數值曲線：灰底＝答案卷壞掉的段落、紅虛線＝門檻。"""
        import matplotlib.pyplot as plt
        t = np.arange(len(值)) / fps
        fig, ax = plt.subplots(figsize=(9, 2.6))
        for a in 答案卷 or []:
            if 種類 is None or a["種類"] == 種類:
                ax.axvspan(a["開始"], a["結束"], color="#FFCDD2", label="答案卷：壞掉的段落")
        ax.plot(t, 值, color="#1565C0", lw=1.2)
        if 門檻 is not None:
            ax.axhline(門檻, color="#E53935", ls="--", label=f"門檻 {門檻}（{比較}就判壞）")
        h, l = ax.get_legend_handles_labels()
        u = dict(zip(l, h))
        ax.legend(u.values(), u.keys(), fontsize=7, loc="upper right")
        ax.set_xlabel("秒"); ax.set_ylabel(y名稱); ax.set_title(標題)
        plt.tight_layout(); plt.show()

    def frame_labels(self, n, fps, 答案卷, 類別=("正常", "雜訊", "花屏")):
        """每一格的標準答案（0＝正常、1＝雜訊、2＝花屏）。"""
        y = np.zeros(n, int)
        for a in 答案卷:
            if a["種類"] in 類別:
                y[int(round(a["開始"] * fps)):int(round(a["結束"] * fps))] = 類別.index(a["種類"])
        return y

    def small(self, X, size=128):
        """縮小畫面（自編碼器、逐格 CNN 用）；顏色 0～1。"""
        from PIL import Image
        return np.stack([np.array(Image.fromarray(np.asarray(x).astype("uint8")).resize((size, size)), "float32") for x in X]) / 255

    def frame_exam(self, model, X, y, 名稱, 類別=("正常", "雜訊", "花屏")):
        """逐格考試：每一類答對幾成。"""
        p = model.predict(X, verbose=0).argmax(1)
        acc = float((p == y).mean())
        per = [float(((p == k) & (y == k)).sum() / max((y == k).sum(), 1)) for k in range(len(類別))]
        print(f"考試：{len(y)} 格，準確率 {acc:.2f}｜" + "、".join(f"{c}答對 {v:.2f}" for c, v in zip(類別, per)))
        self._fboard = [r for r in getattr(self, "_fboard", []) if r[0] != 名稱] + [(名稱, acc, per)]
        import unicodedata
        pad = lambda t, w: t + " " * max(0, w - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in t))
        print("\n📊 逐格成績單")
        print("  " + pad("做法", 30) + "準確率  " + "  ".join(類別))
        for n, a, pp in self._fboard:
            print("  " + pad(n, 30) + f"{a:>5.2f}   " + "  ".join(f"{v:>4.2f}" for v in pp))
        return acc, per, p

    # ================= 2-5 實景 =================
    def real_conveyor(self, 眼睛, 正常秒數=15, 冷卻秒數=2.0, 每幾格=3):
        """實拍咖啡產線（已模糊商標）：前幾秒當「正常」，之後每一格算不像分數，超過門檻就報警。"""
        import io
        import contextlib
        import matplotlib.pyplot as plt
        with contextlib.redirect_stdout(io.StringIO()):
            F, fps = self.video("conveyor_coffee.mp4")
        F = F[::每幾格]
        t = np.arange(len(F)) * 每幾格 / fps
        from PIL import Image
        E = 眼睛(np.stack([np.array(Image.fromarray(f).resize((224, 224))) for f in F]))
        n = t < 正常秒數
        Dg = np.linalg.norm(E[n][:, None] - E[n][None], axis=2)
        np.fill_diagonal(Dg, np.inf)
        thr = float(Dg.min(1).max())
        s = np.linalg.norm(E[:, None] - E[n][None], axis=2).min(1)
        s[n] = Dg.min(1)                                   # 正常範例：和其他範例比
        alarms, last = [], -99
        for i in np.where((s > thr) & ~n)[0]:
            if t[i] - last >= 冷卻秒數:
                alarms.append(i); last = t[i]
        print(f"✔ 實拍產線 {t[-1]:.0f} 秒；前 {正常秒數} 秒當正常，門檻＝正常裡最不像的分數 {thr:.1f}")
        print(f"✔ 報警 {len(alarms)} 次：" + "、".join(f"{t[i]:.1f} 秒" for i in alarms))
        fig, ax = plt.subplots(figsize=(9, 2.4))
        ax.axvspan(0, 正常秒數, color="#C8E6C9", label="當作正常的範例")
        ax.plot(t, s, color="#1565C0"); ax.axhline(thr, color="#E53935", ls="--", label="門檻")
        for i in alarms:
            ax.axvline(t[i], color="#E53935", lw=2)
        ax.set_xlabel("秒"); ax.set_ylabel("不像分數"); ax.legend(fontsize=7); ax.set_title("實拍產線：不像分數")
        plt.tight_layout(); plt.show()
        if alarms:
            self._grid([F[i] for i in alarms[:6]], [f"報警 {t[i]:.1f} 秒" for i in alarms[:6]], cols=min(len(alarms), 6), size=3,
                       suptitle="報警的畫面：請人看一眼")
        return [round(float(t[i]), 1) for i in alarms]


    # ================= 2-6 QC 報告 =================
    def qc_report(self, 段落, frames, fps, 答案卷=None, 每種最多幾張=None, 檔名="QC報告", 標題="看板影片 QC 報告", 歷程=False):
        """一鍵產出 QC 報告：時間軸＋統計表＋截圖，存成 PNG 和 PDF。每種最多幾張＝None 時，每一段都放截圖。"""
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        kinds = ["黑畫面", "模糊", "雜訊花屏"] + [k for k in ("雜訊", "花屏") if any(s["種類"] == k for s in 段落)]
        colors = {"黑畫面": "#212121", "模糊": "#1E88E5", "雜訊": "#8E24AA", "花屏": "#E65100", "雜訊花屏": "#8E24AA"}
        L = len(frames) / fps
        pick = []
        for k in kinds:
            segs = sorted([s for s in 段落 if s["種類"] == k], key=lambda s: -(s["結束"] - s["開始"]))
            pick += segs if 每種最多幾張 is None else segs[:每種最多幾張]
        pick.sort(key=lambda s: s["開始"])
        rows = (len(pick) + 3) // 4
        pages = []
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.5, 0.95, 標題, ha="center", fontsize=20, weight="bold")
        fig.text(0.5, 0.925, f"影片長度 {L:.1f} 秒｜{time.strftime('%Y-%m-%d %H:%M')}｜{BRAND}", ha="center", fontsize=8, color="gray")
        tot = sum(s["結束"] - s["開始"] for s in 段落)
        fig.text(0.08, 0.88, f"結論：發現 {len(段落)} 段問題，共 {tot:.1f} 秒（佔 {tot / L * 100:.0f}%）", fontsize=13, weight="bold",
                 color="#C62828" if 段落 else "#2E7D32")
        ax = fig.add_axes([0.08, 0.76, 0.84, 0.08])
        for s in 段落:
            ax.broken_barh([(s["開始"], max(s["結束"] - s["開始"], 0.15))], (0, 1), color=colors.get(s["種類"], "gray"))
        ax.set_xlim(0, L); ax.set_yticks([]); ax.set_xlabel("秒"); ax.set_title("時間軸", fontsize=10)
        ax2 = fig.add_axes([0.08, 0.6, 0.84, 0.12]); ax2.axis("off")
        cnt = [[k, str(sum(s["種類"] == k for s in 段落)), f"{sum(s['結束'] - s['開始'] for s in 段落 if s['種類'] == k):.1f}"] for k in kinds]
        tb = ax2.table(cellText=cnt, colLabels=["問題", "幾段", "幾秒"], loc="center", cellLoc="center")
        tb.scale(1, 1.4)
        for i, k in enumerate(kinds, 1):
            tb[(i, 0)].set_text_props(color=colors[k], weight="bold")
        y0, n_on_page = 0.55, 0
        for i, s in enumerate(pick):
            if n_on_page == 12 or (n_on_page == 8 and len(pages) == 0):
                pages.append(fig)
                fig = plt.figure(figsize=(8.27, 11.69)); y0, n_on_page = 0.92, 0
            r, c = divmod(n_on_page, 4)
            a = fig.add_axes([0.06 + c * 0.225, y0 - (r + 1) * 0.2, 0.21, 0.17])
            a.imshow(frames[min(int((s["開始"] + s["結束"]) / 2 * fps), len(frames) - 1)])
            a.set_title(f"{s['種類']} {s['開始']:.1f}～{s['結束']:.1f} 秒", fontsize=7, color=colors.get(s["種類"], "black"))
            a.axis("off")
            n_on_page += 1
        pages.append(fig)
        if 歷程:
            pages.append(self._history_fig())
        with PdfPages(f"{檔名}.pdf") as pdf:
            for f in pages:
                pdf.savefig(f)
        pages[0].savefig(f"{檔名}_第1頁.png", dpi=80)
        for f in pages:
            plt.close(f)
        from IPython.display import Image as _I, display
        try:
            display(_I(f"{檔名}_第1頁.png"))
        except Exception:
            pass
        print(f"✔ {檔名}.pdf：{len(pages)} 頁、截圖 {len(pick)} 張（第 1 頁另存 {檔名}_第1頁.png）")
        if 答案卷 is not None:
            答案卷 = [dict(a, 種類="雜訊花屏") if a["種類"] in ("雜訊", "花屏") else a for a in 答案卷]
            hit = sum(any(d["開始"] < a["結束"] and a["開始"] < d["結束"] for d in 段落) for a in 答案卷)
            print(f"   和答案卷比：壞掉 {len(答案卷)} 段，抓到 {hit} 段")
        try:
            from google.colab import files
            files.download(f"{檔名}.pdf")
        except Exception:
            pass
        return len(pages)

    CH2 = [("N2C2U1", "2-1 瑕疵影片哪裡找？程式自己做壞片"), ("N2C2U2", "2-2 黑畫面老是漏看？亮度門檻秒抓"),
           ("N2C2U3", "2-3 畫面突然變糊？模糊度自動偵測"), ("N2C2U4", "2-4 雜訊花屏分不清？CNN 逐格判好壞"),
           ("N2C2U5", "2-5 輸送帶看到眼花？逐格抓出瑕疵品"), ("N2C2U6", "2-6 品檢單還在手寫？一鍵產出 QC 報告")]

    def gate2(self):
        """作業 2 閘門：檢查第 2 章每一節有沒有完成。"""
        print("🚪 第 2 章進度檢查")
        left = 0
        for u, name in self.CH2:
            ok = f"{u}-09" in self.prog
            left += not ok
            print(f"  {'✔' if ok else '□'} {name}（完成 {sum(1 for k in self.prog if k.startswith(u + '-'))} 項）")
        print("\n🎉 第 2 章全部完成，開始寫作業！" if left == 0 else
              f"\n還有 {left} 節沒完成。可以先寫作業，但報告卡的學習歷程會缺一塊。")
        return left

    def _history_fig(self, 章=2):
        """學習歷程頁（PDF 一頁），接在 QC 報告後面。"""
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        units = self.CH2 + [("N2C2HW", "作業 2 打造我的影片 QC 小幫手")]
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.5, 0.95, f"第 {章} 章學習歷程｜{self.persona}" + (f"｜{self.nick}" if self.nick else ""), ha="center", fontsize=18, weight="bold")
        y = 0.89
        for u, name in units:
            recs = [v for k, v in self.prog.items() if k.startswith(u + "-")]
            first = min((r["first"] for r in recs), default="（還沒做）")
            note = self.prog.get(f"{u}-09" if u != "N2C2HW" else "N2C2HW-08", {}).get("value", "")
            fig.text(0.08, y, name, fontsize=11, weight="bold")
            fig.text(0.08, y - 0.022, f"學習日期：{first[:10]}　完成 {len(recs)} 項", fontsize=9, color="gray")
            fig.text(0.08, y - 0.045, "我的發現：" + ((note[:60] + ("…" if len(note) > 60 else "")) if note else "（還沒寫）"), fontsize=9)
            y -= 0.11
        fig.text(0.08, 0.05, "影片素材：Pexels（Vlada Karpovich、ARGA、Taka Soyama），Pexels License；本課程裁切、縮小、模糊後使用。", fontsize=6)
        fig.text(0.92, 0.03, BRAND, fontsize=7, ha="right", color="gray")
        return fig

    # ================= 2-5 =================
    STATION = (68, 292, 206, 430)        # 檢查框：上、下、左、右（像素）

    def conveyor(self, 名稱="conveyor_candle"):
        """輸送帶影片＋感測器（每一格亮或不亮）＋答案卷（每件商品是良品還是瑕疵、幾秒到檢查框）。"""
        import csv
        import cv2
        frames, fps = self.video(名稱 + ".mp4")
        d = self.video_dir() if not os.path.exists(名稱 + ".mp4") else "."
        with open(os.path.join(d, 名稱 + "_感測器.csv"), encoding="utf-8-sig") as f:
            sensor = np.array([int(r["感測器"]) for r in csv.DictReader(f)])
        with open(os.path.join(d, 名稱 + ".csv"), encoding="utf-8-sig") as f:
            self._conv_ans = [dict(編號=int(r["編號"]), 答案=r["答案"], 秒數=float(r["到檢查框秒數"])) for r in csv.DictReader(f)]
        n_bad = sum(a["答案"] == "瑕疵" for a in self._conv_ans)
        print(f"✔ 感測器：{int(sensor.sum())} 格亮燈（商品到檢查框時才亮）")
        print(f"✔ 答案卷：{len(self._conv_ans)} 件商品，其中瑕疵 {n_bad} 件（先收起來，最後才對答案）")
        t, b, l, r = self.STATION
        k = int(np.argmax(sensor))
        show = frames[k].copy()
        cv2.rectangle(show, (l, t), (r, b), (255, 214, 0), 3)
        self._grid([frames[0], show], ["開始", f"{k / fps:.1f} 秒：商品到檢查框，感測器亮"], cols=2, size=4, suptitle="輸送帶（黃框＝檢查框）")
        self._conv = (frames, fps, sensor)
        return frames, fps, sensor

    def check_alarms(self, 報警, 名稱=""):
        """對答案：每件瑕疵品有沒有被報到（時間差 0.5 秒內）；報到良品的算誤報；同一件報好幾次的也算出來。"""
        bad = [a for a in self._conv_ans if a["答案"] == "瑕疵"]
        good = [a for a in self._conv_ans if a["答案"] == "良品"]
        near = lambda a: [r for r in 報警 if abs(r["秒數"] - a["秒數"]) < 0.5]
        hit = sum(bool(near(a)) for a in bad)
        false = sum(bool(near(a)) for a in good)
        repeat = sum(max(len(near(a)) - 1, 0) for a in self._conv_ans)
        print(f"📋 對答案：瑕疵品 {len(bad)} 件，抓到 {hit} 件；良品被誤報 {false} 件")
        print(f"   報警 {len(報警)} 次，其中同一件商品重複報 {repeat} 次")
        frames, fps, _ = self._conv
        self.timeline(fps, [{"開始": a["秒數"] - 0.3, "結束": a["秒數"] + 0.3, "種類": "瑕疵品"} for a in bad],
                      [{"開始": r["秒數"] - 0.3, "結束": r["秒數"] + 0.3, "種類": "瑕疵品"} for r in 報警],
                      len(frames) / fps, "輸送帶時間軸（上：答案卷的瑕疵品、下：AI 報警）")
        self._vboard = [r for r in getattr(self, "_vboard", []) if r[0] != 名稱] + [(名稱, len(bad), hit, false, repeat, len(報警))]
        import unicodedata
        pad = lambda t, w: t + " " * max(0, w - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in t))
        print("\n📊 輸送帶成績單（同一支影片）")
        print("  " + pad("做法", 24) + "抓到瑕疵品  誤報  重複報  報警次數")
        for n, nb, h, fa, rp, tot in self._vboard:
            print("  " + pad(n, 24) + f"{h:>4}/{nb:<5} {fa:>4}  {rp:>5}  {tot:>6}")
        return hit, false, repeat

    def export_alarms(self, 報警, 檔名="輸送帶瑕疵清單"):
        """交出成果：瑕疵品出現時間清單（CSV）＋每一次報警的截圖，打包成 zip。"""
        import csv
        import shutil
        from PIL import Image
        frames, fps, _ = self._conv
        if os.path.exists(檔名):
            shutil.rmtree(檔名)
        os.makedirs(os.path.join(檔名, "截圖"))
        with open(os.path.join(檔名, "瑕疵清單.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["第幾次報警", "影片秒數", "瑕疵分數", "截圖"])
            for i, r in enumerate(報警, 1):
                name = f"報警{i:02d}_{r['秒數']:.1f}秒.jpg"
                Image.fromarray(frames[int(round(r["秒數"] * fps))]).save(os.path.join(檔名, "截圖", name), quality=90)
                w.writerow([i, f"{r['秒數']:.1f}", f"{r['分數']:.2f}", name])
        shutil.make_archive(檔名, "zip", 檔名)
        print(f"✔ 瑕疵清單：{檔名}/瑕疵清單.csv（{len(報警)} 筆，Excel 打得開）＋{len(報警)} 張截圖")
        print(f"✔ 打包好了：{檔名}.zip（左邊「檔案」圖示裡，按右鍵下載）")
        try:
            from google.colab import files
            files.download(f"{檔名}.zip")
        except Exception:
            pass
        return len(報警)

    # ================= 共用：訓練進度條 =================
    def fit_bar(self, 遍數, 名稱="訓練"):
        """Keras 訓練進度條（只用標準庫）：model.fit(..., verbose=0, callbacks=[ck.fit_bar(20, "腰果品檢")])"""
        import keras
        ck = self

        class _Bar(keras.callbacks.Callback):
            def on_train_begin(self, logs=None):
                self.t0 = time.time()

            def on_epoch_end(self, epoch, logs=None):
                n = epoch + 1
                used = time.time() - self.t0
                left = used / n * (遍數 - n)
                bar = "█" * int(20 * n / 遍數) + "░" * (20 - int(20 * n / 遍數))
                acc = (logs or {}).get("accuracy")
                show = f"準確率 {acc:.2f}" if acc is not None else f"重畫差距 {(logs or {}).get('loss', 0):.4f}"
                print(f"\r⏳ {名稱} {bar} {n}/{遍數} 遍｜{show}｜還要約 {int(left // 60)}:{int(left % 60):02d}  ",
                      end="", flush=True)

            def on_train_end(self, logs=None):
                print(f"\n✔ {名稱}完成，花了 {time.time() - self.t0:.0f} 秒")
        return _Bar()

    # ================= 1-2 =================
    def _imgs(self, c, kind, n, off=0, size=224):
        from PIL import Image
        root = os.path.join(DATA_DIR, "visa_n2", c, kind)
        fs = sorted(os.listdir(root))[off:off + n]
        return np.stack([np.array(Image.open(os.path.join(root, f)).convert("RGB").resize((size, size))) for f in fs]).astype("float32")

    def cashew_photos(self):
        """腰果品檢（1-2）：練習題（良品 100＋瑕疵 40，良品在前）、考試題另外留著（良品 50＋瑕疵 20）。"""
        return self.product_photos("cashew")

    def product_photos(self, c="cashew", n_good=100, n_bad=40):
        """品檢照片：練習題（良品在前、瑕疵在後）＋考試題（良品 50＋瑕疵 20，先收起來）。"""
        name = PRODUCT[c]
        good = self._imgs(c, "good", n_good)
        bad = self._imgs(c, "bad", n_bad)
        self._exam = (np.concatenate([self._imgs(c, "good", 50, 100), self._imgs(c, "bad", 20, 40)]),
                      np.r_[np.zeros(50), np.ones(20)].astype(int))
        self._product = c
        self._n_bad = n_bad
        self.__dict__.pop("_mask_idx", None)
        self.__dict__.pop("_exam_raw", None)
        X = np.concatenate([good, bad])
        print(f"✔ 練習題：良品 {len(good)} 張＋瑕疵 {len(bad)} 張（良品排在前面）")
        print(f"✔ 考試題：良品 50 張＋瑕疵 20 張（先收起來，訓練時不給 AI 看）")
        print("照片的形狀（張數, 高, 寬, 顏色）：", X.shape)
        show = [0, 1, 2, 3, n_good, n_good + 1, n_good + 2, n_good + 3]
        self._grid([X[i].astype("uint8") for i in show], ["良品"] * 4 + ["瑕疵"] * 4, ["#388E3C"] * 4 + ["#E53935"] * 4,
                   cols=8, size=1.8, suptitle=(f"{name}：上排良品、下排瑕疵（你看得出來哪裡壞嗎？）" if c == "cashew" else f"{name}：前四張良品、後四張瑕疵（你看得出來哪裡壞嗎？）"))
        return X, len(good), len(bad)

    def plot_history(self, h):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 2.6))
        ax.plot(range(1, len(h.history["accuracy"]) + 1), h.history["accuracy"], color="#1E88E5", marker="o", ms=3)
        ax.set_xlabel("訓練遍數"); ax.set_ylabel("練習題準確率"); ax.set_ylim(0, 1.05)
        ax.set_title("越練越準？")
        plt.tight_layout(); plt.show()

    def exam(self, model, 門檻=0.5, show_wrong=True):
        """用沒看過的考試題考 AI：準確率、抓到幾個瑕疵、誤報幾個。"""
        X, y = self._exam
        p = model.predict(X, verbose=0)[:, 0]
        pred = (p >= 門檻).astype(int)
        acc = float((pred == y).mean())
        hit = int(((pred == 1) & (y == 1)).sum())
        miss = int(((pred == 0) & (y == 1)).sum())
        false = int(((pred == 1) & (y == 0)).sum())
        ok = int(((pred == 0) & (y == 0)).sum())
        self._last = dict(p=p, pred=pred, y=y, 門檻=門檻)
        print(f"考試結果（門檻 {門檻}，分數 ≥ 門檻就判瑕疵）：")
        print(f"  準確率：{acc:.2f}（70 題答對 {hit + ok} 題）")
        print(f"  瑕疵 20 個，抓到 {hit} 個、漏掉 {miss} 個 → 抓到瑕疵的比例 {hit / 20:.2f}")
        print(f"  良品 50 個，誤報 {false} 個（好的被當成壞的）")
        print("\n          AI 說良品  AI 說瑕疵")
        print(f"  真的良品    {ok:>3}       {false:>3}")
        print(f"  真的瑕疵    {miss:>3}       {hit:>3}")
        if show_wrong:
            wrong = [i for i in range(len(y)) if pred[i] != y[i]][:8]
            if wrong:
                self._grid([X[i].astype("uint8") for i in wrong],
                           [("漏掉的瑕疵" if y[i] else "誤報的良品") + f"\n分數 {p[i]:.2f}" for i in wrong],
                           ["#E53935" if y[i] else "#E65100" for i in wrong], cols=8, size=1.8,
                           suptitle="答錯的照片（紅＝漏掉的瑕疵、橘＝誤報的良品）")
        return acc, hit, false

    def try_fewer(self, 瑕疵張數):
        """小挑戰：瑕疵練習照片只用幾張，再用遷移學習訓練一次，看成績掉多少。"""
        import io
        import contextlib
        import keras
        from keras import layers
        from keras.applications import MobileNetV2
        c = getattr(self, "_product", "candle")
        X = np.concatenate([self._imgs(c, "good", 100), self._imgs(c, "bad", 瑕疵張數)])
        y = np.r_[np.zeros(100), np.ones(瑕疵張數)]
        keras.utils.set_random_seed(94)
        full = MobileNetV2(weights="imagenet")
        base = keras.Model(full.input, full.layers[-2].output)
        base.trainable = False
        m = keras.Sequential([layers.Input((224, 224, 3)), layers.Rescaling(1 / 127.5, offset=-1), base,
                              layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        print(f"瑕疵練習照片只用 {瑕疵張數} 張，重新訓練一次（約 1 分鐘）…")
        m.fit(X, y, epochs=10, batch_size=16, verbose=0, callbacks=[self.fit_bar(10, "遷移學習")])
        with contextlib.redirect_stdout(io.StringIO()):
            acc, hit, false = self.exam(m, 0.5, show_wrong=False)
        self.scoreboard(f"遷移學習（瑕疵{瑕疵張數}張）", acc, hit, false)
        return acc, hit, false

    def scoreboard(self, 名稱, acc, hit, false):
        """成績單排行榜：同一份考試題，每一種做法加一列。"""
        self._board = [r for r in getattr(self, "_board", []) if r[0] != 名稱] + [(名稱, acc, hit, false)]
        import unicodedata
        def pad(t, w):
            return t + " " * max(0, w - sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in t))
        print("📊 成績單（同一份考試題：良品 50＋瑕疵 20）")
        print("  " + pad("做法", 24) + "準確率  抓到瑕疵  誤報")
        for n, a, h, f in sorted(self._board, key=lambda r: (-r[2], r[3])):
            print("  " + pad(n, 24) + f"{a:>5.2f}   {h:>3}/20   {f:>3}")

    def export_qc(self, model, 檔名="腰果品檢單"):
        """交出成果：品檢單（每一張的判定與分數）＋模型檔，打包成 zip。"""
        import csv
        import shutil
        r = self._last
        os.makedirs(檔名, exist_ok=True)
        with open(os.path.join(檔名, "品檢單.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["編號", "AI 判定", "瑕疵分數", "門檻", "要不要人工複檢"])
            for i, (pp, pr) in enumerate(zip(r["p"], r["pred"])):
                again = "要" if abs(pp - r["門檻"]) < 0.2 else ""
                w.writerow([f"{PRODUCT[getattr(self, '_product', 'cashew')]}{i + 1:03d}", "瑕疵" if pr else "良品", f"{pp:.2f}", r["門檻"], again])
        mname = f"{PRODUCT[getattr(self, '_product', 'cashew')]}品檢模型.keras"
        model.save(os.path.join(檔名, mname))
        shutil.make_archive(檔名, "zip", 檔名)
        n_again = sum(abs(pp - r["門檻"]) < 0.2 for pp in r["p"])
        print(f"✔ 品檢單：{檔名}/品檢單.csv（{len(r['p'])} 筆，Excel 打得開）")
        print(f"  其中分數接近門檻、建議人工複檢的：{n_again} 筆")
        print(f"✔ 模型檔：{檔名}/{mname}（下次直接載入，不用重新訓練）")
        print(f"✔ 打包好了：{檔名}.zip（左邊「檔案」圖示裡，按右鍵下載）")
        try:
            from google.colab import files
            files.download(f"{檔名}.zip")
        except Exception:
            pass
        return n_again


ck = _CK()
