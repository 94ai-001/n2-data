# -*- coding: utf-8 -*-
"""94AI-003 課程小幫手（新課 2：還在用眼睛QC：AI深度學習幫你找出問題）
學員不用看懂。由筆記本步驟 0 自動下載。
資料：Amazon VisA 精簡修改版（CC BY 4.0），https://registry.opendata.aws/visa/
"""
__version__ = "0.1.2"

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
        fs = sorted(os.listdir(root))[40:40 + n]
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
                print(f"\r⏳ {名稱} {bar} {n}/{遍數} 遍｜準確率 {acc:.2f}｜還要約 {int(left // 60)}:{int(left % 60):02d}  ",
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
# -*- coding: utf-8 -*-
"""94AI-003 課程小幫手（新課 2：還在用眼睛QC：AI深度學習幫你找出問題）
學員不用看懂。由筆記本步驟 0 自動下載。
資料：Amazon VisA 精簡修改版（CC BY 4.0），https://registry.opendata.aws/visa/
"""
__version__ = "0.1.0"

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
                print(f"\r⏳ {名稱} {bar} {n}/{遍數} 遍｜準確率 {acc:.2f}｜還要約 {int(left // 60)}:{int(left % 60):02d}  ",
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
