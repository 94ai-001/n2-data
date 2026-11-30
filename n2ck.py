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


ck = _CK()
