#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
"""Pre-renders crisp Japanese/English RGBA overlays for v0.3.4 Deltamon comparison video."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "./bench/v034/out"
os.makedirs(OUT_DIR, exist_ok=True)


def jp_font(size):
    for p in ["C:/Windows/Fonts/meiryob.ttc", "C:/Windows/Fonts/YuGothB.ttc", "C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/segoeui.ttf"]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def save_rgba_raw(img: Image.Image, path: str):
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    with open(path, "wb") as f:
        f.write(arr.tobytes())


# 1. Footer strip (1280 x 30 RGBA) with exact BlendAI / Deltamon credit
footer = Image.new("RGBA", (1280, 30), (10, 14, 24, 215))
d = ImageDraw.Draw(footer)
d.line([(0, 0), (1280, 0)], fill=(65, 165, 225, 220), width=1)
f_foot = jp_font(14)
d.text((16, 6), "© BlendAI / デルタもん（AI 技術実証デモ：ATG Physics Core v0.3.4）", fill=(225, 236, 250, 255), font=f_foot)
d.text((785, 6), "REAL VRM 1.0 AUTO 16^3 SDF | ZERO MANUAL COLLIDERS", fill=(115, 225, 200, 255), font=f_foot)
save_rgba_raw(footer, os.path.join(OUT_DIR, "hud_footer_1280x30.rgba"))

# 2. Phase 3 Scorecard (600 x 260 RGBA, generous margins, zero clipping)
card = Image.new("RGBA", (600, 260), (12, 18, 30, 228))
dc = ImageDraw.Draw(card)
dc.rounded_rectangle([2, 2, 597, 257], radius=10, outline=(72, 220, 195, 255), width=2)
ft = jp_font(17)
fb = jp_font(13)
dc.text((18, 14), "ATG Physics Core v0.3.4 実測スコアカード", fill=(95, 245, 200, 255), font=ft)
dc.line([(16, 44), (584, 44)], fill=(50, 95, 130, 220), width=1)
lines = [
    ("対象アセット", "deltamon_swimsuits_v1.2.vrm (239,964 頂点 / 59 可動ノード)", (230, 240, 252, 255)),
    ("手動コライダー数", "0 個（7 ボーン 16^3 SDF＋Broad-phase 半径を全自動ベイク）", (110, 245, 190, 255)),
    ("自動ベイク / 容量", "2,248.6 ms / 112.16 KB（L2 キャッシュ常駐）", (220, 232, 248, 255)),
    ("計算速度 (20k 換算)", "633.3 µs/step（60Hz 予算 3.80% / 1 体 1.87 µs）", (255, 215, 95, 255)),
    ("浮き量（平均ギャップ）", "49.46 mm → 20.12 mm（-59.3% 密着改善）", (110, 235, 255, 255)),
    ("安定性 (NaN / Inf)", "0 件（BPM 132 ダンス＋ハイステップ＋急ターン完走）", (130, 250, 180, 255)),
]
y = 58
for k, v, col in lines:
    dc.text((18, y), f"{k}:", fill=(150, 175, 205, 255), font=fb)
    dc.text((168, y), v, fill=col, font=fb)
    y += 32
save_rgba_raw(card, os.path.join(OUT_DIR, "hud_scorecard_540x260.rgba"))
print("HUD_OVERLAYS_OK")
