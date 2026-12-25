# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import os
import struct
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.join(".", "bench", "v036_penetration_correction", "out")
os.makedirs(OUT_DIR, exist_ok=True)
W, H = 1920, 1080

def load_font(size):
    for p in [r"C:\Windows\Fonts\meiryob.ttc", r"C:\Windows\Fonts\YuGothB.ttc", r"C:\Windows\Fonts\arialbd.ttf"]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()

f_title = load_font(26)
f_sub   = load_font(19)
f_badge = load_font(16)
f_small = load_font(14)

MOTIONS = [
    ("M01: HAIR_BRUSH_BACK", "v0.3.5 OOB符号リーク(-101mm)是正 + ボディ専用16^3 SDF + 意味マスク + 2反復ソルバ"),
    ("M02: ARM_SWING_TORSO_SLEEVE", "腕大振り（v0.3.6 動的貫通最大 3.21mm / 生貫通率 0.450 へ改善）"),
    ("M03: CROSS_ARM_AND_UNCROSS", "腕交差・開放（v0.3.6 生貫通率 0.608 / 最大貫通 48.37mm）"),
    ("M04: RAPID_TORSO_TURN", "胴体急旋回（v0.3.6 動的貫通最大 10.66mm / 最大貫通 44.30mm）"),
    ("M05: BEND_AND_RECOVER", "前屈・復帰（v0.3.6 動的貫通最大 12.91mm / 最大貫通 40.04mm）"),
    ("M06: HIGH_AMPLITUDE_COMBINED", "複合大振幅（v0.3.6 生貫通率 0.742 / 最大貫通 48.75mm・失敗フレーム無省略）"),
]

raw_path = os.path.join(OUT_DIR, "v036_hud_6motions_rgba.bin")
with open(raw_path, "wb") as fout:
    fout.write(struct.pack("<III", 6, W, H))
    for mid, (m_title, m_desc) in enumerate(MOTIONS):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        d.rectangle([0, 0, W, 86], fill=(12, 16, 28, 210))
        d.line([(0, 86), (W, 86)], fill=(65, 195, 255, 220), width=2)
        d.text((28, 12), f"ATG Physics Core v0.3.6 RCA Before/After  |  {m_title}", font=f_title, fill=(240, 248, 255, 255))
        d.text((28, 48), m_desc, font=f_small, fill=(175, 215, 245, 255))

        d.rounded_rectangle([W - 430, 14, W - 20, 72], radius=8, fill=(28, 38, 62, 230), outline=(255, 196, 64, 240), width=2)
        d.text((W - 412, 20), "INGRIDGE OS: ADMITTED / RCA_VERIFIED", font=f_badge, fill=(255, 215, 95, 255))
        d.text((W - 412, 45), "RELEASE GATE: HOLD (HUMAN_ONLY)", font=f_small, fill=(220, 232, 245, 255))

        d.line([(W // 2, 86), (W // 2, H - 112)], fill=(120, 180, 230, 180), width=2)

        d.rounded_rectangle([24, 102, 520, 150], radius=8, fill=(26, 20, 32, 215), outline=(255, 100, 90, 240), width=2)
        d.text((38, 114), "BEFORE: v0.3.5 ORIGINAL (p95=101.5 / max=113.2mm)", font=f_sub, fill=(255, 160, 140, 255))

        d.rounded_rectangle([W // 2 + 24, 102, W // 2 + 545, 150], radius=8, fill=(16, 28, 36, 215), outline=(75, 240, 190, 240), width=2)
        d.text((W // 2 + 38, 114), "AFTER: v0.3.6 CORRECTED (p95=38.0 / max=56.1mm)", font=f_sub, fill=(115, 250, 210, 255))

        d.rectangle([0, H - 112, W, H], fill=(10, 14, 24, 225))
        d.line([(0, H - 112), (W, H - 112)], fill=(70, 130, 200, 180), width=2)

        d.text((24, H - 102), "LIVE FRAME METRICS [Orange=v0.3.5 / Cyan=v0.3.6 | Left=Clearance(mm), Right=MaxPen(mm)]:", font=f_small, fill=(185, 215, 240, 255))
        d.text((24, H - 32), "© BlendAI / デルタもん（AI 技術実証デモ：ATG Physics Core v0.3.6 貫通原因是正検証）", font=f_badge, fill=(235, 240, 248, 255))

        # Wide bottom-right box (940 px wide, 14pt font -> ZERO right-edge text clipping!)
        d.rounded_rectangle([W - 960, H - 102, W - 18, H - 10], radius=8, fill=(20, 28, 48, 235), outline=(90, 175, 255, 225), width=2)
        d.text((W - 944, H - 94), "ACTUAL 500-AVATAR REGRESSION [CPP_SIMULATION_ONLY — NOT 500-RENDERED]", font=f_badge, fill=(120, 220, 255, 255))
        d.text((W - 944, H - 67), "v0.3.5 Ref (8T): 6.05 ms/step (p95 8.10 ms, 165.2 FPS) | 500 inst x 159 = 79,500 nodes, NaN=0", font=f_small, fill=(225, 235, 245, 255))
        d.text((W - 944, H - 41), "v0.3.6 Fix (8T): 9.39 ms/step (p95 13.66 ms, p99 17.38 ms, 106.5 FPS) | RSS 8.15 MB | Unity: NOT_TESTED", font=f_small, fill=(255, 220, 130, 255))

        fout.write(img.tobytes())

print(f"V036_HUD_OK {raw_path} ({os.path.getsize(raw_path)} bytes)")
