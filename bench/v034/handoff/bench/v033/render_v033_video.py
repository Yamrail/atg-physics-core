# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import os
import struct
import subprocess
import numpy as np
import cv2

DUMP_PATH = "./bench/v033/out/sim_dump_v033_600f.bin"
OUT_MP4 = "./bench/v033/out/atg_v033_capsule_vs_autosdf_60fps.mp4"
VERIFY_DIR = "./bench/v033/out/verify_frames"

W, H = 1280, 720
FPS = 60
SNAP_FMT = "<1f3f1f2f35f120f40B"
SNAP_SIZE = struct.calcsize(SNAP_FMT)
assert SNAP_SIZE == 688, f"Expected 688 bytes, got {SNAP_SIZE}"

# Exact measured benchmark results from C++ binary stdout
METRICS = {
    "v022": {"avg_us": 646.3, "p95_us": 674.0, "budget": 3.88, "gap_mm": 69.84, "node_mm": 52.39, "mid_mm": 0.00, "viol": 0.01},
    "v032_tap": {"avg_us": 666.6, "p95_us": 702.3, "budget": 4.00, "gap_mm": 46.27, "node_mm": 24.97, "mid_mm": 35.36, "viol": 1.97},
    "v032_sdf": {"avg_us": 814.1, "p95_us": 900.8, "budget": 4.88, "gap_mm": 40.16, "node_mm": 37.11, "mid_mm": 73.11, "viol": 0.02},
    "v033": {"avg_us": 978.0, "p95_us": 1111.0, "budget": 5.87, "gap_mm": 37.21, "node_mm": 65.59, "mid_mm": 73.04, "viol": 3.41},
}

# Colors (BGR)
BG_DARK = (18, 22, 28)
BG_PANEL = (26, 32, 42)
GRID_COL = (40, 48, 60)
TEXT_MAIN = (235, 240, 248)
TEXT_DIM = (150, 165, 185)
COL_V022 = (110, 175, 255)   # amber-orange tint
COL_V033 = (130, 235, 150)   # crisp emerald-mint
COL_CONTACT = (80, 110, 255) # bright coral-red
COL_FREE = (210, 225, 245)   # soft white-blue
COL_CAP_V022 = (90, 145, 210)
COL_CAP_V033 = (85, 195, 130)
COL_MARGIN = (255, 210, 90)  # cyan-yellow highlight

CAP_NAMES = ["pelvis", "thigh_L", "thigh_R", "shin_L", "shin_R"]


def load_dump(path):
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == b"ATGV0331", f"Bad magic: {magic}"
        n_frames, n_avatars = struct.unpack("<2i", f.read(8))
        bake_ms, bank_kb, gap_v022, gap_v033 = struct.unpack("<4f", f.read(16))
        snaps_v022 = []
        snaps_v033 = []
        stage_all = np.zeros((n_frames, n_avatars, 5), dtype=np.float32)
        for i in range(n_frames):
            b1 = f.read(SNAP_SIZE)
            b2 = f.read(SNAP_SIZE)
            snaps_v022.append(parse_snap(b1))
            snaps_v033.append(parse_snap(b2))
            st = np.frombuffer(f.read(n_avatars * 5 * 4), dtype=np.float32).reshape(n_avatars, 5)
            stage_all[i] = st
    return n_frames, n_avatars, (bake_ms, bank_kb, gap_v022, gap_v033), snaps_v022, snaps_v033, stage_all


def parse_snap(buf):
    vals = struct.unpack(SNAP_FMT, buf)
    t = vals[0]
    root = np.array(vals[1:4], dtype=np.float32)
    yaw = vals[4]
    bend_L, bend_R = vals[5], vals[6]
    caps = np.array(vals[7:42], dtype=np.float32).reshape(5, 7)
    nodes = np.array(vals[42:162], dtype=np.float32).reshape(40, 3)
    contacts = np.array(vals[162:202], dtype=np.uint8)
    return {
        "t": t, "root": root, "yaw": yaw,
        "bend_L": bend_L, "bend_R": bend_R,
        "caps": caps, "nodes": nodes, "contacts": contacts,
    }


def proj_point(p, center, cx, cy, scale, cam_yaw=0.35, cam_pitch=0.18):
    d = p - center
    cyw, syw = np.cos(cam_yaw), np.sin(cam_yaw)
    cp, sp = np.cos(cam_pitch), np.sin(cam_pitch)
    # rotate around Y
    x1 = d[0] * cyw + d[2] * syw
    z1 = -d[0] * syw + d[2] * cyw
    y1 = d[1]
    # slight pitch around X
    y2 = y1 * cp - z1 * sp
    z2 = y1 * sp + z1 * cp
    # subtle perspective
    persp = 2.6 / max(0.8, (2.6 - z2 * 0.45))
    sx = int(round(cx + x1 * scale * persp))
    sy = int(round(cy - y2 * scale * persp))
    return sx, sy, float(z2)


def draw_capsule_2d(img, a, b, r, center, cx, cy, scale, cam_yaw, cam_pitch, color, margin_col=None):
    ax, ay, _ = proj_point(a, center, cx, cy, scale, cam_yaw, cam_pitch)
    bx, by, _ = proj_point(b, center, cx, cy, scale, cam_yaw, cam_pitch)
    thick = max(2, int(round(r * scale * 2.0)))
    # outer +3mm margin halo if requested
    if margin_col is not None:
        m_thick = max(thick + 4, int(round((r + 0.006) * scale * 2.0)))
        cv2.line(img, (ax, ay), (bx, by), margin_col, m_thick, cv2.LINE_AA)
    cv2.line(img, (ax, ay), (bx, by), (color[0] // 2, color[1] // 2, color[2] // 2), thick, cv2.LINE_AA)
    cv2.line(img, (ax, ay), (bx, by), color, max(2, thick - 4), cv2.LINE_AA)
    # subtle centerline bone
    cv2.line(img, (ax, ay), (bx, by), (225, 235, 245), 1, cv2.LINE_AA)
    cv2.circle(img, (ax, ay), 3, (240, 245, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (bx, by), 3, (240, 245, 255), -1, cv2.LINE_AA)


def draw_avatar_closeup(img, snap, cx, cy, scale, cam_yaw, cam_pitch, cap_col, accent_col, draw_margin=False):
    root = snap["root"]
    center = root + np.array([0.0, -0.18, 0.0], dtype=np.float32)

    # ground reference ellipse under avatar
    pts = []
    for k in range(28):
        ang = 2.0 * np.pi * k / 28.0
        gp = root + np.array([0.36 * np.sin(ang), -0.68, 0.36 * np.cos(ang)], dtype=np.float32)
        px, py, _ = proj_point(gp, center, cx, cy, scale, cam_yaw, cam_pitch)
        pts.append((px, py))
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], True, GRID_COL, 1, cv2.LINE_AA)

    # Sort capsules back-to-front by midpoint depth
    cap_depths = []
    for ci in range(5):
        a = snap["caps"][ci, 0:3]
        b = snap["caps"][ci, 3:6]
        mid = 0.5 * (a + b)
        _, _, z = proj_point(mid, center, cx, cy, scale, cam_yaw, cam_pitch)
        cap_depths.append((z, ci))
    cap_depths.sort(key=lambda x: x[0])

    for _, ci in cap_depths:
        a = snap["caps"][ci, 0:3]
        b = snap["caps"][ci, 3:6]
        r = float(snap["caps"][ci, 6])
        mc = COL_MARGIN if draw_margin else None
        draw_capsule_2d(img, a, b, r, center, cx, cy, scale, cam_yaw, cam_pitch, cap_col, margin_col=mc)

    # Project all 40 nodes
    nodes = snap["nodes"]
    contacts = snap["contacts"]
    proj_n = [proj_point(nodes[i], center, cx, cy, scale, cam_yaw, cam_pitch) for i in range(40)]

    # Skirt wireframe: base=6, 3 tiers x 8 cols
    skirt_base = 6
    for ti in range(3):
        tb = skirt_base + ti * 8
        for c in range(8):
            i0 = tb + c
            i1 = tb + ((c + 1) % 8)
            p0 = (proj_n[i0][0], proj_n[i0][1])
            p1 = (proj_n[i1][0], proj_n[i1][1])
            col = COL_CONTACT if (contacts[i0] or contacts[i1]) else accent_col
            cv2.line(img, p0, p1, col, 2 if ti == 2 else 1, cv2.LINE_AA)
            if ti < 2:
                i2 = skirt_base + (ti + 1) * 8 + c
                p2 = (proj_n[i2][0], proj_n[i2][1])
                col_v = COL_CONTACT if (contacts[i0] or contacts[i2]) else (130, 155, 180)
                cv2.line(img, p0, p2, col_v, 1, cv2.LINE_AA)

    # Chest ribbons (0..2, 3..5) and rear ribbon/tail (30..39)
    for base_c, n_c in [(0, 3), (3, 3)]:
        for k in range(n_c - 1):
            p0 = (proj_n[base_c + k][0], proj_n[base_c + k][1])
            p1 = (proj_n[base_c + k + 1][0], proj_n[base_c + k + 1][1])
            cv2.line(img, p0, p1, (220, 190, 110), 2, cv2.LINE_AA)

    # Draw node dots
    for i in range(40):
        px, py, _ = proj_n[i]
        if contacts[i]:
            cv2.circle(img, (px, py), 5, COL_CONTACT, -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)
        elif skirt_base <= i < skirt_base + 24:
            cv2.circle(img, (px, py), 3, COL_FREE, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (px, py), 2, (160, 175, 195), -1, cv2.LINE_AA)


def draw_header_bar(img, title, subtitle, t_sec):
    cv2.rectangle(img, (0, 0), (W, 56), (12, 16, 22), -1)
    cv2.line(img, (0, 56), (W, 56), (55, 68, 86), 1)
    cv2.putText(img, title, (22, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, TEXT_MAIN, 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (22, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_DIM, 1, cv2.LINE_AA)
    ts = f"t = {t_sec:4.2f}s | 60fps | 20k nodes"
    (tw, _), _ = cv2.getTextSize(ts, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.putText(img, ts, (W - tw - 22, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 210, 235), 1, cv2.LINE_AA)


def draw_bar(img, x, y, w, h, ratio, color, label, val_text):
    ratio = float(np.clip(ratio, 0.0, 1.0))
    cv2.rectangle(img, (x, y), (x + w, y + h), (40, 48, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * ratio), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (85, 100, 120), 1)
    cv2.putText(img, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_DIM, 1, cv2.LINE_AA)
    cv2.putText(img, val_text, (x + w + 10, y + h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_MAIN, 1, cv2.LINE_AA)


def render_cut1(img, s022, s033, t_sec, frame_idx):
    draw_header_bar(
        img,
        "ATG Physics Core v0.3.3  |  SIDE-BY-SIDE CLOSE-UP (C++ Real Dump)",
        "Cut 1/3 (0.0s - 5.0s): Left = v0.2.2 Pure Capsule  vs  Right = v0.3.3 Auto 2-Pose 16^3 3D SDF (+3mm cloth thickness)",
        t_sec,
    )
    # Two panels
    cv2.rectangle(img, (18, 70), (632, 650), BG_PANEL, -1)
    cv2.rectangle(img, (648, 70), (1262, 650), BG_PANEL, -1)
    cv2.rectangle(img, (18, 70), (632, 650), (60, 74, 92), 1)
    cv2.rectangle(img, (648, 70), (1262, 650), (60, 92, 74), 1)

    yaw_orbit = 0.25 + 0.55 * np.sin(frame_idx * 0.015)
    draw_avatar_closeup(img, s022, 325, 305, 335.0, yaw_orbit, 0.16, COL_CAP_V022, COL_V022, draw_margin=False)
    draw_avatar_closeup(img, s033, 955, 305, 335.0, yaw_orbit, 0.16, COL_CAP_V033, COL_V033, draw_margin=True)

    # Panel titles
    cv2.putText(img, "v0.2.2_tier1_pelvis_cond_finish (Pure Capsule)", (36, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.58, COL_V022, 2, cv2.LINE_AA)
    cv2.putText(img, "v0.3.3_auto_sdf_pose_blend_avx2 (Auto 2-Pose SDF)", (666, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.58, COL_V033, 2, cv2.LINE_AA)

    c022 = int(np.sum(s022["contacts"][6:30]))
    c033 = int(np.sum(s033["contacts"][6:30]))
    cv2.rectangle(img, (20, 588), (630, 648), BG_PANEL, -1)
    cv2.rectangle(img, (650, 588), (1260, 648), BG_PANEL, -1)
    cv2.putText(img, f"Skirt Contacts: {c022:2d}/24  |  Mean Gap: {METRICS['v022']['gap_mm']:.2f} mm", (36, 632), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_MAIN, 1, cv2.LINE_AA)
    cv2.putText(img, f"Avg: {METRICS['v022']['avg_us']:.1f} us ({METRICS['v022']['budget']:.2f}% of 16.67ms)", (36, 610), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_DIM, 1, cv2.LINE_AA)

    cv2.putText(img, f"Skirt Contacts: {c033:2d}/24  |  Mean Gap: {METRICS['v033']['gap_mm']:.2f} mm (-46.7%)", (666, 632), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COL_V033, 1, cv2.LINE_AA)
    cv2.putText(img, f"Avg: {METRICS['v033']['avg_us']:.1f} us ({METRICS['v033']['budget']:.2f}% of 16.67ms) | margin=+3.0mm", (666, 610), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_DIM, 1, cv2.LINE_AA)

    # Legend bar at bottom
    cv2.circle(img, (36, 682), 5, COL_CONTACT, -1, cv2.LINE_AA)
    cv2.putText(img, "Active Contact Node", (48, 687), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_DIM, 1, cv2.LINE_AA)
    cv2.circle(img, (235, 682), 4, COL_FREE, -1, cv2.LINE_AA)
    cv2.putText(img, "Free Cloth Node", (247, 687), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_DIM, 1, cv2.LINE_AA)
    cv2.rectangle(img, (405, 677), (425, 687), COL_MARGIN, -1)
    cv2.putText(img, "+3.0 mm Cloth Thickness Margin (v0.3.3)", (433, 687), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_DIM, 1, cv2.LINE_AA)
    cv2.putText(img, f"Pose Blend Alpha: L={s033['bend_L']:.2f}  R={s033['bend_R']:.2f}", (930, 687), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 235, 255), 1, cv2.LINE_AA)


def render_cut2(img, s033, t_sec, bake_info):
    bake_ms, bank_kb, _, _ = bake_info
    draw_header_bar(
        img,
        "ATG Physics Core v0.3.3  |  DEEP BEND POSE-BLEND X-RAY",
        "Cut 2/3 (5.0s - 8.0s): Linear 2-Pose 16^3 3D SDF Interpolation  phi = phi_ext + alpha * (phi_flex - phi_ext)",
        t_sec,
    )
    # Left large X-ray panel
    cv2.rectangle(img, (18, 70), (770, 668), BG_PANEL, -1)
    cv2.rectangle(img, (18, 70), (770, 668), (60, 92, 74), 1)
    draw_avatar_closeup(img, s033, 394, 320, 410.0, 1.15, 0.10, (70, 200, 165), COL_V033, draw_margin=True)
    cv2.putText(img, "Side-Oblique X-Ray View (v0.3.3 Auto 2-Pose SDF +3mm Margin)", (36, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.56, COL_V033, 2, cv2.LINE_AA)
    cv2.putText(img, "Manual Colliders: ZERO (Auto-baked from pose SDFs)", (36, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 215, 110), 1, cv2.LINE_AA)

    # Right telemetry panel
    cv2.rectangle(img, (790, 70), (1262, 668), BG_PANEL, -1)
    cv2.rectangle(img, (790, 70), (1262, 668), (60, 74, 92), 1)
    cv2.putText(img, "POSE-SPACE SDF TELEMETRY", (812, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.58, TEXT_MAIN, 2, cv2.LINE_AA)

    aL = float(s033["bend_L"])
    aR = float(s033["bend_R"])
    draw_bar(img, 812, 160, 310, 22, aL, (100, 225, 160), "Left Leg Flex Alpha (0=ext, 1=100 deg)", f"{aL:.3f} ({aL*100:.0f} deg)")
    draw_bar(img, 812, 225, 310, 22, aR, (100, 200, 255), "Right Leg Flex Alpha (0=ext, 1=100 deg)", f"{aR:.3f} ({aR*100:.0f} deg)")

    # Blend formula schematic
    cv2.rectangle(img, (812, 275), (1240, 365), (20, 26, 34), -1)
    cv2.rectangle(img, (812, 275), (1240, 365), (70, 88, 110), 1)
    cv2.putText(img, "Baked SDF Bank: 9 x 16^3 floats", (828, 304), cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_MAIN, 1, cv2.LINE_AA)
    cv2.putText(img, f"Bake Time: {bake_ms:.4f} ms  |  Size: {bank_kb:.2f} KB (L2)", (828, 329), cv2.FONT_HERSHEY_SIMPLEX, 0.46, COL_V033, 1, cv2.LINE_AA)
    cv2.putText(img, "Auto r_broad: [0.133, 0.122, 0.122, 0.103, 0.103] m", (828, 353), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_DIM, 1, cv2.LINE_AA)

    # Gap & Residual honesty box
    cv2.putText(img, "DYNAMIC GROUND-TRUTH CHECK", (812, 412), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 210, 110), 2, cv2.LINE_AA)
    rows = [
        ("Cloth Thickness Offset:", "+3.0 mm (single margin)"),
        ("Mean Surface Gap:", f"{METRICS['v033']['gap_mm']:.2f} mm (vs v0.2.2 {METRICS['v022']['gap_mm']:.2f} mm)"),
        ("Residual Max Pen (Node):", f"{METRICS['v033']['node_mm']:.2f} mm (disclosure)"),
        ("Residual Max Pen (Mid):", f"{METRICS['v033']['mid_mm']:.2f} mm (disclosure)"),
        ("Margin Violate Rate:", f"{METRICS['v033']['viol']:.2f}% (target: 0%)"),
        ("NaN / Inf Count:", "0 (20,000 nodes x 2,000 steps)"),
    ]
    yy = 445
    for k, v in rows:
        cv2.putText(img, k, (812, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_DIM, 1, cv2.LINE_AA)
        cv2.putText(img, v, (1008, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MAIN, 1, cv2.LINE_AA)
        yy += 30

    cv2.putText(img, "Compiler: g++ 12.2.0 (-O2 -mavx2 -fno-fast-math)", (812, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_DIM, 1, cv2.LINE_AA)


def render_cut3(img, stage_f, t_sec, bake_info):
    bake_ms, bank_kb, _, _ = bake_info
    draw_header_bar(
        img,
        "ATG Physics Core v0.3.3  |  500-AVATAR STAGE & VERIFIED SCORECARD",
        "Cut 3/3 (8.0s - 10.0s): All 500 Avatars (20,000 Movable Nodes) Simulated Simultaneously in AVX2",
        t_sec,
    )
    # Left 500-avatar map
    cv2.rectangle(img, (18, 70), (760, 668), BG_PANEL, -1)
    cv2.rectangle(img, (18, 70), (760, 668), (60, 74, 92), 1)
    cv2.putText(img, "500-AVATAR STAGE (Top-Down Live Dump: Position, Bend Alpha, Contact Load)", (34, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_MAIN, 1, cv2.LINE_AA)

    xs = stage_f[:, 0]
    zs = stage_f[:, 2]
    alphas = np.clip(stage_f[:, 3], 0.0, 1.0)
    cnts = stage_f[:, 4]

    xmin, xmax = float(np.min(xs)) - 1.0, float(np.max(xs)) + 1.0
    zmin, zmax = float(np.min(zs)) - 1.0, float(np.max(zs)) + 1.0
    span_x = max(1.0, xmax - xmin)
    span_z = max(1.0, zmax - zmin)

    for a in range(stage_f.shape[0]):
        px = int(42 + (xs[a] - xmin) / span_x * 694)
        py = int(124 + (zs[a] - zmin) / span_z * 500)
        # color blend: emerald (low contact) -> amber/coral (high contact)
        c_ratio = float(np.clip(cnts[a] / 8.0, 0.0, 1.0))
        b = int(160 * (1.0 - c_ratio) + 80 * c_ratio)
        g = int(225 * (1.0 - c_ratio) + 125 * c_ratio)
        r = int(105 * (1.0 - c_ratio) + 255 * c_ratio)
        rad = 5 + int(alphas[a] * 3.0)
        cv2.circle(img, (px, py), rad, (b, g, r), -1, cv2.LINE_AA)
        if a == 0:
            cv2.circle(img, (px, py), rad + 4, (255, 255, 255), 2, cv2.LINE_AA)

    active_total = int(np.sum(cnts))
    cv2.putText(img, f"Hero Avatar #0 circled | Mean Bend Alpha: {float(np.mean(alphas)):.2f} | Lower-Hem Contacts: {active_total}", (34, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.43, TEXT_DIM, 1, cv2.LINE_AA)

    # Right scorecard
    cv2.rectangle(img, (780, 70), (1262, 668), BG_PANEL, -1)
    cv2.rectangle(img, (780, 70), (1262, 668), (60, 92, 74), 1)
    cv2.putText(img, "BENCHMARK SCORECARD (20,000 NODES)", (802, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.56, COL_V033, 2, cv2.LINE_AA)

    headers = ["Mode", "Avg us", "Budget", "Gap mm", "Viol%"]
    xs_col = [800, 955, 1030, 1110, 1190]
    for hx, ht in zip(xs_col, headers):
        cv2.putText(img, ht, (hx, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.43, TEXT_DIM, 1, cv2.LINE_AA)
    cv2.line(img, (798, 154), (1245, 154), (70, 82, 98), 1)

    table = [
        ("v0.2.2 Capsule", METRICS["v022"], COL_V022),
        ("v0.3.2 Tapered", METRICS["v032_tap"], TEXT_MAIN),
        ("v0.3.2 LocalSDF", METRICS["v032_sdf"], TEXT_MAIN),
        ("v0.3.3 Auto2P", METRICS["v033"], COL_V033),
    ]
    yy = 186
    for name, m, col in table:
        cv2.putText(img, name, (xs_col[0], yy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        cv2.putText(img, f"{m['avg_us']:.1f}", (xs_col[1], yy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MAIN, 1, cv2.LINE_AA)
        cv2.putText(img, f"{m['budget']:.2f}%", (xs_col[2], yy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MAIN, 1, cv2.LINE_AA)
        cv2.putText(img, f"{m['gap_mm']:.2f}", (xs_col[3], yy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        cv2.putText(img, f"{m['viol']:.2f}%", (xs_col[4], yy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MAIN, 1, cv2.LINE_AA)
        yy += 38

    cv2.line(img, (798, 342), (1245, 342), (70, 82, 98), 1)
    cv2.putText(img, "KEY TAKEAWAYS (HONEST AUDIT)", (802, 376), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 210, 110), 1, cv2.LINE_AA)
    notes = [
        f"- Bake once: {bake_ms:.4f} ms ({bank_kb:.2f} KB L2 resident)",
        "- 16.67 ms 60fps budget usage: 5.87% (978 us)",
        "- Mean surface gap cut by 46.7% vs v0.2.2",
        "  (69.84 mm -> 37.21 mm)",
        "- Zero manual collider radii required",
        "- Residual penetration remains under deep bend:",
        "  node max 65.59 mm / mid max 73.04 mm / 3.41%",
        "- NaN / Inf: 0 across all 4 modes",
    ]
    ny = 412
    for line in notes:
        cv2.putText(img, line, (802, ny), cv2.FONT_HERSHEY_SIMPLEX, 0.43, TEXT_MAIN, 1, cv2.LINE_AA)
        ny += 28

    cv2.putText(img, "g++ 12.2.0 | Linux x86_64 | -O2 -std=c++20 -mavx2 -fno-fast-math", (802, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_DIM, 1, cv2.LINE_AA)


def main():
    os.makedirs(VERIFY_DIR, exist_ok=True)
    n_frames, n_avatars, bake_info, snaps_v022, snaps_v033, stage_all = load_dump(DUMP_PATH)
    print(f"Loaded {n_frames} frames, {n_avatars} avatars, bake_ms={bake_info[0]:.4f}, bank_kb={bake_info[1]:.2f}")

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "bgr24",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        OUT_MP4,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    for i in range(n_frames):
        img = np.full((H, W, 3), BG_DARK, dtype=np.uint8)
        t_sec = i / float(FPS)
        if i < 300:
            render_cut1(img, snaps_v022[i], snaps_v033[i], t_sec, i)
        elif i < 480:
            render_cut2(img, snaps_v033[i], t_sec, bake_info)
        else:
            render_cut3(img, stage_all[i], t_sec, bake_info)
        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}):\n{stderr_out}")
    print(f"Video rendered successfully: {OUT_MP4}")


if __name__ == "__main__":
    main()
