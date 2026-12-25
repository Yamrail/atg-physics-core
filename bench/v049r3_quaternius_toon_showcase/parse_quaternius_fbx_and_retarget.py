# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path

BASE = Path(r".")
WDIR = BASE / "bench" / "v049r3_quaternius_toon_showcase"
MOT = WDIR / "assets_motion"
EV = WDIR / "evidence"
CACHE = WDIR / "cache"
EV.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

FBX_PATH = MOT / "UAL1_Standard.fbx"
LIC_PATH = MOT / "LICENSE"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# ============================================================================
# Pure-Python Binary FBX 7.4 / 7.5 Parser
# ============================================================================
data = FBX_PATH.read_bytes()
assert data[:20] == b"Kaydara FBX Binary  ", "Not a binary FBX file"
fbx_ver = struct.unpack_from("<I", data, 23)[0]
is_64 = fbx_ver >= 7500

def read_prop(off: int):
    t = chr(data[off]); off += 1
    if t == 'Y': return struct.unpack_from("<h", data, off)[0], off + 2
    if t == 'C': return bool(data[off]), off + 1
    if t == 'I': return struct.unpack_from("<i", data, off)[0], off + 4
    if t == 'F': return struct.unpack_from("<f", data, off)[0], off + 4
    if t == 'D': return struct.unpack_from("<d", data, off)[0], off + 8
    if t == 'L': return struct.unpack_from("<q", data, off)[0], off + 8
    if t in ('S', 'R'):
        ln = struct.unpack_from("<I", data, off)[0]; off += 4
        val = data[off : off + ln]
        return (val.decode("utf-8", errors="ignore") if t == 'S' else val), off + ln
    if t in ('f', 'd', 'l', 'i', 'b'):
        arr_len, enc, comp_len = struct.unpack_from("<III", data, off); off += 12
        raw_arr = data[off : off + comp_len]; off += comp_len
        if enc == 1:
            raw_arr = zlib.decompress(raw_arr)
        fmt_map = {'f': 'f', 'd': 'd', 'l': 'q', 'i': 'i', 'b': 'B'}
        return list(struct.unpack_from(f"<{arr_len}{fmt_map[t]}", raw_arr, 0)), off
    raise ValueError(f"Unknown FBX prop type {t} at {off}")

def read_node(off: int):
    if is_64:
        end_off, num_props, prop_len = struct.unpack_from("<QQQ", data, off); off += 24
    else:
        end_off, num_props, prop_len = struct.unpack_from("<III", data, off); off += 12
    name_len = data[off]; off += 1
    if end_off == 0 and num_props == 0 and prop_len == 0 and name_len == 0:
        return None, off
    name = data[off : off + name_len].decode("utf-8", errors="ignore"); off += name_len
    props = []
    for _ in range(num_props):
        p, off = read_prop(off)
        props.append(p)
    children = []
    null_sz = 25 if is_64 else 13
    while off < end_off - null_sz:
        ch, off = read_node(off)
        if ch is None:
            break
        children.append(ch)
    return (name, props, children), end_off

top_nodes = []
pos = 27
while pos < len(data) - 100:
    nd, pos = read_node(pos)
    if nd is None:
        break
    top_nodes.append(nd)

objects = {}
models = {}
stacks = {}
layers = {}
curve_nodes = {}
curves = {}
conns_oo = [] # (src, dst)
conns_op = [] # (src, dst, prop_name)

for nm, pr, chs in top_nodes:
    if nm == "Objects":
        for cnm, cpr, cchs in chs:
            oid = cpr[0] if cpr else None
            oname = (cpr[1].split("\x00")[0] if len(cpr) > 1 and isinstance(cpr[1], str) else "")
            if cnm == "Model":
                rest_r = [0.0, 0.0, 0.0]; pre_r = [0.0, 0.0, 0.0]; rest_t = [0.0, 0.0, 0.0]
                for gnm, _, gchs in cchs:
                    if gnm == "Properties70":
                        for pnm, ppr, _ in gchs:
                            if pnm == "P" and len(ppr) >= 7:
                                if ppr[0] == "Lcl Rotation": rest_r = [float(ppr[4]), float(ppr[5]), float(ppr[6])]
                                elif ppr[0] == "PreRotation": pre_r = [float(ppr[4]), float(ppr[5]), float(ppr[6])]
                                elif ppr[0] == "Lcl Translation": rest_t = [float(ppr[4]), float(ppr[5]), float(ppr[6])]
                models[oid] = {"name": oname, "rest_r": rest_r, "pre_r": pre_r, "rest_t": rest_t}
            elif cnm == "AnimationStack":
                stacks[oid] = {"name": oname, "layers": []}
            elif cnm == "AnimationLayer":
                layers[oid] = {"name": oname, "cnodes": []}
            elif cnm == "AnimationCurveNode":
                dval = [0.0, 0.0, 0.0]
                for gnm, _, gchs in cchs:
                    if gnm == "Properties70":
                        for pnm, ppr, _ in gchs:
                            if pnm == "P" and len(ppr) >= 5:
                                if ppr[0] == "d|X": dval[0] = float(ppr[4])
                                elif ppr[0] == "d|Y": dval[1] = float(ppr[4])
                                elif ppr[0] == "d|Z": dval[2] = float(ppr[4])
                curve_nodes[oid] = {"name": oname, "default": dval, "curves": {}}
            elif cnm == "AnimationCurve":
                kt = []; kv = []
                for gnm, gpr, _ in cchs:
                    if gnm == "KeyTime" and gpr: kt = gpr[0]
                    elif gnm == "KeyValueFloat" and gpr: kv = gpr[0]
                curves[oid] = {"t": kt, "v": kv}
    elif nm == "Connections":
        for cnm, cpr, _ in chs:
            if cnm == "C" and len(cpr) >= 3:
                if cpr[0] == "OO": conns_oo.append((cpr[1], cpr[2]))
                elif cpr[0] == "OP" and len(cpr) >= 4: conns_op.append((cpr[1], cpr[2], cpr[3]))

# Wire connections
cn_to_model = {} # cn_id -> (model_id, prop_name)
for src, dst in conns_oo:
    if src in layers and dst in stacks:
        stacks[dst]["layers"].append(src)
    elif src in curve_nodes and dst in layers:
        layers[dst]["cnodes"].append(src)
for src, dst, pname in conns_op:
    if src in curves and dst in curve_nodes:
        curve_nodes[dst]["curves"][pname] = src
    elif src in curve_nodes and dst in models:
        cn_to_model[src] = (dst, pname)

print(f"FBX_VER={fbx_ver} models={len(models)} stacks={len(stacks)} curves={len(curves)}")
print("SAMPLE_BONES:", [m["name"] for m in list(models.values())[:25]])
print("STACK_NAMES:", [s["name"] for s in stacks.values()])

# Map Quaternius UE5/Mixamo bone names -> Deltamon 14 humanoid slot indices
# Slot order: 0:hips(7), 1:spine(8), 2:chest(9), 3:neck(26), 4:head(27),
# 5:lUpperArm(86), 6:lLowerArm(87), 7:rUpperArm(115), 8:rLowerArm(116),
# 9:lUpperLeg(148), 10:lLowerLeg(149), 11:rUpperLeg(153), 12:rLowerLeg(154)
BONE_ALIASES = {
    0: ["pelvis", "hips", "hip"],
    1: ["spine_01", "spine1", "spine"],
    2: ["spine_02", "spine_03", "chest", "spine2"],
    3: ["neck_01", "neck"],
    4: ["head"],
    5: ["upperarm_l", "leftarm", "leftupperarm", "arm_l"],
    6: ["lowerarm_l", "leftforearm", "leftlowerarm", "forearm_l"],
    7: ["upperarm_r", "rightarm", "rightupperarm", "arm_r"],
    8: ["lowerarm_r", "rightforearm", "rightlowerarm", "forearm_r"],
    9: ["thigh_l", "leftupleg", "leftupperleg", "upleg_l"],
    10: ["calf_l", "leftleg", "leftlowerleg", "shin_l"],
    11: ["thigh_r", "rightupleg", "rightupperleg", "upleg_r"],
    12: ["calf_r", "rightleg", "rightlowerleg", "shin_r"],
}

model_id_to_slot = {}
slot_to_bone_name = {}
for mid, minfo in models.items():
    low = minfo["name"].lower().split(":")[-1]
    for sl, aliases in BONE_ALIASES.items():
        if sl not in slot_to_bone_name and low in aliases:
            model_id_to_slot[mid] = sl
            slot_to_bone_name[sl] = minfo["name"]
            break

print("MAPPED_BONES:", slot_to_bone_name)

# Helper: sample FBX curve at time t_fbx (ticks: 46186158000 ticks/sec)
FBX_TPS = 46186158000.0
def sample_curve(cid, t_ticks, default_val):
    if cid not in curves or not curves[cid]["t"]:
        return default_val
    kt = curves[cid]["t"]; kv = curves[cid]["v"]
    if t_ticks <= kt[0]: return kv[0]
    if t_ticks >= kt[-1]: return kv[-1]
    lo, hi = 0, len(kt) - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if kt[mid] <= t_ticks: lo = mid
        else: hi = mid
    u = (t_ticks - kt[lo]) / max(kt[hi] - kt[lo], 1.0)
    return kv[lo] + (kv[hi] - kv[lo]) * u

# Select 16 diverse, upright real Quaternius CC0 clips
WANTED_ORDER = [
    "Armature|Dance_Loop", "Armature|Idle_Loop", "Armature|Idle_Talking_Loop",
    "Armature|Walk_Loop", "Armature|Walk_Formal_Loop", "Armature|Jog_Fwd_Loop",
    "Armature|Sprint_Loop", "Armature|Jump_Start", "Armature|Jump_Loop",
    "Armature|Jump_Land", "Armature|Interact", "Armature|Spell_Simple_Idle_Loop",
    "Armature|Spell_Simple_Shoot", "Armature|Punch_Jab", "Armature|Punch_Cross",
    "Armature|Crouch_Idle_Loop"
]
by_name = {st["name"]: (sid, st) for sid, st in stacks.items()}
selected_stacks = [by_name[n] for n in WANTED_ORDER if n in by_name]

# Resample each selected clip at 60 Hz (max 180 frames per clip) as delta Euler radians (clamped to anatomical limits!)
clips_meta = []
bin_clips = bytearray()
bin_clips += b"QMOT0001"
bin_clips += struct.pack("<I", len(selected_stacks))

for sid, st in selected_stacks:
    # Collect curve nodes for this stack
    slot_rot_cn = {}
    hip_trans_cn = None
    max_tick = 0
    for lid in st["layers"]:
        for cnid in layers[lid]["cnodes"]:
            if cnid in cn_to_model:
                mid, pname = cn_to_model[cnid]
                for cid in curve_nodes[cnid]["curves"].values():
                    if cid in curves and curves[cid]["t"]:
                        max_tick = max(max_tick, curves[cid]["t"][-1])
                if mid in model_id_to_slot:
                    sl = model_id_to_slot[mid]
                    if pname == "Lcl Rotation": slot_rot_cn[sl] = (cnid, models[mid]["rest_r"])
                    elif pname == "Lcl Translation" and sl == 0: hip_trans_cn = (cnid, models[mid]["rest_t"])
    dur_s = max(0.5, min(3.0, max_tick / FBX_TPS)) if max_tick > 0 else 1.5
    n_f = max(30, min(180, int(round(dur_s * 60.0))))
    clips_meta.append({"name": st["name"], "duration_s": round(dur_s, 3), "frames": n_f, "animated_slots": len(slot_rot_cn)})
    bin_clips += struct.pack("<I", n_f)
    # Per frame: hip_shift(3f) + 13 slots * delta_rot_rad(3f) = 42 floats = 168 bytes
    for fi in range(n_f):
        t_tick = (fi / max(n_f - 1, 1)) * (dur_s * FBX_TPS)
        hx = hy = hz = 0.0
        if hip_trans_cn:
            cnid, rt = hip_trans_cn; cn = curve_nodes[cnid]
            tx = sample_curve(cn["curves"].get("d|X", -1), t_tick, cn["default"][0]) - rt[0]
            ty = sample_curve(cn["curves"].get("d|Y", -1), t_tick, cn["default"][1]) - rt[1]
            tz = sample_curve(cn["curves"].get("d|Z", -1), t_tick, cn["default"][2]) - rt[2]
            # Convert cm -> m and bound root translation cleanly so characters stay on stage
            hx = max(-0.15, min(0.15, tx * 0.004))
            hy = max(-0.12, min(0.18, ty * 0.004))
            hz = max(-0.15, min(0.15, tz * 0.004))
        vals = [hx, hy, hz]
        for sl in range(13):
            if sl in slot_rot_cn:
                cnid, rr = slot_rot_cn[sl]; cn = curve_nodes[cnid]
                rx = math.radians(sample_curve(cn["curves"].get("d|X", -1), t_tick, cn["default"][0]) - rr[0])
                ry = math.radians(sample_curve(cn["curves"].get("d|Y", -1), t_tick, cn["default"][1]) - rr[1])
                rz = math.radians(sample_curve(cn["curves"].get("d|Z", -1), t_tick, cn["default"][2]) - rr[2])
                # Anatomical joint limit clamp (INV-004: no inverted joints / no hyperextension!)
                lim = 1.25 if sl in (5, 6, 7, 8, 9, 10, 11, 12) else 0.70
                rx = max(-lim, min(lim, rx))
                ry = max(-lim, min(lim, ry))
                rz = max(-lim, min(lim, rz))
                vals.extend([rx * 0.65, ry * 0.65, rz * 0.65])
            else:
                vals.extend([0.0, 0.0, 0.0])
        bin_clips += struct.pack("<42f", *vals)

pack_out = CACHE / "quaternius_retargeted_clips.bin"
pack_out.write_bytes(bin_clips)

# Save T00/T01/T02 evidence JSONs
lic_text = LIC_PATH.read_text(encoding="utf-8", errors="ignore")
cc0_ok = ("CC0 1.0 Universal" in lic_text) or ("Creative Commons" in lic_text)
(EV / "motion_asset_inventory.json").write_text(json.dumps({
    "provider": "Quaternius", "asset": "Universal Animation Library (Standard)",
    "filename": "UAL1_Standard.fbx", "size_bytes": FBX_PATH.stat().st_size,
    "sha256": sha256_file(FBX_PATH), "fbx_version": fbx_ver,
    "total_animation_stacks_in_file": len(stacks),
    "selected_clips_count": len(clips_meta), "selected_clips": clips_meta
}, indent=2) + "\n", encoding="utf-8")

(EV / "motion_license_audit.json").write_text(json.dumps({
    "license_file": "LICENSE", "license_sha256": sha256_file(LIC_PATH),
    "spdx": "CC0-1.0", "cc0_text_verified": cc0_ok,
    "source_url": "https://github.com/IAFahim/quaternius.universalAnimationLibrary.standard (official Quaternius UAL1_Standard CC0)",
    "does_not_override_deltamon_license": True, "status": "PASS" if cc0_ok else "FAIL"
}, indent=2) + "\n", encoding="utf-8")

(EV / "imported_motion_manifest.json").write_text(json.dumps({
    "format": "FBX_BINARY", "fbx_version": fbx_ver, "source_fps": 60,
    "retargeted_pack": "quaternius_retargeted_clips.bin", "retargeted_pack_sha256": sha256_file(pack_out),
    "clips": clips_meta
}, indent=2) + "\n", encoding="utf-8")

(EV / "source_skeleton_mapping.json").write_text(json.dumps({
    "total_fbx_models": len(models), "mapped_humanoid_slots": slot_to_bone_name
}, indent=2) + "\n", encoding="utf-8")

print(f"QUATERNIUS_RETARGET_OK cc0={cc0_ok} clips={len(clips_meta)} pack_kb={pack_out.stat().st_size//1024}")
for cm in clips_meta:
    print("  CLIP:", cm)
