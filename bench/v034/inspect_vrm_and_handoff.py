#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import hashlib, json, os, struct, zipfile

zip_path = r"<LOCAL_PATH_REDACTED>"
out_dir = "./bench/v034/handoff"
os.makedirs(out_dir, exist_ok=True)
with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(out_dir)
    names = zf.namelist()
print("HANDOFF_FILES:", len(names))
for n in sorted(names):
    print(" ", n)

for root, _, files in os.walk(out_dir):
    if "SHA256SUMS.txt" in files:
        sp = os.path.join(root, "SHA256SUMS.txt")
        ok = 0
        total = 0
        for line in open(sp, "r", encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                exp, rel = parts[0].lower(), parts[-1].lstrip("*")
                fp = os.path.join(root, rel)
                if os.path.exists(fp):
                    total += 1
                    act = hashlib.sha256(open(fp, "rb").read()).hexdigest()
                    if act == exp:
                        ok += 1
                    else:
                        print("MISMATCH:", rel)
        print(f"HANDOFF_SHA256_VERIFY: {ok}/{total} matched in {sp}")

vrm_path = "./bench/v034/assets_local/deltamon_swimsuits_v1.2.vrm"
raw = open(vrm_path, "rb").read()
vrm_sha = hashlib.sha256(raw).hexdigest()
magic, ver, length = struct.unpack_from("<4sII", raw, 0)
c0_len, c0_type = struct.unpack_from("<I4s", raw, 12)
gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))

meshes = gltf.get("meshes", [])
nodes = gltf.get("nodes", [])
accessors = gltf.get("accessors", [])
skins = gltf.get("skins", [])
images = gltf.get("images", [])
materials = gltf.get("materials", [])

total_verts = 0
total_tris = 0
for m in meshes:
    for p in m.get("primitives", []):
        if "POSITION" in p.get("attributes", {}):
            total_verts += accessors[p["attributes"]["POSITION"]]["count"]
        if "indices" in p:
            total_tris += accessors[p["indices"]]["count"] // 3

exts = gltf.get("extensions", {})
print(f"VRM_FILE bytes={len(raw)} sha256={vrm_sha}")
print(f"GLTF meshes={len(meshes)} verts={total_verts} tris={total_tris} nodes={len(nodes)} skins={len(skins)} images={len(images)} mats={len(materials)}")
print("EXTENSIONS:", list(exts.keys()))

if "VRMC_vrm" in exts:
    vrm1 = exts["VRMC_vrm"]
    hb = vrm1.get("humanoid", {}).get("humanBones", {})
    print("VRM_VERSION: 1.0 (VRMC_vrm), humanBones=", len(hb))
    for k in ["hips","spine","chest","upperChest","neck","head","leftUpperLeg","rightUpperLeg","leftLowerLeg","rightLowerLeg","leftUpperArm","rightUpperArm"]:
        if k in hb:
            ni = hb[k]["node"]
            nm = nodes[ni].get("name", "")
            print(f"  bone {k}: node={ni} name={nm}")
if "VRMC_springBone" in exts:
    sb = exts["VRMC_springBone"]
    springs = sb.get("springs", [])
    cols = sb.get("colliders", [])
    total_joints = sum(len(s.get("joints", [])) for s in springs)
    print(f"VRMC_springBone: springs={len(springs)} total_joints={total_joints} colliders={len(cols)}")
    for idx, s in enumerate(springs):
        jnames = [nodes[j["node"]].get("name", "") for j in s.get("joints", [])]
        sn = s.get("name", "")
        f0 = jnames[0] if jnames else ""
        print(f"  spring[{idx}] name={sn} joints={len(jnames)} first={f0}")
elif "VRM" in exts:
    vrm0 = exts["VRM"]
    hb = vrm0.get("humanoid", {}).get("humanBones", [])
    print("VRM_VERSION: 0.x, humanBones=", len(hb))
    for b in hb:
        if b.get("bone") in ["hips","spine","chest","upperChest","neck","head","leftUpperLeg","rightUpperLeg","leftLowerLeg","rightLowerLeg","leftUpperArm","rightUpperArm"]:
            ni = b["node"]
            nm = nodes[ni].get("name", "")
            print(f"  bone {b['bone']}: node={ni} name={nm}")
    sa = vrm0.get("secondaryAnimation", {})
    bg = sa.get("boneGroups", [])
    cg = sa.get("colliderGroups", [])
    total_roots = sum(len(g.get("bones", [])) for g in bg)
    print(f"VRM0 secondaryAnimation: boneGroups={len(bg)} root_bones={total_roots} colliderGroups={len(cg)}")
    for idx, g in enumerate(bg):
        cm = g.get("comment", "")
        bs = g.get("bones", [])
        bnames = [nodes[bi].get("name", "") for bi in bs[:3]]
        print(f"  bg[{idx}] comment={cm} roots={len(bs)} sample={bnames} stiff={g.get('stiffiness')} drag={g.get('dragForce')}")
