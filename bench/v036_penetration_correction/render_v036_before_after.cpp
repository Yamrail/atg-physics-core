// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG Physics Core v0.3.6 - 1920x1080 60fps Synchronized BEFORE (v0.3.5) vs AFTER (v0.3.6) Renderer
// Reads sim_dump_v036_before_after_720f.bin + deltamon_v12_render_mesh.bin + v036_hud_6motions_rgba.bin

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <fcntl.h>
#include <io.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int kW = 1920, kH = 1080, kHalfW = kW / 2;

struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};
inline float dot3(const Vec3& a, const Vec3& b) noexcept { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept { return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x}; }
inline float len3(const Vec3& a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3 norm3(const Vec3& a) noexcept { float l = len3(a); return (l > 1e-6f) ? (a * (1.0f / l)) : Vec3{0, 1, 0}; }

struct DumpBonePose { float a[3], b[3], ex[3], ey[3], ez[3], r_broad; };
struct BoneRest { Vec3 a, b, ex, ey, ez; };
struct SpringMeta { int32_t parent_slot, anchor_bone; Vec3 rest_pos; };
struct Cam { Vec3 pos, right, up, fwd; float fx, fy, cx, cy; };

inline Cam make_cam(const Vec3& pos, const Vec3& target, float fov_y_deg, int x0, int vw, int vh) {
  Vec3 fwd = norm3(target - pos);
  Vec3 right = norm3(cross3(fwd, {0, 1, 0}));
  Vec3 up = cross3(right, fwd);
  float fy = (vh * 0.5f) / std::tan(fov_y_deg * 0.5f * 3.14159265f / 180.0f);
  return {pos, right, up, fwd, fy, fy, x0 + vw * 0.5f, vh * 0.5f};
}
inline bool project(const Cam& c, const Vec3& p, float& sx, float& sy, float& sz) noexcept {
  Vec3 d = p - c.pos; sz = dot3(d, c.fwd);
  if (sz < 0.08f) return false;
  float inv = 1.0f / sz;
  sx = c.cx + dot3(d, c.right) * c.fx * inv;
  sy = c.cy - dot3(d, c.up) * c.fy * inv;
  return true;
}
inline void put_px(std::vector<uint8_t>& fb, int x, int y, uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) noexcept {
  if (x < 0 || x >= kW || y < 0 || y >= kH) return;
  size_t idx = (static_cast<size_t>(y) * kW + x) * 4;
  if (a == 255) { fb[idx] = b; fb[idx + 1] = g; fb[idx + 2] = r; fb[idx + 3] = 255; }
  else {
    uint32_t ia = 255 - a;
    fb[idx]     = static_cast<uint8_t>((b * a + fb[idx]     * ia) >> 8);
    fb[idx + 1] = static_cast<uint8_t>((g * a + fb[idx + 1] * ia) >> 8);
    fb[idx + 2] = static_cast<uint8_t>((r * a + fb[idx + 2] * ia) >> 8);
  }
}
void draw_line(std::vector<uint8_t>& fb, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b, uint8_t a, int x_min, int x_max) {
  int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
  int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
  int err = dx + dy;
  for (;;) {
    if (x0 >= x_min && x0 < x_max) put_px(fb, x0, y0, r, g, b, a);
    if (x0 == x1 && y0 == y1) break;
    int e2 = 2 * err;
    if (e2 >= dy) { err += dy; x0 += sx; }
    if (e2 <= dx) { err += dx; y0 += sy; }
  }
}
void draw_disk(std::vector<uint8_t>& fb, int cx, int cy, int rad, uint8_t r, uint8_t g, uint8_t b, uint8_t a, int x_min, int x_max) {
  for (int dy = -rad; dy <= rad; ++dy)
    for (int dx = -rad; dx <= rad; ++dx)
      if (dx * dx + dy * dy <= rad * rad) {
        int px = cx + dx, py = cy + dy;
        if (px >= x_min && px < x_max) put_px(fb, px, py, r, g, b, a);
      }
}
void draw_rect(std::vector<uint8_t>& fb, int x0, int y0, int w, int h, uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) {
  int x1 = std::min(kW, x0 + w), y1 = std::min(kH, y0 + h);
  for (int y = std::max(0, y0); y < y1; ++y)
    for (int x = std::max(0, x0); x < x1; ++x) put_px(fb, x, y, r, g, b, a);
}
static const uint8_t kDigits[13][7] = {
  {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},{0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
  {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},{0x1F,0x02,0x04,0x06,0x01,0x11,0x0E},
  {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},{0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
  {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E},{0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
  {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},{0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
  {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},{0x00,0x00,0x00,0x1F,0x00,0x00,0x00},
  {0x00,0x04,0x04,0x00,0x04,0x04,0x00},
};
void draw_num_str(std::vector<uint8_t>& fb, int x, int y, const std::string& s, int sc, uint8_t r, uint8_t g, uint8_t b) {
  int cx = x;
  for (char c : s) {
    int idx = (c >= '0' && c <= '9') ? (c - '0') : (c == '.' ? 10 : (c == '-' ? 11 : (c == ':' ? 12 : -1)));
    if (idx >= 0) {
      for (int row = 0; row < 7; ++row)
        for (int col = 0; col < 5; ++col)
          if (kDigits[idx][row] & (1 << (4 - col)))
            draw_rect(fb, cx + col * sc, y + row * sc, sc, sc, r, g, b, 255);
    }
    cx += 6 * sc;
  }
}
} // namespace

int main() {
  _setmode(_fileno(stdout), _O_BINARY);

  std::ifstream fsdf("./bench/v036_penetration_correction/out/deltamon_v12_body_semantic_sdf_v036.bin", std::ios::binary);
  if (!fsdf) return 1;
  char smagic[8]; uint32_t nb = 0, nn = 0; float bms = 0, bkb = 0;
  fsdf.read(smagic, 8); fsdf.read(reinterpret_cast<char*>(&nb), 4); fsdf.read(reinterpret_cast<char*>(&nn), 4);
  fsdf.read(reinterpret_cast<char*>(&bms), 4); fsdf.read(reinterpret_cast<char*>(&bkb), 4);
  std::vector<BoneRest> bone_rest(nb);
  for (uint32_t b = 0; b < nb; ++b) {
    int32_t gn; float skip8[8];
    fsdf.read(reinterpret_cast<char*>(&gn), 4);
    fsdf.read(reinterpret_cast<char*>(&bone_rest[b].a), 12); fsdf.read(reinterpret_cast<char*>(&bone_rest[b].b), 12);
    fsdf.read(reinterpret_cast<char*>(&bone_rest[b].ex), 12); fsdf.read(reinterpret_cast<char*>(&bone_rest[b].ey), 12);
    fsdf.read(reinterpret_cast<char*>(&bone_rest[b].ez), 12);
    fsdf.read(reinterpret_cast<char*>(skip8), 32);
    fsdf.seekg(16 * 16 * 16 * 4, std::ios::cur);
  }
  std::vector<SpringMeta> smeta(nn);
  for (uint32_t i = 0; i < nn; ++i) {
    int32_t slot, gn, ps, ab, mask; Vec3 aloc, roff; float p5[5];
    fsdf.read(reinterpret_cast<char*>(&slot), 4); fsdf.read(reinterpret_cast<char*>(&gn), 4);
    fsdf.read(reinterpret_cast<char*>(&ps), 4); fsdf.read(reinterpret_cast<char*>(&ab), 4);
    fsdf.read(reinterpret_cast<char*>(&mask), 4);
    fsdf.read(reinterpret_cast<char*>(&aloc), 12); fsdf.read(reinterpret_cast<char*>(&roff), 12);
    fsdf.read(reinterpret_cast<char*>(p5), 20);
    smeta[i].parent_slot = ps; smeta[i].anchor_bone = ab;
    const auto& br = bone_rest[ab];
    smeta[i].rest_pos = br.a + br.ex * aloc.x + br.ey * aloc.y + br.ez * aloc.z + roff;
  }
  fsdf.close();

  std::ifstream fmsh("./bench/v035_correct_model/out/deltamon_v12_render_mesh.bin", std::ios::binary);
  if (!fmsh) return 2;
  char mmagic[8]; uint32_t nv = 0, nt = 0, nmat = 0;
  fmsh.read(mmagic, 8); fmsh.read(reinterpret_cast<char*>(&nv), 4);
  fmsh.read(reinterpret_cast<char*>(&nt), 4); fmsh.read(reinterpret_cast<char*>(&nmat), 4);
  std::vector<Vec3> v_pos(nv), v_nrm(nv);
  std::vector<float> v_uv(nv * 2);
  std::vector<int32_t> v_ctrl(nv), v_mat(nv), tris(nt * 3);
  fmsh.read(reinterpret_cast<char*>(v_pos.data()), static_cast<std::streamsize>(nv * 12));
  fmsh.read(reinterpret_cast<char*>(v_nrm.data()), static_cast<std::streamsize>(nv * 12));
  fmsh.read(reinterpret_cast<char*>(v_uv.data()), static_cast<std::streamsize>(nv * 8));
  fmsh.read(reinterpret_cast<char*>(v_ctrl.data()), static_cast<std::streamsize>(nv * 4));
  fmsh.read(reinterpret_cast<char*>(v_mat.data()), static_cast<std::streamsize>(nv * 4));
  fmsh.read(reinterpret_cast<char*>(tris.data()), static_cast<std::streamsize>(nt * 12));
  std::vector<uint8_t> textures(static_cast<size_t>(nmat) * 256 * 256 * 3);
  fmsh.read(reinterpret_cast<char*>(textures.data()), static_cast<std::streamsize>(textures.size()));
  fmsh.close();

  std::vector<Vec3> v_local_p(nv), v_local_n(nv);
  std::vector<int32_t> v_bone_id(nv), v_spring_id(nv, -1);
  for (uint32_t i = 0; i < nv; ++i) {
    int32_t c = v_ctrl[i];
    int32_t b = (c >= 100) ? smeta[c - 100].anchor_bone : std::clamp(c, 0, static_cast<int32_t>(nb) - 1);
    v_bone_id[i] = b; if (c >= 100) v_spring_id[i] = c - 100;
    const auto& br = bone_rest[b]; Vec3 d = v_pos[i] - br.a;
    v_local_p[i] = {dot3(d, br.ex), dot3(d, br.ey), dot3(d, br.ez)};
    v_local_n[i] = {dot3(v_nrm[i], br.ex), dot3(v_nrm[i], br.ey), dot3(v_nrm[i], br.ez)};
  }

  std::ifstream fhud("./bench/v036_penetration_correction/out/v036_hud_6motions_rgba.bin", std::ios::binary);
  if (!fhud) return 3;
  uint32_t nhud = 0, hw = 0, hh = 0;
  fhud.read(reinterpret_cast<char*>(&nhud), 4); fhud.read(reinterpret_cast<char*>(&hw), 4); fhud.read(reinterpret_cast<char*>(&hh), 4);
  std::vector<uint8_t> hud_all(static_cast<size_t>(nhud) * kW * kH * 4);
  fhud.read(reinterpret_cast<char*>(hud_all.data()), static_cast<std::streamsize>(hud_all.size()));
  fhud.close();

  std::ifstream fdmp("./bench/v036_penetration_correction/out/sim_dump_v036_before_after_720f.bin", std::ios::binary);
  if (!fdmp) return 4;
  char dmagic[8]; uint32_t dbones = 0, dnodes = 0, dframes = 0, dfps = 0;
  fdmp.read(dmagic, 8); fdmp.read(reinterpret_cast<char*>(&dbones), 4); fdmp.read(reinterpret_cast<char*>(&dnodes), 4);
  fdmp.read(reinterpret_cast<char*>(&dframes), 4); fdmp.read(reinterpret_cast<char*>(&dfps), 4);

  std::vector<uint8_t> bg(static_cast<size_t>(kW) * kH * 4, 255);
  for (int y = 0; y < kH; ++y) {
    float v = static_cast<float>(y) / kH;
    uint8_t r = static_cast<uint8_t>(18 + 22 * (1.0f - v)), g = static_cast<uint8_t>(24 + 28 * (1.0f - v)), b = static_cast<uint8_t>(38 + 42 * (1.0f - v));
    for (int x = 0; x < kW; ++x) {
      size_t idx = (static_cast<size_t>(y) * kW + x) * 4;
      bg[idx] = b; bg[idx + 1] = g; bg[idx + 2] = r; bg[idx + 3] = 255;
    }
  }

  std::vector<uint8_t> fb(static_cast<size_t>(kW) * kH * 4);
  std::vector<float> zbuf(static_cast<size_t>(kW) * kH);
  std::vector<DumpBonePose> f_bones(dbones);
  std::vector<Vec3> f_old(dnodes), f_new(dnodes), d_old(dnodes), d_new(dnodes), wpos(nv), wnrm(nv);
  std::vector<float> sx_arr(nv), sy_arr(nv), sz_arr(nv);
  std::vector<uint8_t> vis_arr(nv);
  const unsigned int n_thr = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  const Vec3 light_dir = norm3({0.35f, 0.72f, 0.60f});

  auto render_half = [&](int x_min, int x_max, const Cam& cam, const std::vector<Vec3>& sp, const std::vector<Vec3>& sd, bool is_new) {
    {
      std::vector<std::thread> ts; uint32_t chunk = (nv + n_thr - 1) / n_thr;
      for (unsigned int t = 0; t < n_thr; ++t) {
        uint32_t i0 = t * chunk, i1 = std::min(nv, i0 + chunk);
        if (i0 >= i1) break;
        ts.emplace_back([&, i0, i1]() {
          for (uint32_t i = i0; i < i1; ++i) {
            const auto& bp = f_bones[v_bone_id[i]];
            Vec3 ba{bp.a[0],bp.a[1],bp.a[2]}, bex{bp.ex[0],bp.ex[1],bp.ex[2]}, bey{bp.ey[0],bp.ey[1],bp.ey[2]}, bez{bp.ez[0],bp.ez[1],bp.ez[2]};
            Vec3 wp = ba + bex * v_local_p[i].x + bey * v_local_p[i].y + bez * v_local_p[i].z;
            if (v_spring_id[i] >= 0) {
              // Clamp spring vertex displacement softly to 8cm to prevent single-bone skin tearing while preserving real motion
              Vec3 dl = sd[v_spring_id[i]]; float dlen = len3(dl);
              if (dlen > 0.08f) dl = dl * (0.08f / dlen);
              wp = wp + dl;
            }
            wpos[i] = wp; wnrm[i] = norm3(bex * v_local_n[i].x + bey * v_local_n[i].y + bez * v_local_n[i].z);
            float sx = 0, sy = 0, sz = 0;
            vis_arr[i] = project(cam, wp, sx, sy, sz) ? 1 : 0;
            sx_arr[i] = sx; sy_arr[i] = sy; sz_arr[i] = sz;
          }
        });
      }
      for (auto& th : ts) th.join();
    }
    {
      std::vector<std::thread> ts; int band_h = (kH + static_cast<int>(n_thr) - 1) / static_cast<int>(n_thr);
      for (unsigned int t = 0; t < n_thr; ++t) {
        int y_lo = static_cast<int>(t) * band_h, y_hi = std::min(kH, y_lo + band_h);
        if (y_lo >= y_hi) break;
        ts.emplace_back([&, y_lo, y_hi]() {
          for (uint32_t ti = 0; ti < nt; ++ti) {
            int32_t i0 = tris[ti*3], i1 = tris[ti*3+1], i2 = tris[ti*3+2];
            if (!vis_arr[i0] || !vis_arr[i1] || !vis_arr[i2]) continue;
            float x0 = sx_arr[i0], y0 = sy_arr[i0], z0 = sz_arr[i0];
            float x1 = sx_arr[i1], y1 = sy_arr[i1], z1 = sz_arr[i1];
            float x2 = sx_arr[i2], y2 = sy_arr[i2], z2 = sz_arr[i2];
            int miny = std::max(y_lo, static_cast<int>(std::floor(std::min({y0,y1,y2}))));
            int maxy = std::min(y_hi-1, static_cast<int>(std::ceil(std::max({y0,y1,y2}))));
            if (miny > maxy) continue;
            int minx = std::max(x_min, static_cast<int>(std::floor(std::min({x0,x1,x2}))));
            int maxx = std::min(x_max-1, static_cast<int>(std::ceil(std::max({x0,x1,x2}))));
            if (minx > maxx) continue;
            float area = (x1 - x0)*(y2 - y0) - (x2 - x0)*(y1 - y0);
            if (std::abs(area) < 0.05f) continue;
            float inv_a = 1.0f / area;
            Vec3 fn = norm3(wnrm[i0] + wnrm[i1] + wnrm[i2]);
            float ndl = dot3(fn, light_dir);
            float toon = (ndl > 0.12f) ? 1.0f : ((ndl > -0.18f) ? 0.84f : 0.66f);
            float rim = std::pow(std::clamp(1.0f - std::abs(dot3(fn, norm3(cam.pos - wpos[i0]))), 0.0f, 1.0f), 3.0f) * 0.24f;
            const uint8_t* tex = textures.data() + static_cast<size_t>(std::clamp(v_mat[i0], 0, static_cast<int>(nmat)-1)) * 256 * 256 * 3;
            float u0 = v_uv[i0*2], v0 = v_uv[i0*2+1], u1 = v_uv[i1*2], v1 = v_uv[i1*2+1], u2 = v_uv[i2*2], v2 = v_uv[i2*2+1];
            for (int py = miny; py <= maxy; ++py) {
              float fy = py + 0.5f;
              for (int px = minx; px <= maxx; ++px) {
                float fx = px + 0.5f;
                float w0 = ((x1 - fx)*(y2 - fy) - (x2 - fx)*(y1 - fy)) * inv_a;
                float w1 = ((x2 - fx)*(y0 - fy) - (x0 - fx)*(y2 - fy)) * inv_a;
                float w2 = 1.0f - w0 - w1;
                if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue;
                float z = w0*z0 + w1*z1 + w2*z2;
                size_t zi = static_cast<size_t>(py) * kW + px;
                if (z >= zbuf[zi]) continue;
                zbuf[zi] = z;
                const uint8_t* tp = tex + ((static_cast<int>((w0*v0+w1*v1+w2*v2)*255.0f) & 255)*256 + (static_cast<int>((w0*u0+w1*u1+w2*u2)*255.0f) & 255))*3;
                size_t pi = zi * 4;
                fb[pi]     = static_cast<uint8_t>(std::min(255.0f, tp[2]*toon + rim*255.0f));
                fb[pi + 1] = static_cast<uint8_t>(std::min(255.0f, tp[1]*toon + rim*225.0f));
                fb[pi + 2] = static_cast<uint8_t>(std::min(255.0f, tp[0]*toon + rim*195.0f));
              }
            }
          }
        });
      }
      for (auto& th : ts) th.join();
    }
    uint8_t cr = is_new ? 65 : 255, cg = is_new ? 245 : 105, cb = is_new ? 205 : 85;
    for (uint32_t s = 0; s < dnodes; ++s) {
      float sx = 0, sy = 0, sz = 0;
      if (!project(cam, sp[s], sx, sy, sz)) continue;
      if (smeta[s].parent_slot >= 0) {
        float px = 0, py = 0, pz = 0;
        if (project(cam, sp[smeta[s].parent_slot], px, py, pz))
          draw_line(fb, static_cast<int>(px), static_cast<int>(py), static_cast<int>(sx), static_cast<int>(sy), cr, cg, cb, 145, x_min, x_max);
      }
      draw_disk(fb, static_cast<int>(sx), static_cast<int>(sy), 2, cr, cg, cb, 185, x_min, x_max);
    }
  };

  for (uint32_t f = 0; f < dframes; ++f) {
    uint32_t mid = 0; float old_clr = 0, new_clr = 0, old_pen = 0, new_pen = 0;
    fdmp.read(reinterpret_cast<char*>(&mid), 4);
    fdmp.read(reinterpret_cast<char*>(&old_clr), 4); fdmp.read(reinterpret_cast<char*>(&new_clr), 4);
    fdmp.read(reinterpret_cast<char*>(&old_pen), 4); fdmp.read(reinterpret_cast<char*>(&new_pen), 4);
    fdmp.read(reinterpret_cast<char*>(f_bones.data()), static_cast<std::streamsize>(dbones * sizeof(DumpBonePose)));
    fdmp.read(reinterpret_cast<char*>(f_old.data()), static_cast<std::streamsize>(dnodes * 12));
    fdmp.read(reinterpret_cast<char*>(f_new.data()), static_cast<std::streamsize>(dnodes * 12));

    for (uint32_t s = 0; s < dnodes; ++s) {
      int b = smeta[s].anchor_bone; const auto& br = bone_rest[b]; const auto& bp = f_bones[b];
      Vec3 d = smeta[s].rest_pos - br.a;
      Vec3 ba{bp.a[0],bp.a[1],bp.a[2]}, bex{bp.ex[0],bp.ex[1],bp.ex[2]}, bey{bp.ey[0],bp.ey[1],bp.ey[2]}, bez{bp.ez[0],bp.ez[1],bp.ez[2]};
      Vec3 rp = ba + bex * dot3(d, br.ex) + bey * dot3(d, br.ey) + bez * dot3(d, br.ez);
      d_old[s] = f_old[s] - rp; d_new[s] = f_new[s] - rp;
    }

    std::memcpy(fb.data(), bg.data(), fb.size());
    std::fill(zbuf.begin(), zbuf.end(), 1e9f);

    float yaw = 0.24f * std::sin(static_cast<float>(f) * 0.015f);
    Vec3 target{0.0f, 0.92f, 0.0f};
    Vec3 cpos{target.x + std::sin(yaw) * 2.05f, target.y + 0.14f, target.z + std::cos(yaw) * 2.05f};
    render_half(0, kHalfW, make_cam(cpos, target, 40.0f, 0, kHalfW, kH), f_old, d_old, false);
    render_half(kHalfW, kW, make_cam(cpos, target, 40.0f, kHalfW, kHalfW, kH), f_new, d_new, true);

    const uint8_t* hp = hud_all.data() + static_cast<size_t>(std::min(mid, nhud - 1)) * kW * kH * 4;
    for (size_t p = 0; p < static_cast<size_t>(kW) * kH; ++p) {
      uint8_t a = hp[p*4+3]; if (!a) continue;
      uint32_t ia = 255 - a; size_t idx = p * 4;
      fb[idx]     = static_cast<uint8_t>((hp[p*4+2]*a + fb[idx]*ia) >> 8);
      fb[idx + 1] = static_cast<uint8_t>((hp[p*4+1]*a + fb[idx+1]*ia) >> 8);
      fb[idx + 2] = static_cast<uint8_t>((hp[p*4+0]*a + fb[idx+2]*ia) >> 8);
    }

    char b1[32], b2[32];
    std::snprintf(b1, sizeof(b1), "%03u", f);
    draw_num_str(fb, 24, kH - 72, b1, 2, 160, 220, 255);
    draw_rect(fb, 100, kH - 74, 210, 10, 40, 48, 66); draw_rect(fb, 100, kH - 74, std::clamp(static_cast<int>(old_clr * 3.5f), 2, 210), 10, 255, 110, 85);
    draw_rect(fb, 100, kH - 58, 210, 10, 40, 48, 66); draw_rect(fb, 100, kH - 58, std::clamp(static_cast<int>(new_clr * 3.5f), 2, 210), 10, 75, 245, 200);
    std::snprintf(b1, sizeof(b1), "%.1f", old_clr); std::snprintf(b2, sizeof(b2), "%.1f", new_clr);
    draw_num_str(fb, 320, kH - 75, b1, 2, 255, 150, 120); draw_num_str(fb, 320, kH - 59, b2, 2, 110, 250, 215);

    draw_rect(fb, 440, kH - 74, 210, 10, 40, 48, 66); draw_rect(fb, 440, kH - 74, std::clamp(static_cast<int>(old_pen * 1.6f), 2, 210), 10, 255, 80, 80);
    draw_rect(fb, 440, kH - 58, 210, 10, 40, 48, 66); draw_rect(fb, 440, kH - 58, std::clamp(static_cast<int>(new_pen * 1.6f), 2, 210), 10, 75, 245, 200);
    std::snprintf(b1, sizeof(b1), "%.1f", old_pen); std::snprintf(b2, sizeof(b2), "%.1f", new_pen);
    draw_num_str(fb, 660, kH - 75, b1, 2, 255, 115, 115); draw_num_str(fb, 660, kH - 59, b2, 2, 110, 250, 215);

    std::fwrite(fb.data(), 1, fb.size(), stdout);
    if ((f + 1) % 120 == 0) std::fprintf(stderr, "V036_RENDER %u/%u (M0%u)\n", f + 1, dframes, mid + 1);
  }
  std::fflush(stdout);
  return 0;
}
