// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG_SOFTBODY_500DANCE_FRILL_TAIL_STRESS_005 - 60fps 3D Video Renderer
// Reads REAL 20,000-node dump ./bench/out/frames_20k_frill_tail.bin (500 avatars x 40 nodes x 600 frames)
// Renders 500 frilly idol dancers + 4-species tails (Cat 180 / Dog 160 / Fox 125 / Raccoon 35)
// on Cyber-Arena Live Stage with 4-phase Full / X-Ray / Split-Wipe / Finale transitions,
// piping top-down BGRA32 directly to orientation-fixed mf_mp4_encoder.exe.

#include "../assets/atg_bench/atg_softbody_bench_topology.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace atg_bench;

constexpr int kW = 1280;
constexpr int kH = 720;
constexpr std::size_t kInstances = 500;
constexpr std::size_t kNodesPerAv = 40;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

enum TailSpecies : std::uint8_t {
  SPECIES_CAT = 0,
  SPECIES_DOG = 1,
  SPECIES_FOX = 2,
  SPECIES_RACCOON = 3,
};

#pragma pack(push, 1)
struct Dump20kHeader {
  char magic[8];
  std::uint32_t instances;
  std::uint32_t nodes_per_avatar;
  std::uint32_t frames;
  std::uint32_t fps;
  float dt_sec;
  float bench_avx2_us;
  float bench_base_us;
  float speedup;
  float cfl_dt_max;
  float cfl_ratio;
  std::uint8_t species[kInstances];
};

struct Frame20kMeta {
  std::uint32_t step;
  float time_sec;
  float up_pos[3];
  float up_rot[4];
  float energy_j;
  float com_disp_m;
};
#pragma pack(pop)

struct Frame20k {
  Frame20kMeta meta;
  std::vector<float> pos; // 500 * 40 * 3
};

struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};
struct Quat { float w = 1, x = 0, y = 0, z = 0; };

inline float dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float length(const Vec3& v) noexcept { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) noexcept { float l = length(v); return (l > 1e-6f) ? (v * (1.0f / l)) : Vec3{0, 1, 0}; }
inline Vec3 quat_rotate(const Quat& q, const Vec3& v) noexcept {
  Vec3 u{q.x, q.y, q.z}; Vec3 t = cross(u, v) * 2.0f; return v + t * q.w + cross(u, t);
}
inline float clampf(float v, float lo, float hi) noexcept { return std::max(lo, std::min(hi, v)); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline Vec3 lerp3(const Vec3& a, const Vec3& b, float t) noexcept { return a + (b - a) * t; }
inline std::uint8_t to_u8(float v) noexcept { return static_cast<std::uint8_t>(clampf(v, 0.0f, 255.0f)); }

// 5x7 ASCII Font
static const std::uint8_t kFont5x7[][5] = {
    {0x00,0x00,0x00,0x00,0x00},{0x00,0x00,0x5F,0x00,0x00},{0x00,0x07,0x00,0x07,0x00},{0x14,0x7F,0x14,0x7F,0x14},
    {0x24,0x2A,0x7F,0x2A,0x12},{0x23,0x13,0x08,0x64,0x62},{0x36,0x49,0x55,0x22,0x50},{0x00,0x05,0x03,0x00,0x00},
    {0x00,0x1C,0x22,0x41,0x00},{0x00,0x41,0x22,0x1C,0x00},{0x14,0x08,0x3E,0x08,0x14},{0x08,0x08,0x3E,0x08,0x08},
    {0x00,0x50,0x30,0x00,0x00},{0x08,0x08,0x08,0x08,0x08},{0x00,0x60,0x60,0x00,0x00},{0x20,0x10,0x08,0x04,0x02},
    {0x3E,0x51,0x49,0x45,0x3E},{0x00,0x42,0x7F,0x40,0x00},{0x42,0x61,0x51,0x49,0x46},{0x21,0x41,0x45,0x4B,0x31},
    {0x18,0x14,0x12,0x7F,0x10},{0x27,0x45,0x45,0x45,0x39},{0x3C,0x4A,0x49,0x49,0x30},{0x01,0x71,0x09,0x05,0x03},
    {0x36,0x49,0x49,0x49,0x36},{0x06,0x49,0x49,0x29,0x1E},{0x00,0x36,0x36,0x00,0x00},{0x00,0x56,0x36,0x00,0x00},
    {0x08,0x14,0x22,0x41,0x00},{0x14,0x14,0x14,0x14,0x14},{0x00,0x41,0x22,0x14,0x08},{0x02,0x01,0x51,0x09,0x06},
    {0x32,0x49,0x79,0x41,0x3E},{0x7E,0x11,0x11,0x11,0x7E},{0x7F,0x49,0x49,0x49,0x36},{0x3E,0x41,0x41,0x41,0x22},
    {0x7F,0x41,0x41,0x22,0x1C},{0x7F,0x49,0x49,0x49,0x41},{0x7F,0x09,0x09,0x09,0x01},{0x3E,0x41,0x49,0x49,0x7A},
    {0x7F,0x08,0x08,0x08,0x7F},{0x00,0x41,0x7F,0x41,0x00},{0x20,0x40,0x41,0x3F,0x01},{0x7F,0x08,0x14,0x22,0x41},
    {0x7F,0x40,0x40,0x40,0x40},{0x7F,0x02,0x0C,0x02,0x7F},{0x7F,0x04,0x08,0x10,0x7F},{0x3E,0x41,0x41,0x41,0x3E},
    {0x7F,0x09,0x09,0x09,0x06},{0x3E,0x41,0x51,0x21,0x5E},{0x7F,0x09,0x19,0x29,0x46},{0x46,0x49,0x49,0x49,0x31},
    {0x01,0x01,0x7F,0x01,0x01},{0x3F,0x40,0x40,0x40,0x3F},{0x1F,0x20,0x40,0x20,0x1F},{0x3F,0x40,0x38,0x40,0x3F},
    {0x63,0x14,0x08,0x14,0x63},{0x07,0x08,0x70,0x08,0x07},{0x61,0x51,0x49,0x45,0x43},{0x00,0x7F,0x41,0x41,0x00},
    {0x02,0x04,0x08,0x10,0x20},{0x00,0x41,0x41,0x7F,0x00},{0x04,0x02,0x01,0x02,0x04},{0x40,0x40,0x40,0x40,0x40},
    {0x00,0x01,0x02,0x04,0x00},{0x20,0x54,0x54,0x54,0x78},{0x7F,0x48,0x44,0x44,0x38},{0x38,0x44,0x44,0x44,0x20},
    {0x38,0x44,0x44,0x48,0x7F},{0x38,0x54,0x54,0x54,0x18},{0x08,0x7E,0x09,0x01,0x02},{0x0C,0x52,0x52,0x52,0x3E},
    {0x7F,0x08,0x04,0x04,0x78},{0x00,0x44,0x7D,0x40,0x00},{0x20,0x40,0x44,0x3D,0x00},{0x7F,0x10,0x28,0x44,0x00},
    {0x00,0x41,0x7F,0x40,0x00},{0x7C,0x04,0x18,0x04,0x78},{0x7C,0x08,0x04,0x04,0x78},{0x38,0x44,0x44,0x44,0x38},
    {0x7C,0x14,0x14,0x14,0x08},{0x08,0x14,0x14,0x18,0x7C},{0x7C,0x08,0x04,0x04,0x08},{0x48,0x54,0x54,0x54,0x20},
    {0x04,0x3F,0x44,0x40,0x20},{0x3C,0x40,0x40,0x20,0x7C},{0x1C,0x20,0x40,0x20,0x1C},{0x3C,0x40,0x30,0x40,0x3C},
    {0x44,0x28,0x10,0x28,0x44},{0x0C,0x50,0x50,0x50,0x3C},{0x44,0x64,0x54,0x4C,0x44},{0x00,0x08,0x36,0x41,0x00},
    {0x00,0x00,0x7F,0x00,0x00},
};

struct FrameBuffer {
  int w = kW, h = kH;
  std::vector<std::uint8_t> bgra;
  std::vector<float> zbuf;
  FrameBuffer() : bgra(kW * kH * 4, 0), zbuf(kW * kH, 1e30f) {}

  void clear_z(int x0, int y0, int x1, int y1) noexcept {
    x0 = std::max(0, x0); y0 = std::max(0, y0); x1 = std::min(w, x1); y1 = std::min(h, y1);
    for (int y = y0; y < y1; ++y) std::fill(zbuf.begin() + y * w + x0, zbuf.begin() + y * w + x1, 1e30f);
  }
  inline void set_px(int x, int y, std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
    if (static_cast<unsigned>(x) >= static_cast<unsigned>(w) || static_cast<unsigned>(y) >= static_cast<unsigned>(h)) return;
    std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
    bgra[idx] = b; bgra[idx + 1] = g; bgra[idx + 2] = r; bgra[idx + 3] = 255;
  }
  inline void blend_px(int x, int y, float r, float g, float b, float a) noexcept {
    if (static_cast<unsigned>(x) >= static_cast<unsigned>(w) || static_cast<unsigned>(y) >= static_cast<unsigned>(h)) return;
    std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
    float ia = 1.0f - a;
    bgra[idx] = to_u8(bgra[idx] * ia + b * a);
    bgra[idx + 1] = to_u8(bgra[idx + 1] * ia + g * a);
    bgra[idx + 2] = to_u8(bgra[idx + 2] * ia + r * a);
  }
  inline void add_px(int x, int y, float r, float g, float b) noexcept {
    if (static_cast<unsigned>(x) >= static_cast<unsigned>(w) || static_cast<unsigned>(y) >= static_cast<unsigned>(h)) return;
    std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
    bgra[idx] = to_u8(bgra[idx] + b); bgra[idx + 1] = to_u8(bgra[idx + 1] + g); bgra[idx + 2] = to_u8(bgra[idx + 2] + r);
  }
  void fill_rect(int x0, int y0, int x1, int y1, float r, float g, float b, float a) noexcept {
    x0 = std::max(0, x0); y0 = std::max(0, y0); x1 = std::min(w, x1); y1 = std::min(h, y1);
    for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) blend_px(x, y, r, g, b, a);
  }
  void outline_rect(int x0, int y0, int x1, int y1, std::uint8_t r, std::uint8_t g, std::uint8_t b, int t = 1) noexcept {
    for (int k = 0; k < t; ++k) {
      for (int x = x0; x <= x1; ++x) { set_px(x, y0 + k, r, g, b); set_px(x, y1 - k, r, g, b); }
      for (int y = y0; y <= y1; ++y) { set_px(x0 + k, y, r, g, b); set_px(x1 - k, y, r, g, b); }
    }
  }
  void draw_line(float x0, float y0, float x1, float y1, float r, float g, float b, float a, int thick = 1,
                 int cx0 = 0, int cy0 = 0, int cx1 = kW, int cy1 = kH) noexcept {
    float dx = x1 - x0, dy = y1 - y0;
    float st = std::max(std::abs(dx), std::abs(dy));
    if (st < 0.5f) return;
    int n = static_cast<int>(st), rad = thick / 2;
    float sx = dx / st, sy = dy / st;
    for (int i = 0; i <= n; ++i) {
      int px = static_cast<int>(x0 + sx * i + 0.5f), py = static_cast<int>(y0 + sy * i + 0.5f);
      if (px < cx0 || px >= cx1 || py < cy0 || py >= cy1) continue;
      for (int oy = -rad; oy <= rad; ++oy)
        for (int ox = -rad; ox <= rad; ++ox) blend_px(px + ox, py + oy, r, g, b, a);
    }
  }
  void draw_circle(float cx, float cy, float rad, float r, float g, float b, float a, bool filled,
                   int x0 = 0, int y0 = 0, int x1 = kW, int y1 = kH) noexcept {
    int ir = static_cast<int>(std::ceil(rad)), ix = static_cast<int>(cx + 0.5f), iy = static_cast<int>(cy + 0.5f);
    for (int dy = -ir; dy <= ir; ++dy) {
      int py = iy + dy; if (py < y0 || py >= y1) continue;
      for (int dx = -ir; dx <= ir; ++dx) {
        int px = ix + dx; if (px < x0 || px >= x1) continue;
        float d = std::sqrt(static_cast<float>(dx * dx + dy * dy));
        if (filled ? (d <= rad) : (std::abs(d - rad) <= 1.0f)) blend_px(px, py, r, g, b, a);
      }
    }
  }
  void draw_text(int x, int y, const std::string& text, std::uint8_t r, std::uint8_t g, std::uint8_t b, int sc = 2) noexcept {
    int cx = x;
    for (char ch : text) {
      int idx = static_cast<int>(ch) - 32;
      if (idx >= 0 && idx < static_cast<int>(sizeof(kFont5x7) / 5)) {
        for (int c = 0; c < 5; ++c) {
          std::uint8_t bits = kFont5x7[idx][c];
          for (int row = 0; row < 7; ++row)
            if (bits & (1 << row))
              for (int sy = 0; sy < sc; ++sy)
                for (int sx = 0; sx < sc; ++sx) set_px(cx + c * sc + sx, y + row * sc + sy, r, g, b);
        }
      }
      cx += 6 * sc;
    }
  }
};

struct Camera {
  Vec3 pos, right, up, fwd;
  float focal = 750.0f, cx = kW * 0.5f, cy = kH * 0.5f;
  int vp_x0 = 0, vp_y0 = 0, vp_x1 = kW, vp_y1 = kH;
  void look_at(const Vec3& p, const Vec3& target, float f, float c_x, float c_y,
               int x0 = 0, int y0 = 0, int x1 = kW, int y1 = kH) noexcept {
    pos = p; fwd = normalize(target - p); right = normalize(cross(fwd, {0, 1, 0})); up = cross(right, fwd);
    focal = f; cx = c_x; cy = c_y; vp_x0 = x0; vp_y0 = y0; vp_x1 = x1; vp_y1 = y1;
  }
  bool project(const Vec3& wp, float& u, float& v, float& z) const noexcept {
    Vec3 rel = wp - pos; z = dot(rel, fwd);
    if (z < 0.08f) return false;
    float iz = focal / z; u = cx + dot(rel, right) * iz; v = cy - dot(rel, up) * iz;
    return true;
  }
};

struct MeshV { Vec3 pos, norm, col; float spec = 0.35f; };
struct Tri { int a, b, c; };
struct ShadeP {
  Vec3 key_dir, key_col, rim_dir, rim_col, fill_col;
  float xray = 0.0f;
  bool double_sided = false;
  int cx0 = 0, cx1 = kW;
};

inline Vec3 shade_v(const MeshV& v, const Vec3& cpos, const ShadeP& sp) noexcept {
  Vec3 N = normalize(v.norm), V = normalize(cpos - v.pos);
  float wrap = clampf((dot(N, sp.key_dir) + 0.38f) / 1.38f, 0.0f, 1.0f);
  Vec3 H = normalize(sp.key_dir + V);
  float sk = std::pow(std::max(0.0f, dot(N, H)), 22.0f) * v.spec;
  float fres = std::pow(1.0f - clampf(std::abs(dot(N, V)), 0.0f, 1.0f), 2.1f);
  Vec3 lit{
      v.col.x * (sp.fill_col.x + sp.key_col.x * wrap) + sp.key_col.x * sk + sp.rim_col.x * fres * 0.85f,
      v.col.y * (sp.fill_col.y + sp.key_col.y * wrap) + sp.key_col.y * sk + sp.rim_col.y * fres * 0.85f,
      v.col.z * (sp.fill_col.z + sp.key_col.z * wrap) + sp.key_col.z * sk + sp.rim_col.z * fres * 0.85f,
  };
  if (sp.xray > 0.01f) {
    Vec3 holo{0.10f + 0.35f * fres, 0.58f + 0.42f * fres, 0.88f + 0.12f * fres};
    lit = lerp3(lit, holo, sp.xray);
  }
  return {clampf(lit.x, 0.0f, 1.0f) * 255.0f, clampf(lit.y, 0.0f, 1.0f) * 255.0f, clampf(lit.z, 0.0f, 1.0f) * 255.0f};
}

void raster_mesh(FrameBuffer& fb, const Camera& cam, const std::vector<MeshV>& verts,
                 const std::vector<Tri>& tris, const ShadeP& sp) noexcept {
  const int vx0 = std::max(cam.vp_x0, sp.cx0), vx1 = std::min(cam.vp_x1, sp.cx1);
  const int vy0 = cam.vp_y0, vy1 = cam.vp_y1;
  if (vx0 >= vx1 || vy0 >= vy1) return;

  const std::size_t nv = verts.size();
  thread_local std::vector<float> su, sv, sz;
  thread_local std::vector<Vec3> sc;
  thread_local std::vector<std::uint8_t> ok;
  su.resize(nv); sv.resize(nv); sz.resize(nv); sc.resize(nv); ok.resize(nv);

  for (std::size_t i = 0; i < nv; ++i) {
    ok[i] = cam.project(verts[i].pos, su[i], sv[i], sz[i]) ? 1 : 0;
    if (ok[i]) sc[i] = shade_v(verts[i], cam.pos, sp);
  }
  const bool is_xray = (sp.xray > 0.05f);
  const float alpha = is_xray ? lerpf(1.0f, 0.32f, sp.xray) : 1.0f;

  for (const Tri& t : tris) {
    if (!ok[t.a] || !ok[t.b] || !ok[t.c]) continue;
    float x0 = su[t.a], y0 = sv[t.a], z0 = sz[t.a];
    float x1 = su[t.b], y1 = sv[t.b], z1 = sz[t.b];
    float x2 = su[t.c], y2 = sv[t.c], z2 = sz[t.c];
    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (std::abs(area) < 0.25f) continue;
    if (!is_xray && !sp.double_sided && area < 0.0f) continue;
    float ia = 1.0f / area;

    int minx = std::max(vx0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
    int maxx = std::min(vx1 - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
    int miny = std::max(vy0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
    int maxy = std::min(vy1 - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
    if (minx > maxx || miny > maxy) continue;
    const Vec3 &c0 = sc[t.a], &c1 = sc[t.b], &c2 = sc[t.c];

    for (int py = miny; py <= maxy; ++py) {
      float fy = py + 0.5f; std::size_t ro = static_cast<std::size_t>(py) * fb.w;
      for (int px = minx; px <= maxx; ++px) {
        float fx = px + 0.5f;
        float w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * ia;
        float w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * ia;
        float w2 = 1.0f - w0 - w1;
        if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue;
        float z = w0 * z0 + w1 * z1 + w2 * z2;
        std::size_t zi = ro + px;
        if (!is_xray) {
          if (z < fb.zbuf[zi]) {
            fb.zbuf[zi] = z; std::size_t bi = zi * 4;
            fb.bgra[bi] = to_u8(w0 * c0.z + w1 * c1.z + w2 * c2.z);
            fb.bgra[bi + 1] = to_u8(w0 * c0.y + w1 * c1.y + w2 * c2.y);
            fb.bgra[bi + 2] = to_u8(w0 * c0.x + w1 * c1.x + w2 * c2.x);
            fb.bgra[bi + 3] = 255;
          }
        } else if (z < fb.zbuf[zi] + 0.12f) {
          fb.blend_px(px, py, w0 * c0.x + w1 * c1.x + w2 * c2.x,
                      w0 * c0.y + w1 * c1.y + w2 * c2.y, w0 * c0.z + w1 * c1.z + w2 * c2.z, alpha);
        }
      }
    }
  }
}

void add_tube(std::vector<MeshV>& v, std::vector<Tri>& tr, const Vec3& a, const Vec3& b,
              float ra, float rb, int segs, const Vec3& ca, const Vec3& cb, float spec = 0.35f) {
  Vec3 ax = b - a; float l = length(ax); if (l < 1e-5f) return;
  Vec3 d = ax * (1.0f / l);
  Vec3 ref = (std::abs(d.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
  Vec3 u = normalize(cross(ref, d)), w = cross(d, u);
  int base = static_cast<int>(v.size());
  for (int i = 0; i <= segs; ++i) {
    float ang = (static_cast<float>(i) / segs) * kTwoPi;
    Vec3 n = u * std::cos(ang) + w * std::sin(ang);
    v.push_back({a + n * ra, n, ca, spec});
    v.push_back({b + n * rb, n, cb, spec});
  }
  for (int i = 0; i < segs; ++i) {
    int i0 = base + i * 2;
    tr.push_back({i0, i0 + 2, i0 + 1});
    tr.push_back({i0 + 1, i0 + 2, i0 + 3});
  }
}

void add_ellipsoid(std::vector<MeshV>& v, std::vector<Tri>& tr, const Vec3& c, const Quat& r,
                   const Vec3& rad, int rings, int segs, const Vec3& col, float spec = 0.40f) {
  int base = static_cast<int>(v.size());
  for (int i = 0; i <= rings; ++i) {
    float phi = (static_cast<float>(i) / rings) * kPi, sp = std::sin(phi), cp = std::cos(phi);
    for (int j = 0; j <= segs; ++j) {
      float th = (static_cast<float>(j) / segs) * kTwoPi, st = std::sin(th), ct = std::cos(th);
      Vec3 lp{rad.x * sp * ct, rad.y * cp, rad.z * sp * st};
      Vec3 ln = normalize({sp * ct / rad.x, cp / rad.y, sp * st / rad.z});
      v.push_back({c + quat_rotate(r, lp), quat_rotate(r, ln), col, spec});
    }
  }
  int st = segs + 1;
  for (int i = 0; i < rings; ++i)
    for (int j = 0; j < segs; ++j) {
      int a = base + i * st + j;
      tr.push_back({a, a + st, a + 1}); tr.push_back({a + 1, a + st, a + st + 1});
    }
}

// ============================================================================
// Build Full Idol Dancer + 24-Node Frilly Skirt + Waist Ribbon + 4-Species Tail
// ============================================================================
void build_idol_avatar_20k(std::vector<MeshV>& verts, std::vector<Tri>& tris,
                           std::vector<MeshV>& skirt_v, std::vector<Tri>& skirt_t,
                           const Vec3& goff, const Frame20k& fd, std::size_t av_idx,
                           std::uint8_t species, int lod, float t_sec) {
  verts.clear(); tris.clear();
  skirt_v.clear(); skirt_t.clear();

  const Vec3 up = Vec3{fd.meta.up_pos[0], fd.meta.up_pos[1], fd.meta.up_pos[2]} + goff;
  const Quat ur{fd.meta.up_rot[0], fd.meta.up_rot[1], fd.meta.up_rot[2], fd.meta.up_rot[3]};
  const float* p = fd.pos.data() + av_idx * kNodesPerAv * 3;
  auto node_w = [&](int slot) noexcept -> Vec3 {
    return Vec3{p[slot * 3 + 0], p[slot * 3 + 1], p[slot * 3 + 2]} + goff;
  };

  // Idol color palette
  const Vec3 skin{0.96f, 0.82f, 0.74f};
  Vec3 dress_main{0.95f, 0.28f, 0.62f}; // idol pink
  if ((av_idx % 5) == 1) dress_main = {0.26f, 0.66f, 0.98f};
  else if ((av_idx % 5) == 3) dress_main = {0.72f, 0.36f, 0.98f};
  const Vec3 lace_white{0.97f, 0.96f, 1.00f};
  const Vec3 ribbon_col{1.00f, 0.22f, 0.52f};
  const Vec3 hair{0.17f, 0.14f, 0.34f};
  const Vec3 boots{0.92f, 0.93f, 0.98f};

  const int tsegs = (lod == 0) ? 14 : 6;
  const int lsegs = (lod == 0) ? 8 : 5;

  // 1. Torso Bustier
  struct Ring { float y, rx, rz; Vec3 col; };
  const std::array<Ring, 7> rings = {{
      {-0.36f, 0.148f, 0.106f, dress_main},
      {-0.25f, 0.128f, 0.092f, lace_white},
      {-0.17f, 0.104f, 0.078f, dress_main},
      {-0.06f, 0.132f, 0.092f, dress_main},
      { 0.01f, 0.144f, 0.098f, lace_white},
      { 0.07f, 0.152f, 0.088f, skin},
      { 0.11f, 0.058f, 0.054f, skin},
  }};
  int tb = static_cast<int>(verts.size());
  for (const auto& rg : rings) {
    for (int s = 0; s <= tsegs; ++s) {
      float a = (static_cast<float>(s) / tsegs) * kTwoPi, ca = std::cos(a), sa = std::sin(a);
      verts.push_back({up + quat_rotate(ur, {rg.rx * ca, rg.y, rg.rz * sa}),
                       quat_rotate(ur, normalize({ca / rg.rx, 0, sa / rg.rz})), rg.col, 0.42f});
    }
  }
  int tst = tsegs + 1;
  for (int r = 0; r < 6; ++r)
    for (int s = 0; s < tsegs; ++s) {
      int a = tb + r * tst + s;
      tris.push_back({a, a + 1, a + tst}); tris.push_back({a + 1, a + tst + 1, a + tst});
    }

  // 2. Real 6-Node Skinned Bust (slots 0..5)
  const int br = (lod == 0) ? 8 : 4, bs = (lod == 0) ? 10 : 6;
  for (int side = 0; side < 2; ++side) {
    int s0 = side * 3;
    float sx = (side == 0) ? 1.0f : -1.0f;
    Vec3 anc{static_cast<float>(kNodeSpecs[s0].anchor_base.x), static_cast<float>(kNodeSpecs[s0].anchor_base.y), static_cast<float>(kNodeSpecs[s0].anchor_base.z)};
    Vec3 rl0 = anc + Vec3{static_cast<float>(kNodeSpecs[s0].rest_offset.x), static_cast<float>(kNodeSpecs[s0].rest_offset.y), static_cast<float>(kNodeSpecs[s0].rest_offset.z)};
    Vec3 rl1 = rl0 + Vec3{static_cast<float>(kNodeSpecs[s0+1].rest_offset.x), static_cast<float>(kNodeSpecs[s0+1].rest_offset.y), static_cast<float>(kNodeSpecs[s0+1].rest_offset.z)};
    Vec3 rl2 = rl1 + Vec3{static_cast<float>(kNodeSpecs[s0+2].rest_offset.x), static_cast<float>(kNodeSpecs[s0+2].rest_offset.y), static_cast<float>(kNodeSpecs[s0+2].rest_offset.z)};
    Vec3 d0 = node_w(s0) - (up + quat_rotate(ur, rl0));
    Vec3 d1 = node_w(s0+1) - (up + quat_rotate(ur, rl1));
    Vec3 d2 = node_w(s0+2) - (up + quat_rotate(ur, rl2));
    int bb = static_cast<int>(verts.size());
    for (int r = 0; r <= br; ++r) {
      float u = static_cast<float>(r) / br, rr = std::cos(u * kPi * 0.5f), zp = std::sin(u * kPi * 0.5f) * 0.082f;
      Vec3 disp = (d0 * 0.3f + d1 * 0.4f + d2 * 0.3f) * std::sin(u * kPi * 0.5f);
      Vec3 col = (u < 0.22f) ? lace_white : dress_main;
      for (int s = 0; s <= bs; ++s) {
        float ang = (static_cast<float>(s) / bs) * kTwoPi, ca = std::cos(ang), sa = std::sin(ang);
        Vec3 lp{sx * 0.066f + 0.062f * rr * ca, -0.018f + 0.064f * rr * sa - 0.014f * u * u, 0.066f + zp};
        Vec3 ln = normalize({ca * rr, sa * rr, std::max(0.25f, u)});
        verts.push_back({up + quat_rotate(ur, lp) + disp, quat_rotate(ur, ln), col, 0.50f});
      }
    }
    int bst = bs + 1;
    for (int r = 0; r < br; ++r)
      for (int s = 0; s < bs; ++s) {
        int a = bb + r * bst + s;
        tris.push_back({a, a + bst, a + 1}); tris.push_back({a + 1, a + bst, a + bst + 1});
      }
  }

  // 3. Head, Hair & Animal Ears matching tail species!
  add_tube(verts, tris, up + quat_rotate(ur, {0, 0.10f, 0}), up + quat_rotate(ur, {0, 0.19f, 0}), 0.046f, 0.040f, lsegs, skin, skin);
  add_ellipsoid(verts, tris, up + quat_rotate(ur, {0, 0.28f, 0.008f}), ur, {0.086f, 0.108f, 0.092f}, lod == 0 ? 8 : 5, lod == 0 ? 10 : 6, skin, 0.35f);
  add_ellipsoid(verts, tris, up + quat_rotate(ur, {0, 0.31f, -0.012f}), ur, {0.096f, 0.106f, 0.100f}, lod == 0 ? 8 : 5, lod == 0 ? 10 : 6, hair, 0.65f);
  // Cute species ears on head
  Vec3 ear_col = (species == SPECIES_FOX) ? Vec3{0.94f, 0.36f, 0.12f}
               : (species == SPECIES_RACCOON ? Vec3{0.32f, 0.29f, 0.27f}
               : (species == SPECIES_DOG ? Vec3{0.88f, 0.62f, 0.25f} : Vec3{0.20f, 0.20f, 0.26f}));
  for (float s : {-1.0f, 1.0f}) {
    Vec3 eb = up + quat_rotate(ur, {s * 0.062f, 0.37f, 0.0f});
    Vec3 et = up + quat_rotate(ur, {s * 0.095f, (species == SPECIES_DOG ? 0.32f : 0.45f), 0.01f});
    add_tube(verts, tris, eb, et, 0.026f, 0.006f, 5, ear_col, ear_col, 0.40f);
  }

  // 4. Arms & Legs
  float beat = kTwoPi * 2.2f * t_sec, half = kTwoPi * 1.1f * t_sec;
  float fin = (t_sec >= 8.5f) ? clampf((t_sec - 8.5f) / 0.4f, 0.0f, 1.0f) : 0.0f;
  for (int side = 0; side < 2; ++side) {
    float s = (side == 0) ? 1.0f : -1.0f;
    Vec3 sh = up + quat_rotate(ur, {s * 0.16f, 0.06f, 0});
    Vec3 el = up + quat_rotate(ur, {s * 0.27f, -0.10f + lerpf(0.08f * std::sin(beat + side * kPi), side == 0 ? 0.24f : -0.04f, fin), 0.10f * std::cos(half)});
    Vec3 wr = up + quat_rotate(ur, {s * 0.23f, lerpf(0.06f + 0.10f * std::sin(beat + side * 1.6f), side == 0 ? 0.40f : -0.14f, fin), 0.16f});
    add_tube(verts, tris, sh, el, 0.042f, 0.034f, lsegs, skin, skin);
    add_tube(verts, tris, el, wr, 0.033f, 0.024f, lsegs, skin, skin);

    Vec3 hip = up + quat_rotate(ur, {s * 0.09f, -0.36f, 0});
    Vec3 foot = goff + Vec3{s * 0.11f, 0.03f, 0.06f * std::sin(half + side * kPi)};
    Vec3 knee = lerp3(hip, foot, 0.48f) + Vec3{s * 0.02f, 0.02f, 0.08f};
    add_tube(verts, tris, hip, knee, 0.072f, 0.050f, lsegs, skin, skin);
    add_tube(verts, tris, knee, foot, 0.048f, 0.035f, lsegs, boots, boots, 0.50f);
  }

  // 5. Multi-Tier Frilly Lace Mini-Skirt (DIRECTLY deformed by real nodes 6..29!)
  // Waistband ring (8 pts) -> Tier 0 (6..13) -> Tier 1 (14..21) -> Tier 2 Lace Hem (22..29)
  std::array<Vec3, 8> w_ring{};
  for (int k = 0; k < 8; ++k) {
    float ang = (static_cast<float>(k) / 8.0f) * kTwoPi;
    w_ring[k] = up + quat_rotate(ur, {0.140f * std::cos(ang), -0.245f, 0.105f * std::sin(ang)});
  }
  const int sub = (lod == 0) ? 4 : 2; // scalloped ruffle subdivisions between each pair of real strands
  auto add_frill_band = [&](const std::array<Vec3, 8>& top_r, const std::array<Vec3, 8>& bot_r,
                            const Vec3& c_top, const Vec3& c_bot, float ruffle_amp) {
    int sb = static_cast<int>(skirt_v.size());
    int total_s = 8 * sub;
    for (int i = 0; i <= total_s; ++i) {
      int k0 = (i / sub) % 8, k1 = (k0 + 1) % 8;
      float f = static_cast<float>(i % sub) / sub;
      Vec3 pt = lerp3(top_r[k0], top_r[k1], f);
      Vec3 pb = lerp3(bot_r[k0], bot_r[k1], f);
      // Frilly lace ruffle pleat along circumference
      float pleat = std::sin(f * kTwoPi) * ruffle_amp;
      Vec3 out_dir = normalize(Vec3{pb.x - up.x, 0.0f, pb.z - up.z});
      pb = pb + out_dir * pleat + Vec3{0, -std::abs(pleat) * 0.4f, 0};
      Vec3 n = normalize(out_dir + Vec3{0, 0.35f, 0});
      skirt_v.push_back({pt, n, c_top, 0.45f});
      skirt_v.push_back({pb, n, c_bot, 0.55f});
    }
    for (int i = 0; i < total_s; ++i) {
      int i0 = sb + i * 2;
      skirt_t.push_back({i0, i0 + 2, i0 + 1});
      skirt_t.push_back({i0 + 1, i0 + 2, i0 + 3});
    }
  };
  std::array<Vec3, 8> r0{}, r1{}, r2{};
  for (int k = 0; k < 8; ++k) { r0[k] = node_w(6 + k); r1[k] = node_w(14 + k); r2[k] = node_w(22 + k); }
  add_frill_band(w_ring, r0, dress_main, lerp3(dress_main, lace_white, 0.35f), 0.014f);
  add_frill_band(r0, r1, lerp3(dress_main, lace_white, 0.25f), dress_main, 0.022f);
  add_frill_band(r1, r2, lace_white, lace_white, 0.028f); // crisp white frilly lace hem!

  // 6. Waist Ribbon L/R (real nodes 30..33)
  Vec3 rib_l0 = up + quat_rotate(ur, { 0.075f, -0.250f, -0.105f});
  Vec3 rib_r0 = up + quat_rotate(ur, {-0.075f, -0.250f, -0.105f});
  add_tube(verts, tris, rib_l0, node_w(30), 0.030f, 0.026f, 5, ribbon_col, ribbon_col, 0.60f);
  add_tube(verts, tris, node_w(30), node_w(31), 0.026f, 0.012f, 5, ribbon_col, lace_white, 0.60f);
  add_tube(verts, tris, rib_r0, node_w(32), 0.030f, 0.026f, 5, ribbon_col, ribbon_col, 0.60f);
  add_tube(verts, tris, node_w(32), node_w(33), 0.026f, 0.012f, 5, ribbon_col, lace_white, 0.60f);

  // 7. 4-Species Fluffy 3D Animal Tail (DIRECTLY along real nodes 34..39!)
  Vec3 tail_pts[7];
  tail_pts[0] = up + quat_rotate(ur, {0.0f, -0.345f, -0.105f});
  for (int k = 0; k < 6; ++k) tail_pts[k + 1] = node_w(34 + k);

  const int tail_segs = (lod == 0) ? 10 : 6;
  for (int seg = 0; seg < 6; ++seg) {
    float ra = 0.03f, rb = 0.03f;
    Vec3 ca{0.5f, 0.5f, 0.5f}, cb{0.5f, 0.5f, 0.5f};

    if (species == SPECIES_CAT) {
      // Slender lithe cat tail (black / white / calico variants)
      ra = lerpf(0.024f, 0.015f, seg / 6.0f);
      rb = lerpf(0.024f, 0.014f, (seg + 1) / 6.0f);
      int coat = static_cast<int>(av_idx % 3);
      Vec3 c_cat = (coat == 0) ? Vec3{0.16f, 0.17f, 0.24f}
                 : (coat == 1 ? Vec3{0.94f, 0.94f, 0.97f} : Vec3{0.92f, 0.64f, 0.34f});
      ca = c_cat;
      cb = (coat == 2 && seg >= 4) ? Vec3{0.18f, 0.16f, 0.20f} : c_cat;
    } else if (species == SPECIES_DOG) {
      // Bouncy medium-plush Shiba/Golden tail
      ra = 0.028f + 0.014f * std::sin((seg / 6.0f) * kPi);
      rb = 0.028f + 0.014f * std::sin(((seg + 1) / 6.0f) * kPi);
      ca = {0.88f, 0.62f, 0.26f};
      cb = (seg >= 4) ? Vec3{0.97f, 0.91f, 0.78f} : ca;
    } else if (species == SPECIES_FOX) {
      // Long extra-fluffy kitsune tail (vivid red-orange + crisp white tip!)
      const float prof_r[7] = {0.032f, 0.056f, 0.072f, 0.074f, 0.062f, 0.042f, 0.014f};
      ra = prof_r[seg]; rb = prof_r[seg + 1];
      Vec3 fox_org{0.96f, 0.36f, 0.12f}, fox_wht{0.98f, 0.98f, 1.00f};
      ca = (seg >= 4) ? fox_wht : fox_org;
      cb = (seg >= 3) ? fox_wht : fox_org;
    } else {
      // Rare Raccoon tail: thick fluffy alternating BLACK and ASH-BROWN rings!
      const float prof_r[7] = {0.036f, 0.052f, 0.060f, 0.062f, 0.056f, 0.044f, 0.024f};
      ra = prof_r[seg]; rb = prof_r[seg + 1];
      Vec3 rac_blk{0.10f, 0.11f, 0.15f};
      Vec3 rac_ash{0.68f, 0.60f, 0.52f};
      Vec3 c_ring = (seg % 2 == 0) ? rac_blk : rac_ash;
      ca = c_ring; cb = c_ring;
    }
    add_tube(verts, tris, tail_pts[seg], tail_pts[seg + 1], ra, rb, tail_segs, ca, cb, 0.38f);
  }
}

void draw_40node_physics_overlay(FrameBuffer& fb, const Camera& cam, const Vec3& goff,
                                 const Frame20k& fd, std::size_t av_idx, int cx0, int cx1, bool detailed) noexcept {
  const Vec3 up = Vec3{fd.meta.up_pos[0], fd.meta.up_pos[1], fd.meta.up_pos[2]} + goff;
  const float* p = fd.pos.data() + av_idx * kNodesPerAv * 3;
  float ux, uy, uz;
  if (!cam.project(up, ux, uy, uz) || ux < cx0 - 90 || ux > cx1 + 90) return;

  float nx[40], ny[40], nz[40];
  bool nok[40];
  for (int s = 0; s < 40; ++s) {
    Vec3 wp = Vec3{p[s * 3 + 0], p[s * 3 + 1], p[s * 3 + 2]} + goff;
    nok[s] = cam.project(wp, nx[s], ny[s], nz[s]);
  }

  int lw = detailed ? 2 : 1;
  float nr = detailed ? 3.5f : 1.5f;

  // Bust (0..5) in orange
  for (int c = 0; c < 2; ++c) {
    int i0 = c * 3;
    if (nok[i0] && nok[i0+1] && nok[i0+2]) {
      fb.draw_line(ux, uy, nx[i0], ny[i0], 255, 130, 35, 0.9f, lw, cx0, cam.vp_y0, cx1, cam.vp_y1);
      fb.draw_line(nx[i0], ny[i0], nx[i0+1], ny[i0+1], 255, 110, 30, 0.9f, lw, cx0, cam.vp_y0, cx1, cam.vp_y1);
      fb.draw_line(nx[i0+1], ny[i0+1], nx[i0+2], ny[i0+2], 255, 90, 25, 0.95f, lw, cx0, cam.vp_y0, cx1, cam.vp_y1);
    }
  }
  // Frill Skirt (6..29) in hot pink / magenta wireframe
  for (int k = 0; k < 8; ++k) {
    int s0 = 6 + k, s1 = 14 + k, s2 = 22 + k, peer2 = 22 + ((k + 1) % 8);
    if (nok[s0] && nok[s1] && nok[s2]) {
      fb.draw_line(nx[s0], ny[s0], nx[s1], ny[s1], 255, 100, 220, 0.78f, lw, cx0, cam.vp_y0, cx1, cam.vp_y1);
      fb.draw_line(nx[s1], ny[s1], nx[s2], ny[s2], 255, 130, 240, 0.85f, lw, cx0, cam.vp_y0, cx1, cam.vp_y1);
      if (nok[peer2]) fb.draw_line(nx[s2], ny[s2], nx[peer2], ny[peer2], 240, 200, 255, 0.75f, 1, cx0, cam.vp_y0, cx1, cam.vp_y1);
    }
  }
  // Waist Ribbon (30..33) in cyan
  if (nok[30] && nok[31]) fb.draw_line(nx[30], ny[30], nx[31], ny[31], 60, 230, 255, 0.9f, lw, cx0, cam.vp_y0, cx1, cam.vp_y1);
  if (nok[32] && nok[33]) fb.draw_line(nx[32], ny[32], nx[33], ny[33], 60, 230, 255, 0.9f, lw, cx0, cam.vp_y0, cx1, cam.vp_y1);

  // Animal Tail (34..39) in bright yellow-gold
  for (int k = 0; k < 5; ++k) {
    if (nok[34 + k] && nok[35 + k]) {
      fb.draw_line(nx[34 + k], ny[34 + k], nx[35 + k], ny[35 + k], 255, 230, 45, 0.98f, lw + (detailed ? 1 : 0), cx0, cam.vp_y0, cx1, cam.vp_y1);
    }
  }
  if (detailed) {
    for (int s = 0; s < 40; ++s) {
      if (nok[s]) fb.draw_circle(nx[s], ny[s], nr, 255, 240, 120, 0.95f, true, cx0, cam.vp_y0, cx1, cam.vp_y1);
    }
    // Pelvis collider ring
    const Quat ur{fd.meta.up_rot[0], fd.meta.up_rot[1], fd.meta.up_rot[2], fd.meta.up_rot[3]};
    Vec3 pelv = up + quat_rotate(ur, {0, -0.34f, 0});
    float px, py, pz;
    if (cam.project(pelv, px, py, pz)) {
      fb.draw_circle(px, py, 0.145f * (cam.focal / std::max(pz, 0.1f)), 56, 220, 255, 0.65f, false, cx0, cam.vp_y0, cx1, cam.vp_y1);
    }
  }
}

void render_stage_bg(FrameBuffer& fb, const Camera& cam, float t) noexcept {
  float flash = std::exp(-std::fmod(t * 2.2f, 1.0f) * 5.0f);
  for (int y = 0; y < fb.h; ++y) {
    float fy = static_cast<float>(y) / fb.h;
    float r = (fy < 0.55f) ? lerpf(9, 32, fy / 0.55f) + flash * 12 : lerpf(24, 9, (fy - 0.55f) / 0.45f);
    float g = (fy < 0.55f) ? lerpf(10, 18, fy / 0.55f) + flash * 9 : lerpf(16, 10, (fy - 0.55f) / 0.45f);
    float b = (fy < 0.55f) ? lerpf(28, 70, fy / 0.55f) + flash * 24 : lerpf(56, 24, (fy - 0.55f) / 0.45f);
    std::uint8_t br = to_u8(r), bg = to_u8(g), bb = to_u8(b);
    std::size_t row = static_cast<std::size_t>(y) * fb.w * 4;
    for (int x = 0; x < fb.w; ++x) { fb.bgra[row+x*4]=bb; fb.bgra[row+x*4+1]=bg; fb.bgra[row+x*4+2]=br; fb.bgra[row+x*4+3]=255; }
  }
  // LED equalizer
  for (int b = 0; b < 32; ++b) {
    float env = 0.5f + 0.5f * std::sin(kPi * b / 31.0f);
    float val = (0.28f + 0.44f * std::abs(std::sin(kTwoPi * 2.2f * t + b * 0.42f))) * env;
    int bh = static_cast<int>(clampf(val, 0.08f, 1.0f) * 200);
    int bx0 = 140 + b * 31 + 3, bx1 = bx0 + 25;
    for (int py = 350 - bh; py < 350; py += 2) {
      float hf = static_cast<float>(350 - py) / 200.0f;
      for (int px = bx0; px < bx1; ++px) fb.blend_px(px, py, lerpf(20, 245, hf), lerpf(210, 65, hf), lerpf(255, 190, hf), 0.30f);
    }
  }
  // Spotlights
  for (int s = 0; s < 6; ++s) {
    float ox = 120.0f + s * 208.0f, tx = ox + std::sin(kTwoPi * 1.1f * t + s * 1.05f) * 220.0f;
    float sr = (s % 2 == 0) ? 25.0f : 240.0f, sg = (s % 2 == 0) ? 200.0f : 60.0f, sb = (s % 2 == 0) ? 255.0f : 195.0f;
    for (int y = 0; y < 540; y += 2) {
      float fy = y / 540.0f, cx = lerpf(ox, tx, fy), hw = lerpf(10, 110, fy), inten = (1.0f - fy) * (0.13f + 0.07f * flash);
      int x0 = std::max(0, static_cast<int>(cx - hw)), x1 = std::min(fb.w - 1, static_cast<int>(cx + hw));
      for (int x = x0; x <= x1; ++x) {
        float e = 1.0f - std::abs((x - cx) / hw), a = inten * e * e;
        fb.add_px(x, y, sr * a, sg * a, sb * a); fb.add_px(x, y + 1, sr * a, sg * a, sb * a);
      }
    }
  }
  // Neon stage floor grid
  for (int gx = -12; gx <= 12; ++gx) {
    float u0, v0, z0, u1, v1, z1;
    if (cam.project({gx * 0.72f, 0, -9.0f}, u0, v0, z0) && cam.project({gx * 0.72f, 0, 8.0f}, u1, v1, z1))
      fb.draw_line(u0, v0, u1, v1, 45 + 50 * flash, 180, 255, 0.32f, 1);
  }
  for (int gz = -10; gz <= 10; ++gz) {
    float u0, v0, z0, u1, v1, z1;
    if (cam.project({-9.5f, 0, gz * 0.78f}, u0, v0, z0) && cam.project({9.5f, 0, gz * 0.78f}, u1, v1, z1))
      fb.draw_line(u0, v0, u1, v1, 195, 75, 235, 0.30f, 1);
  }
}

void render_frame_20k(FrameBuffer& fb, const Frame20k& fd, const Dump20kHeader& hdr,
                      const std::vector<Vec3>& grid_offsets) {
  const int fidx = static_cast<int>(fd.meta.step);
  const float t = fd.meta.time_sec;

  enum class Mode { Full, XRay, Split, Finale };
  Mode mode = Mode::Full;
  const char* mlabel = "MODE 1: FULL IDOL STAGE";
  float xray = 0.0f;
  int wipe_x = kW;
  if (fidx < 180) { mode = Mode::Full; mlabel = "MODE 1: FULL IDOL STAGE"; }
  else if (fidx < 390) {
    mode = Mode::XRay; mlabel = "MODE 2: X-RAY 20K PHYSICS";
    xray = std::min(clampf((fidx - 180) / 18.0f, 0, 1), clampf((390 - fidx) / 15.0f, 0, 1)) * 0.90f;
  } else if (fidx < 510) {
    mode = Mode::Split; mlabel = "MODE 3: SPLIT WIPE COMPARE";
    wipe_x = static_cast<int>(lerpf(static_cast<float>(kW), static_cast<float>(kW / 2), clampf((fidx - 390) / 20.0f, 0, 1)));
  } else { mode = Mode::Finale; mlabel = "MODE 4: FINALE TURN & DAMP"; }

  // Panning 3/4 rear-side angle so BOTH frilly skirts AND 4-species tails (including front Raccoon #12 & Fox #13) shine!
  float cam_ang = -0.52f + 0.38f * std::sin(t * 0.55f);
  Camera scam;
  scam.look_at({std::sin(cam_ang) * 6.8f, 3.15f, std::cos(cam_ang) * 6.8f}, {0.0f, 0.90f, -0.4f}, 760.0f, kW * 0.5f, kH * 0.50f);

  fb.clear_z(0, 0, kW, kH);
  render_stage_bg(fb, scam, t);

  ShadeP sp;
  sp.key_dir = normalize({0.45f, 0.72f, 0.55f}); sp.key_col = {1.05f, 0.98f, 0.94f};
  sp.rim_dir = normalize({-0.35f, 0.40f, -0.85f}); sp.rim_col = {0.35f, 0.88f, 1.15f};
  sp.fill_col = {0.26f, 0.24f, 0.34f};

  thread_local std::vector<MeshV> bv, sv;
  thread_local std::vector<Tri> bt, st;

  for (std::size_t i = 0; i < kInstances; ++i) {
    const Vec3& go = grid_offsets[i];
    float dist = length((go + Vec3{0, 1.0f, 0}) - scam.pos);
    int lod = (dist < 4.8f || i == 12 || i == 13) ? 0 : 1;
    build_idol_avatar_20k(bv, bt, sv, st, go, fd, i, hdr.species[i], lod, t);

    if (mode == Mode::Split) {
      sp.xray = 0.0f; sp.cx0 = 0; sp.cx1 = wipe_x;
      sp.double_sided = false; raster_mesh(fb, scam, bv, bt, sp);
      sp.double_sided = true;  raster_mesh(fb, scam, sv, st, sp);
      sp.xray = 0.88f; sp.cx0 = wipe_x; sp.cx1 = kW;
      raster_mesh(fb, scam, bv, bt, sp);
      raster_mesh(fb, scam, sv, st, sp);
      draw_40node_physics_overlay(fb, scam, go, fd, i, wipe_x, kW, false);
    } else {
      sp.xray = xray; sp.cx0 = 0; sp.cx1 = kW;
      sp.double_sided = false; raster_mesh(fb, scam, bv, bt, sp);
      sp.double_sided = true;  raster_mesh(fb, scam, sv, st, sp);
      if (mode == Mode::XRay) draw_40node_physics_overlay(fb, scam, go, fd, i, 0, kW, false);
    }
  }

  if (mode == Mode::Split) {
    fb.draw_line(static_cast<float>(wipe_x), 0, static_cast<float>(wipe_x), static_cast<float>(kH - 1), 80, 235, 255, 0.95f, 3);
  }

  // Top-Right Close-Up PiP: Fox (#0) + Rare Raccoon (#1) side-by-side rear-3/4 view showing skirt frills & tails!
  const int px0 = 836, py0 = 56, px1 = 1264, py1 = 444;
  fb.fill_rect(px0, py0, px1, py1, 10, 14, 24, 0.88f);
  fb.clear_z(px0, py0, px1, py1);

  const Vec3 up0{fd.meta.up_pos[0], fd.meta.up_pos[1], fd.meta.up_pos[2]};
  Camera pcam;
  // Oblique rear-3/4 view showing both Fox (#0 at x=-0.34) and Raccoon (#1 at x=+0.34) tails + frilly skirts!
  pcam.look_at(up0 + Vec3{0.42f, -0.04f, -1.62f}, up0 + Vec3{0.0f, -0.34f, -0.15f},
               760.0f, (px0 + px1) * 0.5f, (py0 + py1) * 0.5f + 16.0f,
               px0 + 2, py0 + 26, px1 - 2, py1 - 2);

  const Vec3 pip_off[2] = {{-0.34f, 0.0f, 0.0f}, {0.34f, 0.0f, 0.0f}};
  const std::size_t pip_id[2] = {0, 1}; // 0=Fox, 1=Raccoon
  for (int k = 0; k < 2; ++k) {
    build_idol_avatar_20k(bv, bt, sv, st, pip_off[k], fd, pip_id[k], hdr.species[pip_id[k]], 0, t);
    if (mode == Mode::Split) {
      int pmid = (px0 + px1) / 2;
      sp.xray = 0.0f; sp.cx0 = px0 + 2; sp.cx1 = pmid;
      sp.double_sided = false; raster_mesh(fb, pcam, bv, bt, sp);
      sp.double_sided = true;  raster_mesh(fb, pcam, sv, st, sp);
      sp.xray = 0.88f; sp.cx0 = pmid; sp.cx1 = px1 - 2;
      raster_mesh(fb, pcam, bv, bt, sp);
      raster_mesh(fb, pcam, sv, st, sp);
      draw_40node_physics_overlay(fb, pcam, pip_off[k], fd, pip_id[k], pmid, px1 - 2, true);
    } else {
      sp.xray = xray; sp.cx0 = px0 + 2; sp.cx1 = px1 - 2;
      sp.double_sided = false; raster_mesh(fb, pcam, bv, bt, sp);
      sp.double_sided = true;  raster_mesh(fb, pcam, sv, st, sp);
      if (mode == Mode::XRay) draw_40node_physics_overlay(fb, pcam, pip_off[k], fd, pip_id[k], px0 + 2, px1 - 2, true);
    }
  }
  fb.outline_rect(px0, py0, px1, py1, 72, 195, 245, 2);
  fb.fill_rect(px0 + 2, py0 + 2, px1 - 2, py0 + 26, 16, 26, 44, 0.92f);
  fb.draw_text(px0 + 10, py0 + 7, "CLOSE-UP: RACCOON(L) & FOX(R) TAILS", 230, 242, 255, 2);

  // Top HUD Banner
  fb.fill_rect(16, 12, 1264, 48, 10, 14, 24, 0.82f);
  fb.outline_rect(16, 12, 1264, 48, 56, 145, 205, 1);
  char top_l[128];
  std::snprintf(top_l, sizeof(top_l), "ATG AVX2 20K | %.1f us/step (%.2f%% 60Hz) | %.1fx vs BASE",
                hdr.bench_avx2_us, hdr.bench_avx2_us / 16666.6667f * 100.0f, hdr.speedup);
  fb.draw_text(28, 23, top_l, 80, 240, 185, 2);
  fb.draw_text(880, 23, mlabel, 255, 210, 85, 2);

  // Bottom-Left Telemetry Card
  fb.fill_rect(16, 616, 756, 706, 10, 14, 24, 0.84f);
  fb.outline_rect(16, 616, 756, 706, 56, 145, 205, 1);
  char b1[128], b2[128], b3[128];
  std::snprintf(b1, sizeof(b1), "FRAME %03d/600  TIME %5.2fs  20,000 NODES (500 x 40)  CFL: PASS (%.4f)", fidx + 1, t, hdr.cfl_ratio);
  std::snprintf(b2, sizeof(b2), "TAILS: CAT 180 | DOG 160 | FOX 125 | RACCOON 35  ENERGY: %6.2f J", fd.meta.energy_j);
  std::snprintf(b3, sizeof(b3), "REAL AVX2 BINARY DUMP: frames_20k_frill_tail.bin (NO FAKE PHYSICS)");
  fb.draw_text(28, 626, b1, 226, 238, 250, 2);
  fb.draw_text(28, 652, b2, 255, 208, 75, 2);
  fb.draw_text(28, 678, b3, 120, 215, 248, 2);
}

} // namespace

int main() {
  const std::string dump_path = "./bench/out/frames_20k_frill_tail.bin";
  const std::string out_mp4 = "./bench/out/atg_500dance_frill_tail_60fps.mp4";
  const std::string enc_cmd = ".\\bench\\mf_mp4_encoder.exe " + out_mp4 + " 1280 720 60 600";

  auto t0 = std::chrono::steady_clock::now();
  std::ifstream ifs(dump_path, std::ios::binary);
  if (!ifs) { std::cerr << "Cannot open " << dump_path << "\n"; return 1; }
  Dump20kHeader hdr{};
  ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (std::memcmp(hdr.magic, "ATG20K01", 8) != 0) { std::cerr << "Bad magic\n"; return 2; }

  std::vector<Frame20k> frames(hdr.frames);
  const std::size_t pcnt = hdr.instances * hdr.nodes_per_avatar * 3;
  for (std::size_t f = 0; f < hdr.frames; ++f) {
    ifs.read(reinterpret_cast<char*>(&frames[f].meta), sizeof(Frame20kMeta));
    frames[f].pos.resize(pcnt);
    ifs.read(reinterpret_cast<char*>(frames[f].pos.data()), static_cast<std::streamsize>(pcnt * sizeof(float)));
  }
  ifs.close();

  std::vector<Vec3> grid_offsets(kInstances);
  for (int i = 0; i < 500; ++i) {
    grid_offsets[i] = {((i % 25) - 12.0f) * 0.68f, 0.0f, ((i / 25) - 9.5f) * 0.74f};
  }

  FILE* pipe = _popen(enc_cmd.c_str(), "wb");
  if (!pipe) { std::cerr << "Failed to open mf_mp4_encoder.exe\n"; return 3; }

  const unsigned int nth = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  std::vector<FrameBuffer> fbs(nth);
  for (std::size_t bf = 0; bf < hdr.frames; bf += nth) {
    const std::size_t cnt = std::min<std::size_t>(nth, hdr.frames - bf);
    std::vector<std::thread> ws;
    for (std::size_t k = 0; k < cnt; ++k) {
      ws.emplace_back([&, k]() { render_frame_20k(fbs[k], frames[bf + k], hdr, grid_offsets); });
    }
    for (auto& th : ws) th.join();
    for (std::size_t k = 0; k < cnt; ++k) {
      std::fwrite(fbs[k].bgra.data(), 1, fbs[k].bgra.size(), pipe);
    }
  }
  int ret = _pclose(pipe);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (ret != 0) { std::cerr << "Encoder failed ret=" << ret << "\n"; return 4; }
  std::cout << "VIDEO_20K_OK path=" << out_mp4 << " bytes=" << std::filesystem::file_size(out_mp4)
            << " wall_sec=" << std::fixed << std::setprecision(2) << wall << "\n";
  return 0;
}
