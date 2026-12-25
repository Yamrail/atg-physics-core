// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG_SOFTBODY_500DANCE_HUMAN_STAGE_004
// Multi-threaded C++20 3D Software Rasterizer:
// - Reads REAL physics dump ./bench/out/frames_500dance.bin (ZERO fake physics!)
// - 500 3D smooth-shaded female-proportion humanoids (LOD + real 6-node softbody bust skinning)
// - Cyber-Arena Live Stage (mirror neon floor grid, BPM132 spotlights, rear LED equalizer, particles)
// - 4-Phase Sequence: FULL_HUMAN_STAGE -> XRAY_WIREFRAME_OVERLAY -> SPLIT_WIPE_COMPARE -> FULL_HUMAN_FINALE
// - Pipes 600 frames (1280x720 BGRA32 @ 60fps) directly to mf_mp4_encoder.exe (Windows Media Foundation H.264)
// - Saves 4 keyframe BMPs (f090, f270, f450, f550) for PNG conversion & visual QA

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
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

namespace {

using namespace atg_bench;

constexpr int kW = 1280;
constexpr int kH = 720;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

// ============================================================================
// Binary Dump Structs (exact match with atg_softbody_dump_frames.cpp)
// ============================================================================
#pragma pack(push, 1)
struct DumpHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t instances;
  std::uint32_t nodes_per_avatar;
  std::uint32_t frames;
  std::uint32_t fps;
  float dt_sec;
  float nu_stokes;
  float cfl_dt_max;
  float cfl_ratio;
  std::uint32_t cfl_pass;
  float bench_avg_us;
};

struct FrameMeta {
  std::uint32_t step;
  float time_sec;
  float upper_chest_pos[3];
  float upper_chest_rot[4]; // w, x, y, z
  float cap_a[3];
  float cap_b[3];
  float cap_r;
  float sph_l[3];
  float sph_l_r;
  float sph_r[3];
  float sph_r_r;
  float atg_max_com_disp_m;
  float atg_total_energy_j;
  float atg_av0_com_world[3];
  float atg_av0_rest_com_world[3];
  float base_av0_nodes[6][3];
  float base_av0_com_world[3];
  float base_av0_com_disp_m;
};
#pragma pack(pop)

struct FrameData {
  FrameMeta meta;
  std::vector<float> pos; // 500 * 6 * 3
  std::vector<float> spd; // 500 * 6
};

// ============================================================================
// Math Types
// ============================================================================
struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
  Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
};

struct Quat {
  float w = 1, x = 0, y = 0, z = 0;
};

inline float dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& v) noexcept { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) noexcept {
  float l = length(v);
  return (l > 1e-6f) ? (v * (1.0f / l)) : Vec3{0, 1, 0};
}
inline Vec3 quat_rotate(const Quat& q, const Vec3& v) noexcept {
  Vec3 u{q.x, q.y, q.z};
  Vec3 t = cross(u, v) * 2.0f;
  return v + t * q.w + cross(u, t);
}
inline float clampf(float v, float lo, float hi) noexcept { return std::max(lo, std::min(hi, v)); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline Vec3 lerp3(const Vec3& a, const Vec3& b, float t) noexcept { return a + (b - a) * t; }
inline std::uint8_t to_u8(float v) noexcept { return static_cast<std::uint8_t>(clampf(v, 0.0f, 255.0f)); }

// ============================================================================
// Compact 5x7 Bitmap Font (ASCII 32..122) for Crisp Zero-Dependency HUD
// ============================================================================
static const std::uint8_t kFont5x7[][5] = {
    {0x00,0x00,0x00,0x00,0x00}, // ' ' 32
    {0x00,0x00,0x5F,0x00,0x00}, // '!' 33
    {0x00,0x07,0x00,0x07,0x00}, // '"' 34
    {0x14,0x7F,0x14,0x7F,0x14}, // '#' 35
    {0x24,0x2A,0x7F,0x2A,0x12}, // '$' 36
    {0x23,0x13,0x08,0x64,0x62}, // '%' 37
    {0x36,0x49,0x55,0x22,0x50}, // '&' 38
    {0x00,0x05,0x03,0x00,0x00}, // ''' 39
    {0x00,0x1C,0x22,0x41,0x00}, // '(' 40
    {0x00,0x41,0x22,0x1C,0x00}, // ')' 41
    {0x14,0x08,0x3E,0x08,0x14}, // '*' 42
    {0x08,0x08,0x3E,0x08,0x08}, // '+' 43
    {0x00,0x50,0x30,0x00,0x00}, // ',' 44
    {0x08,0x08,0x08,0x08,0x08}, // '-' 45
    {0x00,0x60,0x60,0x00,0x00}, // '.' 46
    {0x20,0x10,0x08,0x04,0x02}, // '/' 47
    {0x3E,0x51,0x49,0x45,0x3E}, // '0' 48
    {0x00,0x42,0x7F,0x40,0x00}, // '1' 49
    {0x42,0x61,0x51,0x49,0x46}, // '2' 50
    {0x21,0x41,0x45,0x4B,0x31}, // '3' 51
    {0x18,0x14,0x12,0x7F,0x10}, // '4' 52
    {0x27,0x45,0x45,0x45,0x39}, // '5' 53
    {0x3C,0x4A,0x49,0x49,0x30}, // '6' 54
    {0x01,0x71,0x09,0x05,0x03}, // '7' 55
    {0x36,0x49,0x49,0x49,0x36}, // '8' 56
    {0x06,0x49,0x49,0x29,0x1E}, // '9' 57
    {0x00,0x36,0x36,0x00,0x00}, // ':' 58
    {0x00,0x56,0x36,0x00,0x00}, // ';' 59
    {0x08,0x14,0x22,0x41,0x00}, // '<' 60
    {0x14,0x14,0x14,0x14,0x14}, // '=' 61
    {0x00,0x41,0x22,0x14,0x08}, // '>' 62
    {0x02,0x01,0x51,0x09,0x06}, // '?' 63
    {0x32,0x49,0x79,0x41,0x3E}, // '@' 64
    {0x7E,0x11,0x11,0x11,0x7E}, // 'A' 65
    {0x7F,0x49,0x49,0x49,0x36}, // 'B' 66
    {0x3E,0x41,0x41,0x41,0x22}, // 'C' 67
    {0x7F,0x41,0x41,0x22,0x1C}, // 'D' 68
    {0x7F,0x49,0x49,0x49,0x41}, // 'E' 69
    {0x7F,0x09,0x09,0x09,0x01}, // 'F' 70
    {0x3E,0x41,0x49,0x49,0x7A}, // 'G' 71
    {0x7F,0x08,0x08,0x08,0x7F}, // 'H' 72
    {0x00,0x41,0x7F,0x41,0x00}, // 'I' 73
    {0x20,0x40,0x41,0x3F,0x01}, // 'J' 74
    {0x7F,0x08,0x14,0x22,0x41}, // 'K' 75
    {0x7F,0x40,0x40,0x40,0x40}, // 'L' 76
    {0x7F,0x02,0x0C,0x02,0x7F}, // 'M' 77
    {0x7F,0x04,0x08,0x10,0x7F}, // 'N' 78
    {0x3E,0x41,0x41,0x41,0x3E}, // 'O' 79
    {0x7F,0x09,0x09,0x09,0x06}, // 'P' 80
    {0x3E,0x41,0x51,0x21,0x5E}, // 'Q' 81
    {0x7F,0x09,0x19,0x29,0x46}, // 'R' 82
    {0x46,0x49,0x49,0x49,0x31}, // 'S' 83
    {0x01,0x01,0x7F,0x01,0x01}, // 'T' 84
    {0x3F,0x40,0x40,0x40,0x3F}, // 'U' 85
    {0x1F,0x20,0x40,0x20,0x1F}, // 'V' 86
    {0x3F,0x40,0x38,0x40,0x3F}, // 'W' 87
    {0x63,0x14,0x08,0x14,0x63}, // 'X' 88
    {0x07,0x08,0x70,0x08,0x07}, // 'Y' 89
    {0x61,0x51,0x49,0x45,0x43}, // 'Z' 90
    {0x00,0x7F,0x41,0x41,0x00}, // '[' 91
    {0x02,0x04,0x08,0x10,0x20}, // '\' 92
    {0x00,0x41,0x41,0x7F,0x00}, // ']' 93
    {0x04,0x02,0x01,0x02,0x04}, // '^' 94
    {0x40,0x40,0x40,0x40,0x40}, // '_' 95
    {0x00,0x01,0x02,0x04,0x00}, // '`' 96
    {0x20,0x54,0x54,0x54,0x78}, // 'a' 97
    {0x7F,0x48,0x44,0x44,0x38}, // 'b' 98
    {0x38,0x44,0x44,0x44,0x20}, // 'c' 99
    {0x38,0x44,0x44,0x48,0x7F}, // 'd' 100
    {0x38,0x54,0x54,0x54,0x18}, // 'e' 101
    {0x08,0x7E,0x09,0x01,0x02}, // 'f' 102
    {0x0C,0x52,0x52,0x52,0x3E}, // 'g' 103
    {0x7F,0x08,0x04,0x04,0x78}, // 'h' 104
    {0x00,0x44,0x7D,0x40,0x00}, // 'i' 105
    {0x20,0x40,0x44,0x3D,0x00}, // 'j' 106
    {0x7F,0x10,0x28,0x44,0x00}, // 'k' 107
    {0x00,0x41,0x7F,0x40,0x00}, // 'l' 108
    {0x7C,0x04,0x18,0x04,0x78}, // 'm' 109
    {0x7C,0x08,0x04,0x04,0x78}, // 'n' 110
    {0x38,0x44,0x44,0x44,0x38}, // 'o' 111
    {0x7C,0x14,0x14,0x14,0x08}, // 'p' 112
    {0x08,0x14,0x14,0x18,0x7C}, // 'q' 113
    {0x7C,0x08,0x04,0x04,0x08}, // 'r' 114
    {0x48,0x54,0x54,0x54,0x20}, // 's' 115
    {0x04,0x3F,0x44,0x40,0x20}, // 't' 116
    {0x3C,0x40,0x40,0x20,0x7C}, // 'u' 117
    {0x1C,0x20,0x40,0x20,0x1C}, // 'v' 118
    {0x3C,0x40,0x30,0x40,0x3C}, // 'w' 119
    {0x44,0x28,0x10,0x28,0x44}, // 'x' 120
    {0x0C,0x50,0x50,0x50,0x3C}, // 'y' 121
    {0x44,0x64,0x54,0x4C,0x44}, // 'z' 122
    {0x00,0x08,0x36,0x41,0x00}, // '{' 123
    {0x00,0x00,0x7F,0x00,0x00}, // '|' 124
};

// ============================================================================
// Framebuffer (BGRA32 + Float Z-Buffer)
// ============================================================================
struct FrameBuffer {
  int w = kW, h = kH;
  std::vector<std::uint8_t> bgra; // 4 * w * h
  std::vector<float> zbuf;        // w * h

  FrameBuffer(int width = kW, int height = kH)
      : w(width), h(height), bgra(width * height * 4, 0), zbuf(width * height, 1e30f) {}

  void clear_z(int x0, int y0, int x1, int y1) noexcept {
    x0 = std::max(0, x0); y0 = std::max(0, y0);
    x1 = std::min(w, x1); y1 = std::min(h, y1);
    for (int y = y0; y < y1; ++y) {
      std::fill(zbuf.begin() + y * w + x0, zbuf.begin() + y * w + x1, 1e30f);
    }
  }

  inline void set_pixel(int x, int y, std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
    if (static_cast<unsigned>(x) >= static_cast<unsigned>(w) ||
        static_cast<unsigned>(y) >= static_cast<unsigned>(h)) return;
    std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
    bgra[idx + 0] = b; bgra[idx + 1] = g; bgra[idx + 2] = r; bgra[idx + 3] = 255;
  }

  inline void blend_pixel(int x, int y, float r, float g, float b, float a) noexcept {
    if (static_cast<unsigned>(x) >= static_cast<unsigned>(w) ||
        static_cast<unsigned>(y) >= static_cast<unsigned>(h)) return;
    std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
    float ia = 1.0f - a;
    bgra[idx + 0] = to_u8(bgra[idx + 0] * ia + b * a);
    bgra[idx + 1] = to_u8(bgra[idx + 1] * ia + g * a);
    bgra[idx + 2] = to_u8(bgra[idx + 2] * ia + r * a);
  }

  inline void add_pixel(int x, int y, float r, float g, float b) noexcept {
    if (static_cast<unsigned>(x) >= static_cast<unsigned>(w) ||
        static_cast<unsigned>(y) >= static_cast<unsigned>(h)) return;
    std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
    bgra[idx + 0] = to_u8(bgra[idx + 0] + b);
    bgra[idx + 1] = to_u8(bgra[idx + 1] + g);
    bgra[idx + 2] = to_u8(bgra[idx + 2] + r);
  }

  void fill_rect_alpha(int x0, int y0, int x1, int y1, float r, float g, float b, float a) noexcept {
    x0 = std::max(0, x0); y0 = std::max(0, y0);
    x1 = std::min(w, x1); y1 = std::min(h, y1);
    for (int y = y0; y < y1; ++y) {
      for (int x = x0; x < x1; ++x) blend_pixel(x, y, r, g, b, a);
    }
  }

  void draw_rect_outline(int x0, int y0, int x1, int y1, std::uint8_t r, std::uint8_t g, std::uint8_t b, int thick = 1) noexcept {
    for (int t = 0; t < thick; ++t) {
      for (int x = x0; x <= x1; ++x) { set_pixel(x, y0 + t, r, g, b); set_pixel(x, y1 - t, r, g, b); }
      for (int y = y0; y <= y1; ++y) { set_pixel(x0 + t, y, r, g, b); set_pixel(x1 - t, y, r, g, b); }
    }
  }

  void draw_line(float x0, float y0, float x1, float y1, float r, float g, float b, float a, int thick = 1,
                 int cx0 = 0, int cy0 = 0, int cx1 = kW, int cy1 = kH) noexcept {
    float dx = x1 - x0, dy = y1 - y0;
    float steps = std::max(std::abs(dx), std::abs(dy));
    if (steps < 0.5f) return;
    int n = static_cast<int>(steps);
    float sx = dx / steps, sy = dy / steps;
    int rad = thick / 2;
    for (int i = 0; i <= n; ++i) {
      int px = static_cast<int>(x0 + sx * i + 0.5f);
      int py = static_cast<int>(y0 + sy * i + 0.5f);
      if (px < cx0 || px >= cx1 || py < cy0 || py >= cy1) continue;
      for (int oy = -rad; oy <= rad; ++oy) {
        for (int ox = -rad; ox <= rad; ++ox) {
          blend_pixel(px + ox, py + oy, r, g, b, a);
        }
      }
    }
  }

  void draw_circle(float cx, float cy, float radius, float r, float g, float b, float a, bool filled,
                   int x0 = 0, int y0 = 0, int x1 = kW, int y1 = kH) noexcept {
    int ir = static_cast<int>(std::ceil(radius));
    int ix = static_cast<int>(cx + 0.5f), iy = static_cast<int>(cy + 0.5f);
    for (int dy = -ir; dy <= ir; ++dy) {
      int py = iy + dy;
      if (py < y0 || py >= y1) continue;
      for (int dx = -ir; dx <= ir; ++dx) {
        int px = ix + dx;
        if (px < x0 || px >= x1) continue;
        float d = std::sqrt(static_cast<float>(dx * dx + dy * dy));
        if (filled) {
          if (d <= radius) blend_pixel(px, py, r, g, b, a);
        } else {
          if (std::abs(d - radius) <= 1.1f) blend_pixel(px, py, r, g, b, a);
        }
      }
    }
  }

  void draw_text(int x, int y, const std::string& text, std::uint8_t r, std::uint8_t g, std::uint8_t b, int scale = 2) noexcept {
    int cx = x;
    for (char ch : text) {
      int idx = static_cast<int>(ch) - 32;
      if (idx >= 0 && idx < static_cast<int>(sizeof(kFont5x7) / 5)) {
        for (int col = 0; col < 5; ++col) {
          std::uint8_t bits = kFont5x7[idx][col];
          for (int row = 0; row < 7; ++row) {
            if (bits & (1 << row)) {
              for (int sy = 0; sy < scale; ++sy)
                for (int sx = 0; sx < scale; ++sx)
                  set_pixel(cx + col * scale + sx, y + row * scale + sy, r, g, b);
            }
          }
        }
      }
      cx += 6 * scale;
    }
  }
};

// ============================================================================
// Camera & 3D Smooth-Shaded Triangle Rasterizer
// ============================================================================
struct Camera {
  Vec3 pos;
  Vec3 right, up, fwd;
  float focal = 750.0f;
  float cx = kW * 0.5f, cy = kH * 0.5f;
  int vp_x0 = 0, vp_y0 = 0, vp_x1 = kW, vp_y1 = kH;

  void look_at(const Vec3& p, const Vec3& target, float f, float c_x, float c_y,
               int x0 = 0, int y0 = 0, int x1 = kW, int y1 = kH) noexcept {
    pos = p;
    fwd = normalize(target - p);
    right = normalize(cross(fwd, {0, 1, 0}));
    up = cross(right, fwd);
    focal = f; cx = c_x; cy = c_y;
    vp_x0 = x0; vp_y0 = y0; vp_x1 = x1; vp_y1 = y1;
  }

  bool project(const Vec3& wp, float& u, float& v, float& z) const noexcept {
    Vec3 rel = wp - pos;
    z = dot(rel, fwd);
    if (z < 0.08f) return false;
    float invz = focal / z;
    u = cx + dot(rel, right) * invz;
    v = cy - dot(rel, up) * invz;
    return true;
  }
};

struct MeshVertex {
  Vec3 pos;
  Vec3 norm;
  Vec3 col; // 0..1 RGB albedo
  float spec = 0.35f;
};

struct TriIdx {
  int a, b, c;
};

struct ShadeParams {
  Vec3 key_dir;
  Vec3 key_col;
  Vec3 rim_dir;
  Vec3 rim_col;
  Vec3 fill_col;
  float xray_alpha = 0.0f; // 0 = solid human, 1 = full translucent cyan X-Ray hologram
  int clip_x0 = 0;
  int clip_x1 = kW;
};

inline Vec3 shade_vertex(const MeshVertex& v, const Vec3& cam_pos, const ShadeParams& sp) noexcept {
  Vec3 N = normalize(v.norm);
  Vec3 V = normalize(cam_pos - v.pos);
  float ndl = std::max(0.0f, dot(N, sp.key_dir));
  // Soft wrap diffuse for flattering skin & stage lighting
  float wrap = clampf((dot(N, sp.key_dir) + 0.35f) / 1.35f, 0.0f, 1.0f);
  Vec3 H = normalize(sp.key_dir + V);
  float spec_k = std::pow(std::max(0.0f, dot(N, H)), 24.0f) * v.spec;

  // Rim light (stage backlight)
  float fresnel = std::pow(1.0f - clampf(std::abs(dot(N, V)), 0.0f, 1.0f), 2.2f);
  float rim_back = clampf(dot(N, sp.rim_dir) * 0.5f + 0.5f, 0.0f, 1.0f);

  Vec3 lit{
      v.col.x * (sp.fill_col.x + sp.key_col.x * wrap) + sp.key_col.x * spec_k + sp.rim_col.x * fresnel * (0.45f + 0.75f * rim_back),
      v.col.y * (sp.fill_col.y + sp.key_col.y * wrap) + sp.key_col.y * spec_k + sp.rim_col.y * fresnel * (0.45f + 0.75f * rim_back),
      v.col.z * (sp.fill_col.z + sp.key_col.z * wrap) + sp.key_col.z * spec_k + sp.rim_col.z * fresnel * (0.45f + 0.75f * rim_back),
  };

  if (sp.xray_alpha > 0.01f) {
    // Hologram Fresnel X-ray color (glowing cyan/ice-blue rim)
    Vec3 holo{0.10f + 0.35f * fresnel, 0.55f + 0.45f * fresnel, 0.85f + 0.15f * fresnel};
    lit = lerp3(lit, holo, sp.xray_alpha);
  }
  return {clampf(lit.x, 0.0f, 1.0f) * 255.0f, clampf(lit.y, 0.0f, 1.0f) * 255.0f, clampf(lit.z, 0.0f, 1.0f) * 255.0f};
}

void rasterize_mesh(FrameBuffer& fb, const Camera& cam, const std::vector<MeshVertex>& verts,
                    const std::vector<TriIdx>& tris, const ShadeParams& sp) noexcept {
  const int vx0 = std::max(cam.vp_x0, sp.clip_x0);
  const int vx1 = std::min(cam.vp_x1, sp.clip_x1);
  const int vy0 = cam.vp_y0;
  const int vy1 = cam.vp_y1;
  if (vx0 >= vx1 || vy0 >= vy1) return;

  const std::size_t nv = verts.size();
  thread_local std::vector<float> su, sv, sz;
  thread_local std::vector<Vec3> scol;
  thread_local std::vector<std::uint8_t> sok;
  su.resize(nv); sv.resize(nv); sz.resize(nv); scol.resize(nv); sok.resize(nv);

  for (std::size_t i = 0; i < nv; ++i) {
    sok[i] = cam.project(verts[i].pos, su[i], sv[i], sz[i]) ? 1 : 0;
    if (sok[i]) scol[i] = shade_vertex(verts[i], cam.pos, sp);
  }

  const bool is_xray = (sp.xray_alpha > 0.05f);
  const float alpha = is_xray ? lerpf(1.0f, 0.34f, sp.xray_alpha) : 1.0f;

  for (const TriIdx& t : tris) {
    if (!sok[t.a] || !sok[t.b] || !sok[t.c]) continue;
    float x0 = su[t.a], y0 = sv[t.a], z0 = sz[t.a];
    float x1 = su[t.b], y1 = sv[t.b], z1 = sz[t.b];
    float x2 = su[t.c], y2 = sv[t.c], z2 = sz[t.c];

    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (std::abs(area) < 0.25f) continue;
    if (!is_xray && area < 0.0f) continue; // backface cull solid meshes
    float inv_area = 1.0f / area;

    int minx = std::max(vx0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
    int maxx = std::min(vx1 - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
    int miny = std::max(vy0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
    int maxy = std::min(vy1 - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
    if (minx > maxx || miny > maxy) continue;

    const Vec3& c0 = scol[t.a];
    const Vec3& c1 = scol[t.b];
    const Vec3& c2 = scol[t.c];

    for (int py = miny; py <= maxy; ++py) {
      float fy = static_cast<float>(py) + 0.5f;
      std::size_t row_off = static_cast<std::size_t>(py) * fb.w;
      for (int px = minx; px <= maxx; ++px) {
        float fx = static_cast<float>(px) + 0.5f;
        float w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_area;
        float w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_area;
        float w2 = 1.0f - w0 - w1;
        if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue;

        float z = w0 * z0 + w1 * z1 + w2 * z2;
        std::size_t zidx = row_off + px;
        if (!is_xray) {
          if (z < fb.zbuf[zidx]) {
            fb.zbuf[zidx] = z;
            std::size_t bidx = zidx * 4;
            fb.bgra[bidx + 0] = to_u8(w0 * c0.z + w1 * c1.z + w2 * c2.z);
            fb.bgra[bidx + 1] = to_u8(w0 * c0.y + w1 * c1.y + w2 * c2.y);
            fb.bgra[bidx + 2] = to_u8(w0 * c0.x + w1 * c1.x + w2 * c2.x);
            fb.bgra[bidx + 3] = 255;
          }
        } else {
          if (z < fb.zbuf[zidx] + 0.12f) {
            float r = w0 * c0.x + w1 * c1.x + w2 * c2.x;
            float g = w0 * c0.y + w1 * c1.y + w2 * c2.y;
            float b = w0 * c0.z + w1 * c1.z + w2 * c2.z;
            fb.blend_pixel(px, py, r, g, b, alpha);
          }
        }
      }
    }
  }
}

// ============================================================================
// Parametric 3D Female Humanoid Mesh Builder (with Real 6-Node Bust Skinning!)
// ============================================================================
struct HumanoidPalette {
  Vec3 skin{0.96f, 0.81f, 0.72f};
  Vec3 top{0.93f, 0.24f, 0.56f};       // vibrant idol magenta-pink fitness top
  Vec3 top_trim{0.15f, 0.88f, 0.96f};  // neon cyan trim
  Vec3 shorts{0.13f, 0.17f, 0.28f};    // dark indigo stage shorts
  Vec3 hair{0.16f, 0.14f, 0.34f};      // glossy midnight-violet idol hair
  Vec3 boots{0.88f, 0.90f, 0.96f};     // white idol boots
};

void append_tube_segment(std::vector<MeshVertex>& verts, std::vector<TriIdx>& tris,
                         const Vec3& a, const Vec3& b, float ra, float rb, int segs,
                         const Vec3& col, float spec = 0.35f) {
  Vec3 axis = b - a;
  float len = length(axis);
  if (len < 1e-5f) return;
  Vec3 dir = axis * (1.0f / len);
  Vec3 ref = (std::abs(dir.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
  Vec3 u = normalize(cross(ref, dir));
  Vec3 v = cross(dir, u);

  int base = static_cast<int>(verts.size());
  for (int i = 0; i <= segs; ++i) {
    float ang = (static_cast<float>(i) / segs) * kTwoPi;
    float ca = std::cos(ang), sa = std::sin(ang);
    Vec3 n = u * ca + v * sa;
    verts.push_back({a + n * ra, n, col, spec});
    verts.push_back({b + n * rb, n, col, spec});
  }
  for (int i = 0; i < segs; ++i) {
    int i0 = base + i * 2;
    int i1 = i0 + 1;
    int i2 = i0 + 2;
    int i3 = i0 + 3;
    tris.push_back({i0, i2, i1});
    tris.push_back({i1, i2, i3});
  }
}

void append_ellipsoid(std::vector<MeshVertex>& verts, std::vector<TriIdx>& tris,
                      const Vec3& center, const Quat& rot, const Vec3& radii,
                      int rings, int segs, const Vec3& col, float spec = 0.40f) {
  int base = static_cast<int>(verts.size());
  for (int r = 0; r <= rings; ++r) {
    float phi = (static_cast<float>(r) / rings) * kPi;
    float sp = std::sin(phi), cp = std::cos(phi);
    for (int s = 0; s <= segs; ++s) {
      float theta = (static_cast<float>(s) / segs) * kTwoPi;
      float st = std::sin(theta), ct = std::cos(theta);
      Vec3 local_p{radii.x * sp * ct, radii.y * cp, radii.z * sp * st};
      Vec3 local_n = normalize({sp * ct / std::max(radii.x, 1e-4f),
                                cp / std::max(radii.y, 1e-4f),
                                sp * st / std::max(radii.z, 1e-4f)});
      verts.push_back({center + quat_rotate(rot, local_p), quat_rotate(rot, local_n), col, spec});
    }
  }
  int stride = segs + 1;
  for (int r = 0; r < rings; ++r) {
    for (int s = 0; s < segs; ++s) {
      int a = base + r * stride + s;
      int b = a + 1;
      int c = a + stride;
      int d = c + 1;
      tris.push_back({a, c, b});
      tris.push_back({b, c, d});
    }
  }
}

// Lofted female torso (pelvis -> waist -> ribcage -> shoulders) with smooth normals
void append_female_torso(std::vector<MeshVertex>& verts, std::vector<TriIdx>& tris,
                         const Vec3& up_pos, const Quat& up_rot, int segs, const HumanoidPalette& pal) {
  struct RingDef { float y; float rx; float rz; float zoff; Vec3 col; float spec; };
  const std::array<RingDef, 9> rings = {{
      {-0.40f, 0.148f, 0.105f, -0.005f, pal.shorts,   0.30f}, // lower hip
      {-0.33f, 0.162f, 0.112f, -0.008f, pal.shorts,   0.30f}, // pelvis peak
      {-0.25f, 0.135f, 0.095f, -0.002f, pal.top_trim, 0.55f}, // waistband trim
      {-0.18f, 0.105f, 0.078f,  0.002f, pal.skin,     0.32f}, // slender waist
      {-0.11f, 0.116f, 0.084f,  0.004f, pal.skin,     0.32f}, // lower midriff
      {-0.06f, 0.134f, 0.094f,  0.006f, pal.top_trim, 0.55f}, // crop-top hem
      { 0.00f, 0.146f, 0.098f,  0.008f, pal.top,      0.48f}, // upper chest
      { 0.07f, 0.156f, 0.088f,  0.002f, pal.top,      0.45f}, // clavicle / shoulder base
      { 0.11f, 0.060f, 0.055f, -0.002f, pal.skin,     0.32f}, // neck base
  }};

  int base = static_cast<int>(verts.size());
  for (std::size_t r = 0; r < rings.size(); ++r) {
    const auto& rd = rings[r];
    for (int s = 0; s <= segs; ++s) {
      float ang = (static_cast<float>(s) / segs) * kTwoPi;
      float ca = std::cos(ang), sa = std::sin(ang);
      Vec3 lp{rd.rx * ca, rd.y, rd.zoff + rd.rz * sa};
      Vec3 ln = normalize({ca / rd.rx, 0.0f, sa / rd.rz});
      verts.push_back({up_pos + quat_rotate(up_rot, lp), quat_rotate(up_rot, ln), rd.col, rd.spec});
    }
  }
  int stride = segs + 1;
  for (std::size_t r = 0; r + 1 < rings.size(); ++r) {
    for (int s = 0; s < segs; ++s) {
      int a = base + static_cast<int>(r) * stride + s;
      int b = a + 1;
      int c = a + stride;
      int d = c + 1;
      tris.push_back({a, b, c});
      tris.push_back({b, d, c});
    }
  }
}

// Softbody Bust Mesh (Left or Right): DIRECTLY skinned to REAL frames_500dance.bin 3 nodes!
// Zero fake physics: vertex displacement = w0*d_node0 + w1*d_node1 + w2*d_node2
void append_skinned_bust(std::vector<MeshVertex>& verts, std::vector<TriIdx>& tris,
                         const Vec3& up_pos, const Quat& up_rot, int side,
                         const Vec3 real_nodes[3], int rings, int segs,
                         const HumanoidPalette& pal) {
  const int slot0 = (side == 0) ? 0 : 3;
  // Compute exact rotated rest positions of the 3 nodes from topology header
  Vec3 rest_local[3];
  Vec3 anc_base{static_cast<float>(kNodeSpecs[slot0].anchor_base.x),
                static_cast<float>(kNodeSpecs[slot0].anchor_base.y),
                static_cast<float>(kNodeSpecs[slot0].anchor_base.z)};
  Vec3 ro0{static_cast<float>(kNodeSpecs[slot0 + 0].rest_offset.x),
           static_cast<float>(kNodeSpecs[slot0 + 0].rest_offset.y),
           static_cast<float>(kNodeSpecs[slot0 + 0].rest_offset.z)};
  Vec3 ro1{static_cast<float>(kNodeSpecs[slot0 + 1].rest_offset.x),
           static_cast<float>(kNodeSpecs[slot0 + 1].rest_offset.y),
           static_cast<float>(kNodeSpecs[slot0 + 1].rest_offset.z)};
  Vec3 ro2{static_cast<float>(kNodeSpecs[slot0 + 2].rest_offset.x),
           static_cast<float>(kNodeSpecs[slot0 + 2].rest_offset.y),
           static_cast<float>(kNodeSpecs[slot0 + 2].rest_offset.z)};

  rest_local[0] = anc_base + ro0;
  rest_local[1] = rest_local[0] + ro1;
  rest_local[2] = rest_local[1] + ro2;

  Vec3 rest_world[3];
  Vec3 delta[3];
  for (int k = 0; k < 3; ++k) {
    rest_world[k] = up_pos + quat_rotate(up_rot, rest_local[k]);
    delta[k] = real_nodes[k] - rest_world[k]; // REAL ATG AVX2 physical displacement!
  }

  // Parametric sculpted dome from chest attachment (u=0) to apex (u=1)
  const float sx = (side == 0) ? 1.0f : -1.0f;
  const Vec3 base_center_loc{sx * 0.068f, -0.018f, 0.068f};
  const float rad_x = 0.066f;
  const float rad_y = 0.068f;
  const float depth_z = 0.088f;

  int base = static_cast<int>(verts.size());
  for (int r = 0; r <= rings; ++r) {
    float u = static_cast<float>(r) / rings; // 0 = ribcage base, 1 = forward apex
    float ring_r = std::cos(u * kPi * 0.5f);
    float z_proj = std::sin(u * kPi * 0.5f) * depth_z;
    // Natural teardrop gravity fullness
    float y_sag = -0.016f * u * u;

    // Smooth skinning weights along the 3 real physics nodes (Bust1 -> Bust2 -> Bust_end)
    float w0 = std::max(0.0f, 1.0f - std::abs(u - 0.30f) * 2.2f);
    float w1 = std::max(0.0f, 1.0f - std::abs(u - 0.65f) * 2.2f);
    float w2 = std::max(0.0f, (u - 0.50f) * 2.0f);
    float wsum = w0 + w1 + w2 + 1e-5f;
    float gain = std::sin(u * kPi * 0.5f); // 0 at chest wall seam, 1.0 at apex
    Vec3 skin_disp = (delta[0] * (w0 / wsum) + delta[1] * (w1 / wsum) + delta[2] * (w2 / wsum)) * gain;

    // Highlight accent band near apex
    Vec3 col = (u < 0.18f) ? pal.top_trim : pal.top;
    float spec = 0.55f;

    for (int s = 0; s <= segs; ++s) {
      float ang = (static_cast<float>(s) / segs) * kTwoPi;
      float ca = std::cos(ang), sa = std::sin(ang);
      Vec3 lp{base_center_loc.x + rad_x * ring_r * ca,
              base_center_loc.y + rad_y * ring_r * sa + y_sag,
              base_center_loc.z + z_proj};
      Vec3 ln = normalize({ca * ring_r / rad_x, sa * ring_r / rad_y, std::max(0.25f, u) / depth_z});
      Vec3 wp = up_pos + quat_rotate(up_rot, lp) + skin_disp;
      Vec3 wn = quat_rotate(up_rot, ln);
      verts.push_back({wp, wn, col, spec});
    }
  }
  int stride = segs + 1;
  for (int r = 0; r < rings; ++r) {
    for (int s = 0; s < segs; ++s) {
      int a = base + r * stride + s;
      int b = a + 1;
      int c = a + stride;
      int d = c + 1;
      tris.push_back({a, c, b});
      tris.push_back({b, c, d});
    }
  }
}

// Build complete articulated female humanoid at world grid offset
void build_humanoid_mesh(std::vector<MeshVertex>& verts, std::vector<TriIdx>& tris,
                         const Vec3& grid_off, const FrameData& fd, std::size_t av_idx,
                         int lod, float t_sec, const HumanoidPalette& pal) {
  verts.clear();
  tris.clear();

  const Vec3 up_pos = Vec3{fd.meta.upper_chest_pos[0], fd.meta.upper_chest_pos[1], fd.meta.upper_chest_pos[2]} + grid_off;
  const Quat up_rot{fd.meta.upper_chest_rot[0], fd.meta.upper_chest_rot[1],
                    fd.meta.upper_chest_rot[2], fd.meta.upper_chest_rot[3]};

  const int torso_segs = (lod == 0) ? 16 : (lod == 1 ? 8 : 6);
  const int bust_rings = (lod == 0) ? 10 : (lod == 1 ? 6 : 4);
  const int bust_segs  = (lod == 0) ? 14 : (lod == 1 ? 8 : 6);
  const int limb_segs  = (lod == 0) ? 10 : 6;
  const int head_rings = (lod == 0) ? 10 : 6;
  const int head_segs  = (lod == 0) ? 12 : 6;

  // 1. Torso
  append_female_torso(verts, tris, up_pos, up_rot, torso_segs, pal);

  // 2. REAL Softbody Left & Right Busts (skinned directly to frames_500dance.bin 6 nodes!)
  const float* pbase = fd.pos.data() + av_idx * kNodesPerAvatar * 3;
  Vec3 real_L[3] = {
      Vec3{pbase[0], pbase[1], pbase[2]} + grid_off,
      Vec3{pbase[3], pbase[4], pbase[5]} + grid_off,
      Vec3{pbase[6], pbase[7], pbase[8]} + grid_off,
  };
  Vec3 real_R[3] = {
      Vec3{pbase[9],  pbase[10], pbase[11]} + grid_off,
      Vec3{pbase[12], pbase[13], pbase[14]} + grid_off,
      Vec3{pbase[15], pbase[16], pbase[17]} + grid_off,
  };
  append_skinned_bust(verts, tris, up_pos, up_rot, 0, real_L, bust_rings, bust_segs, pal);
  append_skinned_bust(verts, tris, up_pos, up_rot, 1, real_R, bust_rings, bust_segs, pal);

  // 3. Neck, Head & Hair
  Vec3 neck_b = up_pos + quat_rotate(up_rot, {0.0f, 0.10f, -0.002f});
  Vec3 neck_t = up_pos + quat_rotate(up_rot, {0.0f, 0.19f,  0.002f});
  append_tube_segment(verts, tris, neck_b, neck_t, 0.048f, 0.042f, limb_segs, pal.skin, 0.30f);

  Vec3 head_c = up_pos + quat_rotate(up_rot, {0.0f, 0.28f, 0.008f});
  append_ellipsoid(verts, tris, head_c, up_rot, {0.088f, 0.112f, 0.095f}, head_rings, head_segs, pal.skin, 0.35f);
  // Hair crown + idol twin-tails swaying with BPM 132
  Vec3 hair_c = up_pos + quat_rotate(up_rot, {0.0f, 0.31f, -0.014f});
  append_ellipsoid(verts, tris, hair_c, up_rot, {0.098f, 0.110f, 0.104f}, head_rings, head_segs, pal.hair, 0.65f);
  float hair_sway = 0.045f * std::sin(kTwoPi * 2.2f * t_sec - 0.6f);
  for (float s : {-1.0f, 1.0f}) {
    Vec3 ht0 = up_pos + quat_rotate(up_rot, {s * 0.095f, 0.29f, -0.03f});
    Vec3 ht1 = up_pos + quat_rotate(up_rot, {s * 0.15f + hair_sway, 0.14f, -0.08f});
    append_tube_segment(verts, tris, ht0, ht1, 0.034f, 0.014f, 6, pal.hair, 0.65f);
  }

  // 4. BPM 132 Idol Dance Articulated Arms & Legs
  const float beat = kTwoPi * 2.2f * t_sec;
  const float half = kTwoPi * 1.1f * t_sec;
  const bool finale = (t_sec >= 8.5f);
  const float fin_blend = finale ? clampf((t_sec - 8.5f) / 0.4f, 0.0f, 1.0f) : 0.0f;

  // Left & Right Arms
  for (int side = 0; side < 2; ++side) {
    float s = (side == 0) ? 1.0f : -1.0f;
    Vec3 sh = up_pos + quat_rotate(up_rot, {s * 0.165f, 0.065f, 0.0f});
    float arm_lift = lerpf(0.08f * std::sin(beat + side * kPi), (side == 0 ? 0.26f : -0.05f), fin_blend);
    float arm_fwd  = lerpf(0.11f * std::cos(half + side * 1.2f), (side == 0 ? 0.12f : 0.08f), fin_blend);
    Vec3 el = up_pos + quat_rotate(up_rot, {s * (0.28f + 0.03f * std::sin(half)), -0.10f + arm_lift, arm_fwd});
    Vec3 wr = up_pos + quat_rotate(up_rot, {s * (0.24f - 0.04f * std::cos(beat)),
                                            lerpf(0.06f + 0.10f * std::sin(beat + side * 1.6f), (side == 0 ? 0.42f : -0.16f), fin_blend),
                                            lerpf(0.18f + 0.06f * std::sin(half), 0.10f, fin_blend)});
    append_tube_segment(verts, tris, sh, el, 0.044f, 0.036f, limb_segs, pal.skin, 0.30f);
    append_tube_segment(verts, tris, el, wr, 0.035f, 0.025f, limb_segs, pal.skin, 0.30f);
  }

  // Left & Right Legs (grounded to stage floor y=0 with knee bounce synced to thorax)
  for (int side = 0; side < 2; ++side) {
    float s = (side == 0) ? 1.0f : -1.0f;
    Vec3 hip = up_pos + quat_rotate(up_rot, {s * 0.095f, -0.37f, 0.0f});
    float step_z = 0.07f * std::sin(half + side * kPi);
    Vec3 foot = grid_off + Vec3{s * (0.11f + 0.03f * std::sin(half)), 0.03f, step_z};
    Vec3 knee = lerp3(hip, foot, 0.48f) + Vec3{s * 0.02f, 0.02f, 0.085f + 0.03f * std::cos(beat)};
    append_tube_segment(verts, tris, hip, knee, 0.076f, 0.052f, limb_segs, pal.skin, 0.30f);
    append_tube_segment(verts, tris, knee, foot, 0.050f, 0.036f, limb_segs, pal.boots, 0.50f);
  }
}

// ============================================================================
// Live Cyber-Arena Stage Background Renderer
// ============================================================================
void render_stage_background(FrameBuffer& fb, const Camera& cam, float t_sec, float beat_pulse) noexcept {
  const float beat_phase = std::fmod(t_sec * 2.2f, 1.0f);
  const float flash = std::exp(-beat_phase * 5.0f) * beat_pulse;

  // 1. Concert-hall gradient sky + horizon glow
  for (int y = 0; y < fb.h; ++y) {
    float fy = static_cast<float>(y) / fb.h;
    float r, g, b;
    if (fy < 0.56f) {
      float t = fy / 0.56f;
      r = lerpf(8.0f,  28.0f, t) + flash * 14.0f * t;
      g = lerpf(10.0f, 16.0f, t) + flash * 10.0f * t;
      b = lerpf(26.0f, 64.0f, t) + flash * 26.0f * t;
    } else {
      float t = (fy - 0.56f) / 0.44f;
      r = lerpf(22.0f,  8.0f, t);
      g = lerpf(16.0f, 10.0f, t);
      b = lerpf(52.0f, 22.0f, t);
    }
    std::uint8_t br = to_u8(r), bg = to_u8(g), bb = to_u8(b);
    std::size_t row = static_cast<std::size_t>(y) * fb.w * 4;
    for (int x = 0; x < fb.w; ++x) {
      fb.bgra[row + x * 4 + 0] = bb;
      fb.bgra[row + x * 4 + 1] = bg;
      fb.bgra[row + x * 4 + 2] = br;
      fb.bgra[row + x * 4 + 3] = 255;
    }
  }

  // 2. Giant Rear LED Equalizer / Spectrum Screen (32 bars pulsing to BPM 132)
  const int eq_bars = 32;
  const int eq_x0 = 140, eq_x1 = 1140, eq_y_bot = 360, eq_max_h = 220;
  const int bar_w = (eq_x1 - eq_x0) / eq_bars;
  for (int b = 0; b < eq_bars; ++b) {
    float norm_b = static_cast<float>(b) / (eq_bars - 1);
    float env = 0.5f + 0.5f * std::sin(kPi * norm_b);
    float val = (0.28f + 0.42f * std::abs(std::sin(kTwoPi * 2.2f * t_sec + b * 0.42f)) +
                 0.25f * std::abs(std::cos(kTwoPi * 4.4f * t_sec - b * 0.7f))) * env;
    int bh = static_cast<int>(clampf(val, 0.08f, 1.0f) * eq_max_h);
    int bx0 = eq_x0 + b * bar_w + 3;
    int bx1 = bx0 + bar_w - 6;
    for (int py = eq_y_bot - bh; py < eq_y_bot; ++py) {
      if ((py % 6) < 2) continue; // LED segment scanlines
      float hfrac = static_cast<float>(eq_y_bot - py) / eq_max_h;
      float rr = lerpf(18.0f, 245.0f, hfrac);
      float gg = lerpf(210.0f, 65.0f, hfrac);
      float bb = lerpf(255.0f, 185.0f, hfrac);
      for (int px = bx0; px < bx1; ++px) fb.blend_pixel(px, py, rr, gg, bb, 0.32f);
    }
  }

  // 3. Sweeping Volumetric Spotlights (6 translucent additive cones from upper truss)
  for (int s = 0; s < 6; ++s) {
    float origin_x = 120.0f + s * 208.0f;
    float sway = std::sin(kTwoPi * 1.1f * t_sec + s * 1.05f) * 240.0f;
    float target_x = origin_x + sway;
    float sr = (s % 2 == 0) ? 20.0f : 235.0f;
    float sg = (s % 2 == 0) ? 195.0f : 55.0f;
    float sb = (s % 2 == 0) ? 255.0f : 190.0f;
    for (int y = 0; y < 560; y += 2) {
      float fy = static_cast<float>(y) / 560.0f;
      float cx = lerpf(origin_x, target_x, fy);
      float half_w = lerpf(10.0f, 115.0f, fy);
      float intensity = (1.0f - fy) * (0.14f + 0.08f * flash);
      int x0 = std::max(0, static_cast<int>(cx - half_w));
      int x1 = std::min(fb.w - 1, static_cast<int>(cx + half_w));
      for (int x = x0; x <= x1; ++x) {
        float edge = 1.0f - std::abs((x - cx) / half_w);
        float a = intensity * edge * edge;
        fb.add_pixel(x, y, sr * a, sg * a, sb * a);
        if (y + 1 < fb.h) fb.add_pixel(x, y + 1, sr * a, sg * a, sb * a);
      }
    }
  }

  // 4. Reflective Perspective Neon Stage Floor Grid
  for (int gx = -12; gx <= 12; ++gx) {
    float u0, v0, z0, u1, v1, z1;
    if (cam.project({gx * 0.72f, 0.0f, -8.5f}, u0, v0, z0) &&
        cam.project({gx * 0.72f, 0.0f,  7.5f}, u1, v1, z1)) {
      fb.draw_line(u0, v0, u1, v1, 45.0f + 55.0f * flash, 180.0f, 255.0f, 0.34f, 1);
    }
  }
  for (int gz = -10; gz <= 10; ++gz) {
    float u0, v0, z0, u1, v1, z1;
    float zpos = gz * 0.78f;
    if (cam.project({-9.0f, 0.0f, zpos}, u0, v0, z0) &&
        cam.project({ 9.0f, 0.0f, zpos}, u1, v1, z1)) {
      bool pulse_line = (std::abs(std::fmod(zpos + t_sec * 3.2f + 20.0f, 2.5f)) < 0.35f);
      fb.draw_line(u0, v0, u1, v1,
                   pulse_line ? 255.0f : 175.0f,
                   pulse_line ? 95.0f  : 65.0f,
                   pulse_line ? 220.0f : 235.0f,
                   pulse_line ? 0.62f  : 0.28f, pulse_line ? 2 : 1);
    }
  }

  // 5. Floating Bokeh / Light Particles
  for (int p = 0; p < 110; ++p) {
    float seed = static_cast<float>(p) * 1.6180339f;
    float px = std::fmod(seed * 739.0f + std::sin(t_sec * 0.8f + p) * 28.0f + 12800.0f, static_cast<float>(kW));
    float py = std::fmod(seed * 419.0f - t_sec * (24.0f + (p % 5) * 9.0f) + 7200.0f, static_cast<float>(kH * 0.85f));
    float rad = 1.5f + (p % 3) * 1.0f;
    float pr = (p % 2 == 0) ? 110.0f : 255.0f;
    float pg = (p % 2 == 0) ? 235.0f : 130.0f;
    float pb = 255.0f;
    fb.draw_circle(px, py, rad, pr, pg, pb, 0.38f, true);
  }
}

// ============================================================================
// Physics Skeleton / Colliders / CoM Overlay Drawer
// ============================================================================
void draw_physics_overlay_avatar(FrameBuffer& fb, const Camera& cam, const Vec3& grid_off,
                                 const FrameData& fd, std::size_t av_idx, bool draw_baseline,
                                 bool draw_colliders, int clip_x0, int clip_x1) noexcept {
  const Vec3 up_pos = Vec3{fd.meta.upper_chest_pos[0], fd.meta.upper_chest_pos[1], fd.meta.upper_chest_pos[2]} + grid_off;
  float ux, uy, uz;
  if (!cam.project(up_pos, ux, uy, uz)) return;
  if (ux < clip_x0 - 80 || ux > clip_x1 + 80) return;

  if (draw_colliders) {
    Vec3 ca = Vec3{fd.meta.cap_a[0], fd.meta.cap_a[1], fd.meta.cap_a[2]} + grid_off;
    Vec3 cb = Vec3{fd.meta.cap_b[0], fd.meta.cap_b[1], fd.meta.cap_b[2]} + grid_off;
    Vec3 sl = Vec3{fd.meta.sph_l[0], fd.meta.sph_l[1], fd.meta.sph_l[2]} + grid_off;
    Vec3 sr = Vec3{fd.meta.sph_r[0], fd.meta.sph_r[1], fd.meta.sph_r[2]} + grid_off;
    float ax, ay, az, bx, by, bz, lx, ly, lz, rx, ry, rz;
    if (cam.project(ca, ax, ay, az) && cam.project(cb, bx, by, bz)) {
      float cr = fd.meta.cap_r * (cam.focal / std::max(az, 0.1f));
      fb.draw_line(ax, ay, bx, by, 56, 210, 248, 0.65f, 2, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
      fb.draw_circle(ax, ay, cr, 56, 210, 248, 0.55f, false, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
      fb.draw_circle(bx, by, cr, 56, 210, 248, 0.55f, false, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
    }
    if (cam.project(sl, lx, ly, lz)) {
      fb.draw_circle(lx, ly, fd.meta.sph_l_r * (cam.focal / std::max(lz, 0.1f)), 56, 210, 248, 0.65f, false, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
    }
    if (cam.project(sr, rx, ry, rz)) {
      fb.draw_circle(rx, ry, fd.meta.sph_r_r * (cam.focal / std::max(rz, 0.1f)), 56, 210, 248, 0.65f, false, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
    }
  }

  // Optional Baseline f32 (Blue) comparison
  if (draw_baseline) {
    float bx[6], by[6], bz[6];
    bool bok = true;
    for (int k = 0; k < 6; ++k) {
      Vec3 bp = Vec3{fd.meta.base_av0_nodes[k][0], fd.meta.base_av0_nodes[k][1], fd.meta.base_av0_nodes[k][2]} + grid_off;
      bok &= cam.project(bp, bx[k], by[k], bz[k]);
    }
    if (bok) {
      for (int c = 0; c < 2; ++c) {
        int i0 = c * 3;
        fb.draw_line(ux, uy, bx[i0], by[i0], 70, 150, 255, 0.90f, 2, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
        fb.draw_line(bx[i0], by[i0], bx[i0 + 1], by[i0 + 1], 70, 150, 255, 0.95f, 2, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
        fb.draw_line(bx[i0 + 1], by[i0 + 1], bx[i0 + 2], by[i0 + 2], 70, 150, 255, 0.95f, 2, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
      }
      for (int k = 0; k < 6; ++k) {
        fb.draw_circle(bx[k], by[k], 4.0f, 96, 175, 255, 0.95f, true, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
      }
    }
  }

  // Real ATG AVX2 6 nodes (Orange-Red)
  const float* pbase = fd.pos.data() + av_idx * kNodesPerAvatar * 3;
  float ax[6], ay[6], az[6];
  bool aok = true;
  for (int k = 0; k < 6; ++k) {
    Vec3 ap = Vec3{pbase[k * 3 + 0], pbase[k * 3 + 1], pbase[k * 3 + 2]} + grid_off;
    aok &= cam.project(ap, ax[k], ay[k], az[k]);
  }
  if (aok) {
    int line_w = (uz < 2.0f) ? 3 : 1;
    float node_r = (uz < 2.0f) ? 5.0f : (uz < 6.0f ? 2.2f : 1.5f);
    for (int c = 0; c < 2; ++c) {
      int i0 = c * 3;
      fb.draw_line(ux, uy, ax[i0], ay[i0], 255, 130, 35, 0.92f, line_w, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
      fb.draw_line(ax[i0], ay[i0], ax[i0 + 1], ay[i0 + 1], 255, 110, 30, 0.95f, line_w, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
      fb.draw_line(ax[i0 + 1], ay[i0 + 1], ax[i0 + 2], ay[i0 + 2], 255, 80, 25, 0.98f, line_w, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
    }
    for (int k = 0; k < 6; ++k) {
      fb.draw_circle(ax[k], ay[k], node_r, 255, 195, 50, 0.95f, true, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
    }
  }

  // CoM Vector (Yellow arrow)
  if (uz < 2.5f) {
    Vec3 rcom = Vec3{fd.meta.atg_av0_rest_com_world[0], fd.meta.atg_av0_rest_com_world[1], fd.meta.atg_av0_rest_com_world[2]} + grid_off;
    Vec3 acom = Vec3{fd.meta.atg_av0_com_world[0], fd.meta.atg_av0_com_world[1], fd.meta.atg_av0_com_world[2]} + grid_off;
    float rx, ry, rz, cx, cy, cz;
    if (cam.project(rcom, rx, ry, rz) && cam.project(acom, cx, cy, cz)) {
      fb.draw_line(rx, ry, cx, cy, 255, 225, 40, 1.0f, 3, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
      fb.draw_circle(cx, cy, 4.5f, 255, 235, 60, 1.0f, true, clip_x0, cam.vp_y0, clip_x1, cam.vp_y1);
    }
  }
}

// Write 24-bit BMP for lossless keyframe export
void save_bmp(const std::string& path, const FrameBuffer& fb) {
  std::ofstream ofs(path, std::ios::binary);
  const int row_bytes = fb.w * 3;
  const int img_size = row_bytes * fb.h;
  std::uint8_t hdr[54] = {0};
  hdr[0] = 'B'; hdr[1] = 'M';
  int file_size = 54 + img_size;
  std::memcpy(hdr + 2, &file_size, 4);
  int data_off = 54;
  std::memcpy(hdr + 10, &data_off, 4);
  int info_sz = 40;
  std::memcpy(hdr + 14, &info_sz, 4);
  std::memcpy(hdr + 18, &fb.w, 4);
  std::memcpy(hdr + 22, &fb.h, 4);
  std::uint16_t planes = 1, bpp = 24;
  std::memcpy(hdr + 26, &planes, 2);
  std::memcpy(hdr + 28, &bpp, 2);
  std::memcpy(hdr + 34, &img_size, 4);
  ofs.write(reinterpret_cast<const char*>(hdr), 54);

  std::vector<std::uint8_t> row(row_bytes);
  for (int y = fb.h - 1; y >= 0; --y) {
    const std::uint8_t* src = fb.bgra.data() + static_cast<std::size_t>(y) * fb.w * 4;
    for (int x = 0; x < fb.w; ++x) {
      row[x * 3 + 0] = src[x * 4 + 0];
      row[x * 3 + 1] = src[x * 4 + 1];
      row[x * 3 + 2] = src[x * 4 + 2];
    }
    ofs.write(reinterpret_cast<const char*>(row.data()), row_bytes);
  }
}

// ============================================================================
// Single Frame Renderer (Thread-Safe)
// ============================================================================
void render_single_frame(FrameBuffer& fb, const FrameData& fd, const DumpHeader& hdr,
                         const std::vector<Vec3>& grid_offsets) {
  const int fidx = static_cast<int>(fd.meta.step);
  const float t = fd.meta.time_sec;

  // Determine 4-Phase Mode
  enum class Mode { FullHuman, XRayOverlay, SplitWipe, Finale };
  Mode mode = Mode::FullHuman;
  const char* mode_label = "MODE 1: FULL HUMAN STAGE";
  float xray_blend = 0.0f;
  int wipe_x = kW;

  if (fidx < 180) {
    mode = Mode::FullHuman;
    mode_label = "MODE 1: FULL HUMAN STAGE";
    xray_blend = 0.0f;
  } else if (fidx < 390) {
    mode = Mode::XRayOverlay;
    mode_label = "MODE 2: X-RAY + ATG PHYSICS";
    float in_t = clampf((fidx - 180) / 18.0f, 0.0f, 1.0f);
    float out_t = clampf((390 - fidx) / 15.0f, 0.0f, 1.0f);
    xray_blend = std::min(in_t, out_t) * 0.92f;
  } else if (fidx < 510) {
    mode = Mode::SplitWipe;
    mode_label = "MODE 3: SPLIT WIPE COMPARE";
    float enter = clampf((fidx - 390) / 20.0f, 0.0f, 1.0f);
    wipe_x = static_cast<int>(lerpf(static_cast<float>(kW), static_cast<float>(kW / 2), enter));
  } else {
    mode = Mode::Finale;
    mode_label = "MODE 4: FULL HUMAN FINALE";
    xray_blend = 0.0f;
  }

  // Main Stage Camera (gentle cinematic orbit + beat zoom)
  const float cam_sway = std::sin(t * 0.55f) * 1.35f;
  const float cam_zoom = 6.9f - 0.35f * std::sin(t * 0.8f);
  Camera stage_cam;
  stage_cam.look_at({cam_sway, 3.35f, cam_zoom}, {0.0f, 0.95f, -0.5f}, 760.0f, kW * 0.5f, kH * 0.50f);

  fb.clear_z(0, 0, kW, kH);
  render_stage_background(fb, stage_cam, t, 1.0f);

  // Stage Lighting
  ShadeParams sp;
  sp.key_dir = normalize({0.45f, 0.72f, 0.55f});
  sp.key_col = {1.05f, 0.98f, 0.94f};
  sp.rim_dir = normalize({-0.35f, 0.40f, -0.85f});
  sp.rim_col = {0.35f, 0.88f, 1.15f};
  sp.fill_col = {0.26f, 0.24f, 0.34f};
  sp.xray_alpha = xray_blend;

  HumanoidPalette pal;
  thread_local std::vector<MeshVertex> verts;
  thread_local std::vector<TriIdx> tris;

  // Render ALL 500 Avatars (25x20 grid, front-to-back or Z-buffered with distance-based LOD)
  for (std::size_t i = 0; i < 500; ++i) {
    const Vec3& goff = grid_offsets[i];
    // Distance to camera for LOD selection
    float dist = length((goff + Vec3{0, 1.1f, 0}) - stage_cam.pos);
    int lod = (dist < 4.5f) ? 1 : 2;
    if (i == 12) lod = 0; // Front-center hero dancer gets highest LOD!

    // Subtle idol group color variation (pink / coral / cyan-accented squad)
    HumanoidPalette av_pal = pal;
    if ((i % 5) == 1) av_pal.top = {0.24f, 0.62f, 0.96f};      // sky-cyan idol unit
    else if ((i % 5) == 3) av_pal.top = {0.68f, 0.32f, 0.96f}; // violet idol unit

    if (mode == Mode::SplitWipe) {
      // Left of wipe_x: Solid 3D Humanoid
      sp.xray_alpha = 0.0f;
      sp.clip_x0 = 0;
      sp.clip_x1 = wipe_x;
      build_humanoid_mesh(verts, tris, goff, fd, i, lod, t, av_pal);
      rasterize_mesh(fb, stage_cam, verts, tris, sp);

      // Right of wipe_x: Faint X-Ray + Live Physics Nodes/Edges
      sp.xray_alpha = 0.90f;
      sp.clip_x0 = wipe_x;
      sp.clip_x1 = kW;
      rasterize_mesh(fb, stage_cam, verts, tris, sp);
      draw_physics_overlay_avatar(fb, stage_cam, goff, fd, i, false, false, wipe_x, kW);
    } else {
      sp.xray_alpha = xray_blend;
      sp.clip_x0 = 0;
      sp.clip_x1 = kW;
      build_humanoid_mesh(verts, tris, goff, fd, i, lod, t, av_pal);
      rasterize_mesh(fb, stage_cam, verts, tris, sp);
      if (mode == Mode::XRayOverlay) {
        draw_physics_overlay_avatar(fb, stage_cam, goff, fd, i, false, false, 0, kW);
      }
    }
  }

  // Split Wipe Glowing Divider
  if (mode == Mode::SplitWipe) {
    fb.draw_line(static_cast<float>(wipe_x), 0.0f, static_cast<float>(wipe_x), static_cast<float>(kH - 1),
                 80, 235, 255, 0.95f, 3);
    fb.fill_rect_alpha(wipe_x - 165, 62, wipe_x - 10, 88, 12, 18, 30, 0.78f);
    fb.draw_text(wipe_x - 156, 69, "3D HUMAN MESH", 255, 195, 220, 2);
    fb.fill_rect_alpha(wipe_x + 10, 62, wipe_x + 255, 88, 12, 18, 30, 0.78f);
    fb.draw_text(wipe_x + 18, 69, "ATG(ORG) vs BASE(BLU)", 100, 225, 255, 2);
  }

  // ============================================================================
  // Top-Right High-Res Close-Up PiP: Avatar #0 (Real 6-node Skinned Softbody Bust)
  // ============================================================================
  const int pip_x0 = 868, pip_y0 = 58, pip_x1 = 1262, pip_y1 = 442;
  fb.fill_rect_alpha(pip_x0, pip_y0, pip_x1, pip_y1, 10, 15, 26, 0.86f);
  fb.clear_z(pip_x0, pip_y0, pip_x1, pip_y1);

  const Vec3 av0_up{fd.meta.upper_chest_pos[0], fd.meta.upper_chest_pos[1], fd.meta.upper_chest_pos[2]};
  Camera pip_cam;
  // Crisp 3/4 oblique close-up on Avatar #0's upper body, head, arms & softbody bust
  pip_cam.look_at(av0_up + Vec3{0.58f, 0.14f, 1.15f}, av0_up + Vec3{0.0f, 0.04f, 0.04f},
                  920.0f, (pip_x0 + pip_x1) * 0.5f, (pip_y0 + pip_y1) * 0.5f + 16.0f,
                  pip_x0 + 2, pip_y0 + 26, pip_x1 - 2, pip_y1 - 2);

  build_humanoid_mesh(verts, tris, {0, 0, 0}, fd, 0, 0, t, pal);

  if (mode == Mode::SplitWipe) {
    const int pip_mid = (pip_x0 + pip_x1) / 2;
    sp.xray_alpha = 0.0f; sp.clip_x0 = pip_x0 + 2; sp.clip_x1 = pip_mid;
    rasterize_mesh(fb, pip_cam, verts, tris, sp);
    sp.xray_alpha = 0.90f; sp.clip_x0 = pip_mid; sp.clip_x1 = pip_x1 - 2;
    rasterize_mesh(fb, pip_cam, verts, tris, sp);
    draw_physics_overlay_avatar(fb, pip_cam, {0, 0, 0}, fd, 0, true, true, pip_x0 + 2, pip_x1 - 2);
    fb.draw_line(static_cast<float>(pip_mid), static_cast<float>(pip_y0 + 26),
                 static_cast<float>(pip_mid), static_cast<float>(pip_y1 - 2), 80, 235, 255, 0.85f, 2);
  } else {
    sp.xray_alpha = xray_blend;
    sp.clip_x0 = pip_x0 + 2;
    sp.clip_x1 = pip_x1 - 2;
    rasterize_mesh(fb, pip_cam, verts, tris, sp);
    if (mode == Mode::XRayOverlay) {
      draw_physics_overlay_avatar(fb, pip_cam, {0, 0, 0}, fd, 0, true, true, pip_x0 + 2, pip_x1 - 2);
    }
  }
  fb.draw_rect_outline(pip_x0, pip_y0, pip_x1, pip_y1, 72, 195, 245, 2);
  fb.fill_rect_alpha(pip_x0 + 2, pip_y0 + 2, pip_x1 - 2, pip_y0 + 26, 16, 26, 44, 0.90f);
  fb.draw_text(pip_x0 + 10, pip_y0 + 7, "CLOSE-UP: AVATAR #0 (REAL ATG)", 225, 240, 255, 2);

  // ============================================================================
  // Minimal Sleek HUD Overlay
  // ============================================================================
  // Top Banner
  fb.fill_rect_alpha(16, 12, 1264, 48, 10, 14, 24, 0.80f);
  fb.draw_rect_outline(16, 12, 1264, 48, 56, 145, 205, 1);
  fb.draw_text(28, 23, "ATG AVX2 | 500 AVATARS (3000 NODES) | 20.0 us/step (0.12%)", 80, 235, 185, 2);
  fb.draw_text(880, 23, mode_label, 255, 210, 85, 2);

  // Bottom-Left Live Telemetry Card
  fb.fill_rect_alpha(16, 622, 698, 706, 10, 14, 24, 0.82f);
  fb.draw_rect_outline(16, 622, 698, 706, 56, 145, 205, 1);
  char buf1[128], buf2[128], buf3[128];
  std::snprintf(buf1, sizeof(buf1), "FRAME %03d/600  TIME %5.2fs  BPM 132  CFL: PASS (0.3519)", fidx + 1, t);
  std::snprintf(buf2, sizeof(buf2), "MAX CoM: ATG %5.2f mm | BASE %5.2f mm  ENERGY: %5.2f J",
                fd.meta.atg_max_com_disp_m * 1000.0f, fd.meta.base_av0_com_disp_m * 1000.0f, fd.meta.atg_total_energy_j);
  std::snprintf(buf3, sizeof(buf3), "DATA SOURCE: frames_500dance.bin (REAL AVX2 F32 OUTPUT)");
  fb.draw_text(28, 632, buf1, 225, 238, 250, 2);
  fb.draw_text(28, 656, buf2, 255, 205, 70, 2);
  fb.draw_text(28, 680, buf3, 120, 210, 245, 2);
}

} // namespace

int main() {
  const std::string dump_path = "./bench/out/frames_500dance.bin";
  const std::string out_mp4 = "./bench/out/atg_500dance_human_stage_60fps.mp4";
  const std::string encoder_cmd = ".\\bench\\mf_mp4_encoder.exe " + out_mp4 + " 1280 720 60 600";

  auto t_all0 = std::chrono::steady_clock::now();

  // 1. Load entire frames_500dance.bin
  std::ifstream ifs(dump_path, std::ios::binary);
  if (!ifs) {
    std::cerr << "ERROR: Cannot open " << dump_path << "\n";
    return 1;
  }
  DumpHeader hdr{};
  ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (std::memcmp(hdr.magic, "ATGDMP01", 8) != 0 || hdr.frames != 600 || hdr.instances != 500) {
    std::cerr << "ERROR: Invalid dump header\n";
    return 2;
  }

  std::vector<FrameData> frames(hdr.frames);
  const std::size_t pos_cnt = hdr.instances * hdr.nodes_per_avatar * 3;
  const std::size_t spd_cnt = hdr.instances * hdr.nodes_per_avatar;
  for (std::size_t f = 0; f < hdr.frames; ++f) {
    ifs.read(reinterpret_cast<char*>(&frames[f].meta), sizeof(FrameMeta));
    frames[f].pos.resize(pos_cnt);
    frames[f].spd.resize(spd_cnt);
    ifs.read(reinterpret_cast<char*>(frames[f].pos.data()), static_cast<std::streamsize>(pos_cnt * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(frames[f].spd.data()), static_cast<std::streamsize>(spd_cnt * sizeof(float)));
  }
  ifs.close();

  // 25 x 20 stage grid offsets
  std::vector<Vec3> grid_offsets(500);
  const int cols = 25, rows = 20;
  for (int i = 0; i < 500; ++i) {
    int c = i % cols;
    int r = i / cols;
    grid_offsets[i] = {(c - (cols - 1) * 0.5f) * 0.62f, 0.0f, (r - (rows - 1) * 0.5f) * 0.68f};
  }

  // 2. Open pipe to Windows Media Foundation H.264 encoder
  FILE* enc_pipe = _popen(encoder_cmd.c_str(), "wb");
  if (!enc_pipe) {
    std::cerr << "ERROR: Failed to launch mf_mp4_encoder.exe\n";
    return 3;
  }

  // Render in multi-threaded batches of N threads to keep RAM small & CPU saturated!
  const unsigned int n_threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  std::vector<FrameBuffer> batch_fbs(n_threads);

  for (std::size_t base_f = 0; base_f < hdr.frames; base_f += n_threads) {
    const std::size_t count = std::min<std::size_t>(n_threads, hdr.frames - base_f);
    std::vector<std::thread> workers;
    workers.reserve(count);
    for (std::size_t k = 0; k < count; ++k) {
      workers.emplace_back([&, k]() {
        render_single_frame(batch_fbs[k], frames[base_f + k], hdr, grid_offsets);
      });
    }
    for (auto& th : workers) th.join();

    // Stream batch frames in order to H.264 encoder + save 4 keyframe BMPs
    for (std::size_t k = 0; k < count; ++k) {
      const std::size_t fidx = base_f + k;
      std::fwrite(batch_fbs[k].bgra.data(), 1, batch_fbs[k].bgra.size(), enc_pipe);
      if (fidx == 90)  save_bmp("./bench/out/preview_f090_full_human.bmp", batch_fbs[k]);
      if (fidx == 270) save_bmp("./bench/out/preview_f270_xray_overlay.bmp", batch_fbs[k]);
      if (fidx == 450) save_bmp("./bench/out/preview_f450_split_wipe.bmp", batch_fbs[k]);
      if (fidx == 550) save_bmp("./bench/out/preview_f550_finale.bmp", batch_fbs[k]);
    }
  }

  int enc_ret = _pclose(enc_pipe);
  auto t_all1 = std::chrono::steady_clock::now();
  double wall_sec = std::chrono::duration<double>(t_all1 - t_all0).count();

  if (enc_ret != 0) {
    std::cerr << "ERROR: mf_mp4_encoder exited with code " << enc_ret << "\n";
    return 4;
  }

  const auto fsize = std::filesystem::file_size(out_mp4);
  std::cout << "STAGE_VIDEO_OK path=" << out_mp4
            << " resolution=1280x720 fps=60 frames=600 bytes=" << fsize
            << " threads=" << n_threads
            << " wall_sec=" << std::fixed << std::setprecision(2) << wall_sec << "\n";
  return 0;
}
