// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// Decodes specified frame indices directly from an MP4 using Windows Media Foundation IMFSourceReader
// Usage: mf_mp4_extract_frame.exe <input.mp4> <frame_idx> <out.bmp> [frame_idx2 out2.bmp ...]

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
#pragma comment(lib, "ole32.lib")

static void write_bmp_topdown_bgra(const std::string& path, const std::uint8_t* bgra, int w, int h, int stride) {
  std::ofstream ofs(path, std::ios::binary);
  const int row_bytes = w * 3;
  const int img_size = row_bytes * h;
  std::uint8_t hdr[54] = {0};
  hdr[0] = 'B'; hdr[1] = 'M';
  int file_size = 54 + img_size;
  std::memcpy(hdr + 2, &file_size, 4);
  int data_off = 54;
  std::memcpy(hdr + 10, &data_off, 4);
  int info_sz = 40;
  std::memcpy(hdr + 14, &info_sz, 4);
  std::memcpy(hdr + 18, &w, 4);
  std::memcpy(hdr + 22, &h, 4);
  std::uint16_t planes = 1, bpp = 24;
  std::memcpy(hdr + 26, &planes, 2);
  std::memcpy(hdr + 28, &bpp, 2);
  std::memcpy(hdr + 34, &img_size, 4);
  ofs.write(reinterpret_cast<const char*>(hdr), 54);

  std::vector<std::uint8_t> row(row_bytes);
  // BMP stores bottom-to-top; input bgra with positive stride is top-to-bottom
  for (int y = h - 1; y >= 0; --y) {
    const std::uint8_t* src = bgra + static_cast<std::size_t>(y) * stride;
    for (int x = 0; x < w; ++x) {
      row[x * 3 + 0] = src[x * 4 + 0];
      row[x * 3 + 1] = src[x * 4 + 1];
      row[x * 3 + 2] = src[x * 4 + 2];
    }
    ofs.write(reinterpret_cast<const char*>(row.data()), row_bytes);
  }
}

int main(int argc, char** argv) {
  if (argc < 4 || ((argc - 2) % 2) != 0) {
    std::fprintf(stderr, "Usage: %s <in.mp4> <frame_idx> <out.bmp> ...\n", argv[0]);
    return 1;
  }
  const std::string in_utf8 = argv[1];
  std::wstring in_wide(in_utf8.begin(), in_utf8.end());
  std::vector<std::pair<int, std::string>> targets;
  int max_target = -1;
  for (int i = 2; i < argc; i += 2) {
    int f = std::atoi(argv[i]);
    targets.emplace_back(f, argv[i + 1]);
    if (f > max_target) max_target = f;
  }

  HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
  if (FAILED(hr)) return 2;
  hr = MFStartup(MF_VERSION);
  if (FAILED(hr)) { CoUninitialize(); return 3; }

  IMFAttributes* attrs = nullptr;
  IMFSourceReader* reader = nullptr;
  IMFMediaType* out_type = nullptr;
  IMFMediaType* cur_type = nullptr;
  UINT32 w = 0, h = 0, fps_num = 0, fps_den = 1;
  int decoded_frames = 0;

  do {
    MFCreateAttributes(&attrs, 1);
    attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
    hr = MFCreateSourceReaderFromURL(in_wide.c_str(), attrs, &reader);
    if (FAILED(hr)) { std::fprintf(stderr, "Open MP4 failed: 0x%08lx\n", hr); break; }

    MFCreateMediaType(&out_type);
    out_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    out_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    hr = reader->SetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, nullptr, out_type);
    if (FAILED(hr)) { std::fprintf(stderr, "SetCurrentMediaType failed: 0x%08lx\n", hr); break; }

    hr = reader->GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, &cur_type);
    if (FAILED(hr)) break;
    MFGetAttributeSize(cur_type, MF_MT_FRAME_SIZE, &w, &h);
    MFGetAttributeRatio(cur_type, MF_MT_FRAME_RATE, &fps_num, &fps_den);
    UINT32 stride_u32 = w * 4;
    cur_type->GetUINT32(MF_MT_DEFAULT_STRIDE, &stride_u32);
    int stride = static_cast<int>(stride_u32);

    while (true) {
      DWORD flags = 0;
      LONGLONG ts = 0;
      IMFSample* sample = nullptr;
      hr = reader->ReadSample(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, nullptr, &flags, &ts, &sample);
      if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) {
        if (sample) sample->Release();
        break;
      }
      if (sample) {
        for (const auto& kv : targets) {
          if (kv.first == decoded_frames) {
            IMFMediaBuffer* buf = nullptr;
            if (SUCCEEDED(sample->ConvertToContiguousBuffer(&buf))) {
              BYTE* ptr = nullptr;
              DWORD max_len = 0, cur_len = 0;
              if (SUCCEEDED(buf->Lock(&ptr, &max_len, &cur_len))) {
                write_bmp_topdown_bgra(kv.second, ptr, static_cast<int>(w), static_cast<int>(h), stride);
                buf->Unlock();
              }
              buf->Release();
            }
          }
        }
        sample->Release();
        ++decoded_frames;
      }
    }
    std::printf("MP4_DECODE_OK w=%u h=%u fps=%u/%u total_decoded_frames=%d\n", w, h, fps_num, fps_den, decoded_frames);
  } while (false);

  if (cur_type) cur_type->Release();
  if (out_type) out_type->Release();
  if (reader) reader->Release();
  if (attrs) attrs->Release();
  MFShutdown();
  CoUninitialize();
  return 0;
}
