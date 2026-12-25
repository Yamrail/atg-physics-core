// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// Minimal Windows Media Foundation H.264 MP4 Encoder (stdin raw BGRA32 -> MP4)
// Usage: mf_mp4_encoder.exe <output.mp4> <width> <height> <fps> <num_frames>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <io.h>
#include <string>
#include <vector>

#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
#pragma comment(lib, "ole32.lib")

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr, "Usage: %s <out.mp4> <w> <h> <fps> <frames>\n", argv[0]);
    return 1;
  }
  const std::string out_utf8 = argv[1];
  const UINT32 width = static_cast<UINT32>(std::strtoul(argv[2], nullptr, 10));
  const UINT32 height = static_cast<UINT32>(std::strtoul(argv[3], nullptr, 10));
  const UINT32 fps = static_cast<UINT32>(std::strtoul(argv[4], nullptr, 10));
  const UINT32 num_frames = static_cast<UINT32>(std::strtoul(argv[5], nullptr, 10));

  _setmode(_fileno(stdin), _O_BINARY);

  std::wstring out_wide(out_utf8.begin(), out_utf8.end());

  HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
  if (FAILED(hr)) { std::fprintf(stderr, "CoInit failed: 0x%08lx\n", hr); return 2; }
  hr = MFStartup(MF_VERSION);
  if (FAILED(hr)) { std::fprintf(stderr, "MFStartup failed: 0x%08lx\n", hr); CoUninitialize(); return 3; }

  IMFSinkWriter* writer = nullptr;
  IMFMediaType* type_out = nullptr;
  IMFMediaType* type_in = nullptr;
  DWORD stream_index = 0;

  do {
    hr = MFCreateSinkWriterFromURL(out_wide.c_str(), nullptr, nullptr, &writer);
    if (FAILED(hr)) { std::fprintf(stderr, "CreateSinkWriter failed: 0x%08lx\n", hr); break; }

    hr = MFCreateMediaType(&type_out);
    if (FAILED(hr)) break;
    type_out->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    type_out->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_H264);
    type_out->SetUINT32(MF_MT_AVG_BITRATE, 8000000); // 8 Mbps crisp 720p60
    type_out->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(type_out, MF_MT_FRAME_SIZE, width, height);
    MFSetAttributeRatio(type_out, MF_MT_FRAME_RATE, fps, 1);
    MFSetAttributeRatio(type_out, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);

    hr = writer->AddStream(type_out, &stream_index);
    if (FAILED(hr)) { std::fprintf(stderr, "AddStream failed: 0x%08lx\n", hr); break; }

    hr = MFCreateMediaType(&type_in);
    if (FAILED(hr)) break;
    type_in->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    type_in->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    type_in->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(type_in, MF_MT_FRAME_SIZE, width, height);
    MFSetAttributeRatio(type_in, MF_MT_FRAME_RATE, fps, 1);
    MFSetAttributeRatio(type_in, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
    type_in->SetUINT32(MF_MT_DEFAULT_STRIDE, width * 4);

    hr = writer->SetInputMediaType(stream_index, type_in, nullptr);
    if (FAILED(hr)) { std::fprintf(stderr, "SetInputMediaType failed: 0x%08lx\n", hr); break; }

    hr = writer->BeginWriting();
    if (FAILED(hr)) { std::fprintf(stderr, "BeginWriting failed: 0x%08lx\n", hr); break; }

    const DWORD frame_bytes = width * height * 4;
    const LONGLONG frame_dur = 10000000LL / static_cast<LONGLONG>(fps);
    std::vector<std::uint8_t> buf(frame_bytes);

    for (UINT32 f = 0; f < num_frames; ++f) {
      std::size_t got = std::fread(buf.data(), 1, frame_bytes, stdin);
      if (got != frame_bytes) {
        std::fprintf(stderr, "Short read at frame %u (%zu/%u)\n", f, got, frame_bytes);
        hr = E_FAIL;
        break;
      }

      IMFMediaBuffer* mf_buf = nullptr;
      IMFSample* sample = nullptr;
      hr = MFCreateMemoryBuffer(frame_bytes, &mf_buf);
      if (FAILED(hr)) break;
      BYTE* dst = nullptr;
      hr = mf_buf->Lock(&dst, nullptr, nullptr);
      if (SUCCEEDED(hr)) {
        // Positive MF_MT_DEFAULT_STRIDE (width * 4) is top-down BGRA32 in Media Foundation
        std::memcpy(dst, buf.data(), frame_bytes);
        mf_buf->Unlock();
        mf_buf->SetCurrentLength(frame_bytes);
      }
      if (SUCCEEDED(hr)) hr = MFCreateSample(&sample);
      if (SUCCEEDED(hr)) {
        sample->AddBuffer(mf_buf);
        sample->SetSampleTime(static_cast<LONGLONG>(f) * frame_dur);
        sample->SetSampleDuration(frame_dur);
        hr = writer->WriteSample(stream_index, sample);
      }
      if (sample) sample->Release();
      if (mf_buf) mf_buf->Release();
      if (FAILED(hr)) {
        std::fprintf(stderr, "WriteSample failed at frame %u: 0x%08lx\n", f, hr);
        break;
      }
    }

    if (SUCCEEDED(hr)) {
      hr = writer->Finalize();
      if (FAILED(hr)) std::fprintf(stderr, "Finalize failed: 0x%08lx\n", hr);
    }
  } while (false);

  if (type_in) type_in->Release();
  if (type_out) type_out->Release();
  if (writer) writer->Release();
  MFShutdown();
  CoUninitialize();
  return SUCCEEDED(hr) ? 0 : 4;
}
