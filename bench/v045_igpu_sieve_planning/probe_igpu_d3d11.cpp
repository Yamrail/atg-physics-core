// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_4.h>
#include <d3dcompiler.h>
#include <cstdio>
#include <cstring>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3dcompiler.lib")

int main() {
  IDXGIFactory1* fac = nullptr;
  HRESULT hr = CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fac));
  if (FAILED(hr) || !fac) { std::printf("DXGI_FAIL hr=0x%08lx\n", hr); return 1; }

  IDXGIAdapter1* ad = nullptr;
  bool found_hw = false;
  for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
    DXGI_ADAPTER_DESC1 desc{};
    ad->GetDesc1(&desc);
    bool is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
    std::printf("ADAPTER[%u] name=%ls vendor=0x%04x device=0x%04x ded_mb=%llu shared_mb=%llu sw=%d\n",
                i, desc.Description, desc.VendorId, desc.DeviceId,
                static_cast<unsigned long long>(desc.DedicatedVideoMemory >> 20),
                static_cast<unsigned long long>(desc.SharedSystemMemory >> 20), is_sw ? 1 : 0);
    if (!is_sw && !found_hw) {
      ID3D11Device* dev = nullptr; ID3D11DeviceContext* ctx = nullptr;
      D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
      hr = D3D11CreateDevice(ad, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
      if (SUCCEEDED(hr) && dev) {
        const char* hlsl = "RWStructuredBuffer<float> Out : register(u0); [numthreads(64,1,1)] void main(uint3 id:SV_DispatchThreadID){ Out[id.x] = float(id.x) * 2.0f + 1.0f; }";
        ID3DBlob* blob = nullptr; ID3DBlob* err = nullptr;
        hr = D3DCompile(hlsl, std::strlen(hlsl), nullptr, nullptr, nullptr, "main", "cs_5_0", 0, 0, &blob, &err);
        if (SUCCEEDED(hr) && blob) {
          ID3D11ComputeShader* cs = nullptr;
          hr = dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &cs);
          if (SUCCEEDED(hr) && cs) {
            D3D11_BUFFER_DESC bd{}; bd.ByteWidth = 64 * 4; bd.Usage = D3D11_USAGE_DEFAULT;
            bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS; bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; bd.StructureByteStride = 4;
            ID3D11Buffer* buf = nullptr; dev->CreateBuffer(&bd, nullptr, &buf);
            ID3D11UnorderedAccessView* uav = nullptr; dev->CreateUnorderedAccessView(buf, nullptr, &uav);
            ctx->CSSetShader(cs, nullptr, 0); ctx->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
            ctx->Dispatch(1, 1, 1); ctx->Flush();
            D3D11_BUFFER_DESC sbd = bd; sbd.Usage = D3D11_USAGE_STAGING; sbd.BindFlags = 0; sbd.CPUAccessFlags = D3D11_CPU_ACCESS_READ; sbd.MiscFlags = 0;
            ID3D11Buffer* stg = nullptr; dev->CreateBuffer(&sbd, nullptr, &stg);
            ctx->CopyResource(stg, buf);
            D3D11_MAPPED_SUBRESOURCE map{};
            if (SUCCEEDED(ctx->Map(stg, 0, D3D11_MAP_READ, 0, &map))) {
              const float* p = static_cast<const float*>(map.pData);
              std::printf("HW_COMPUTE_OK fl=0x%x out[0]=%.1f out[7]=%.1f out[63]=%.1f\n", fl, p[0], p[7], p[63]);
              ctx->Unmap(stg, 0);
              found_hw = true;
            }
            if (stg) stg->Release(); if (uav) uav->Release(); if (buf) buf->Release(); cs->Release();
          }
          blob->Release();
        }
        if (err) err->Release();
        ctx->Release(); dev->Release();
      } else {
        std::printf("D3D11_CREATE_FAIL hr=0x%08lx\n", hr);
      }
    }
    ad->Release();
  }
  fac->Release();
  return found_hw ? 0 : 2;
}
