#pragma once
#include "w16-preflight.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include <cuda_runtime_api.h>
#include <cstring>
#include <string>
namespace strata::prefill::ag_v2 {
struct PairLease {
 uint16_t* data=nullptr; void* cs=nullptr; uint64_t generation=0; int device=-1;
 struct Slot { Key k{}; bool ready=false; } slots[3];
 uint64_t fills=0, hits=0;
 bool project(Gemm& gemm, const Key& k, const uint16_t* x, float* y, int t, std::string& err) {
   if(!data||!k.original||!x||!y||k.generation!=generation||k.layer<0||k.layer>=40||
      gemm.stream()!=cs||!cs||(reinterpret_cast<uintptr_t>(data)%256)!=0||!bin_fits(k.role,k.type,k.n,k.k,t)){
      err="AG_V2 W16 armed projection outside validated scope";return false;
   }
   const int i=ag_v2::slot(k.role);
   Slot& slot=slots[i];
   uint16_t* dst=data+slot_offset(i)/sizeof(uint16_t);
   if(slot.ready && slot.k.super==k.super && slot.k.layer==k.layer && !(slot.k==k)){
      err="AG_V2 W16 mutable source/shape within a single layer/super";return false;
   }
   if(!slot.ready || !(slot.k==k)){
     strata::kernels::dequant_f16(k.type,k.original,0,k.n,k.k,dst,cs);
     if(cudaPeekAtLastError()!=cudaSuccess){err="AG_V2 W16 dequant launch";return false;}
     slot={k,true};++fills;
   } else ++hits;
   // This is the same stock CUDA Gemm::f16 (same handle/workspace, ldy=0, beta=0), not a new BLAS pipeline.
   // Its cuBLAS status is fatal on NVIDIA ("ck"), and all ordered calls use the existing exact device stream.
   gemm.f16(x,dst,y,t,k.n,k.k,0,0.0f);
   return true;
 }
};
}
