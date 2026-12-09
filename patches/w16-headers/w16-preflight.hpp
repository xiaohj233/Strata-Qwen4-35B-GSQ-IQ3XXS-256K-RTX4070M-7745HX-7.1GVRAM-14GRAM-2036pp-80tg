#pragma once
#include <cstdint>
#include <limits>
namespace strata::prefill::ag_v2 {
constexpr uint64_t MiB=1ull<<20;
constexpr uint64_t long_native=244801,long_body=244796;
constexpr uint64_t S0=12288, S1=13824, T=768, K=8, NE=256, N=2048, HC=4, D=N*HC;
constexpr uint64_t pair_bytes=64*MiB;
constexpr uint64_t min_s=2*T, max_s=12288;
constexpr uint64_t short_native=64399, short_body=64394;
constexpr uint64_t test_native=128980, test_body=128975; // next gate: actual runtime and same fixture attested, not shape guessed from request caption
constexpr uint64_t ceil256(uint64_t x) { return (x+255)&~255ull; }
struct Sizes {
 uint64_t arena=0, ids_words=0, table_words=0;
};
constexpr Sizes stock(uint64_t s, uint64_t group, bool fused) {
 if(s<min_s||s>S1||s%T||group==0||group>T*K) return {};
 const uint64_t rows=s*K, entries=NE+rows/group+2, table=5*rows+3*entries;
 const uint64_t per=(2*N+HC+2*K)*4+N*2+D*4;
 return {s*per+table*4+4096+(fused ? s*(N/64)*80+256 : 0),2*rows,table};
}
constexpr bool qualified_short(uint64_t native,uint64_t body){return native==short_native&&body==short_body;}
constexpr bool qualified_medium(uint64_t native,uint64_t body){return native==test_native&&body==test_body;}
constexpr bool valid_span(uint64_t full,uint64_t pos,uint64_t body){
 return full<=262144 && body>=min_s && pos<=full && body<=full-pos;
}
enum class Mode:uint8_t { legacy, shape13824, stock12288_w16, shape13824_w16, stock7680_w16, stock_fit_w16 };
constexpr uint64_t exact_shape(Mode m){
 return m==Mode::stock7680_w16?7680:m==Mode::stock12288_w16?12288:m==Mode::legacy?0:13824;
}
enum class Why:uint8_t { off, no_scope, guard_not_fresh, resources, size, insufficient, ready };
struct Live {
 bool want_shape=false,want_w16=false, trusted_solo_cold=false, true_geometry=false, even_off=false;
 bool sensor_watchdog_live=false, reserve_owner_match=false, ready_events=false, taps_preowned=false;
 bool safe_paths=false, weights_verified=false, free_read=false;
 uint64_t actual_body=0, actual_native=0, actual_pos=0, current_s=0, group=0, free_bytes=0, free_margin=0, ids_words=0, table_words=0, generation=0, reserve_generation=0;
 bool fused=false; uint64_t requested_s=0;
};
struct Plan { Mode mode=Mode::legacy; Why reason=Why::off; uint64_t bytes=0, w16_offset=0, actual_s=0; };
constexpr Plan decide(const Live& live) {
 if(!live.want_shape&&!live.want_w16) return {};
 if(!live.trusted_solo_cold||!live.true_geometry||!valid_span(live.actual_native,live.actual_pos,live.actual_body)||
     live.want_shape||live.current_s!=0) return {Mode::legacy,Why::no_scope};
 if(!live.sensor_watchdog_live||!live.free_read) return {Mode::legacy,Why::guard_not_fresh};
 if(!live.reserve_owner_match||!live.ready_events||!live.taps_preowned|| !live.generation||
    live.generation!=live.reserve_generation||(live.want_w16&&(!live.safe_paths||!live.weights_verified)))
  return {Mode::legacy,Why::resources};
 const uint64_t top=(live.requested_s<max_s?live.requested_s:max_s)/T*T;
 for(uint64_t width=top;width>=min_s;width-=T){
   uint64_t effective=width;
   if(!live.even_off){
      const uint64_t k=(live.actual_body+width-1)/width;
      effective=((live.actual_body+k-1)/k+T-1)/T*T;
      if(effective>width||effective<min_s)continue;
      const uint64_t again=(live.actual_body+effective-1)/effective;
      const uint64_t balanced=((live.actual_body+again-1)/again+T-1)/T*T;
      if(balanced<effective)continue; // stock chain must not reallocate a committed lease
   }
   const Sizes s=stock(effective,live.group,live.fused);
   if(!s.arena||live.ids_words<s.ids_words||live.table_words<s.table_words){if(live.want_shape)break;continue;}
   const uint64_t carve=live.want_w16?ceil256(s.arena):0;
   const uint64_t need=live.want_w16?carve+pair_bytes:s.arena;
   if(live.free_margin<=live.free_bytes&&need<=live.free_bytes-live.free_margin)
       return {live.want_shape?(live.want_w16?Mode::shape13824_w16:Mode::shape13824):Mode::stock_fit_w16,
               Why::ready,need,carve,effective};
   if(live.want_shape)break;
 }
 return {Mode::legacy,Why::insufficient};
}
enum class Role:uint8_t { gdn_qkv, gdn_gate, qsa_q, qsa_out, gdn_out };
constexpr bool valid(Role r,int type,int n,int k) {
 const bool q4q5iq4=type==12||type==13||type==23;
 if(r==Role::gdn_qkv||r==Role::qsa_q) return q4q5iq4 && k==2048&&n==8192;
 if(r==Role::gdn_gate) return q4q5iq4 && k==2048&&n==4096;
 if(r==Role::gdn_out) return (q4q5iq4||type==14)&&k==4096&&n==2048;
 return r==Role::qsa_out && (type==12||type==13||type==14)&&k==4096&&n==2048;
}
struct Key {
 const void* original=nullptr;
 uint64_t generation=0, super=0;
 int layer=-1,type=-1,n=0,k=0;
 Role role=Role::gdn_qkv;
 constexpr bool operator==(const Key&) const = default;
};
constexpr bool supported_t(int n){return n>=1&&n<=(int)T;}
constexpr int slot(Role r){return r==Role::gdn_out?2:(r==Role::gdn_gate||r==Role::qsa_out)?1:0;}
constexpr uint64_t slot_offset(int s){return s==0?0:s==1?32*MiB:48*MiB;}
constexpr uint64_t slot_capacity(int s){return s==0?32*MiB:16*MiB;}
constexpr bool bin_fits(Role r,int type,int n,int k,int t){
 return valid(r,type,n,k)&&supported_t(t)&&2ull*(uint64_t)n*(uint64_t)k<=slot_capacity(slot(r))
   && slot_offset(slot(r))+slot_capacity(slot(r))<=pair_bytes;
}
}
