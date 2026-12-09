#pragma once
#include "w16-preflight.hpp"
#include <cstdlib>
#include <cstring>
#include <string>
namespace strata::prefill::ag_v2 {
inline bool one(const char* key){const char* v=std::getenv(key);return v&&v[0]=='1'&&v[1]=='\0';}
inline bool zero_or_unset(const char* key){const char* v=std::getenv(key);return !v||!v[0]||std::strcmp(v,"0")==0;}
inline bool shape_on(){return one("STRATA_AG_V2_SHAPE13824");}
inline bool w16_on(){return one("STRATA_AG_V2_W16_70");}
inline bool requested(){return shape_on()||w16_on();}
inline bool reserve_on(){return one("STRATA_AG_V2_ROUTE_READY");}
struct Ticket {
 const void* owner=nullptr;
 const int64_t* ids=nullptr;
 int64_t body=0,native=0,pos=0;
 bool guarded=false,committed=false;
};
inline thread_local Ticket* active=nullptr;
struct Scope {
 Ticket note{};
 Ticket* old=active;
 Scope(const void* p,const int64_t* ids,int64_t n,int64_t full,int64_t pos,bool trusted,bool guardian){
   active=nullptr;
   if(requested()&&trusted&&guardian&&p&&ids&&pos>=0&&n>=0&&full>0&&valid_span(full,pos,n)){
      note={p,ids,n,full,pos,true,false};active=&note;
   }
 }
 ~Scope(){active=old;}
};
constexpr bool direct_span(int64_t n,int64_t at,int64_t to,bool win,int64_t merge,int64_t root,int64_t message,int64_t pin,int64_t turn){
 (void)root;(void)message;(void)pin;(void)turn;
 return n>0&&at>=0&&to>at&&!win&&merge<0&&valid_span(n,at,to-at);
}
enum class Reservation : uint8_t { decline, ready, fatal };
using StartupFn=Reservation(*)(const void*,std::string&);
struct Hook { const void* owner=nullptr; StartupFn f=nullptr; };
inline thread_local Hook startup{};
inline Reservation before_ready(const void* p,std::string& why){
 if(!reserve_on()||!startup.f||startup.owner!=p){why="owner startup not prepared";return Reservation::decline;}
 return startup.f(p,why);
}
}
