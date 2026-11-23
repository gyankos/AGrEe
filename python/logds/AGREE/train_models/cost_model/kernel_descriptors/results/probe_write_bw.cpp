#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
using clk=std::chrono::steady_clock;
template<class F> double med(F f){std::vector<double> t;for(int r=0;r<9;++r){auto a=clk::now();f();t.push_back(std::chrono::duration<double>(clk::now()-a).count());}std::sort(t.begin(),t.end());return t[4];}
int main(){for(size_t b:{size_t(16)<<10,size_t(1)<<20,size_t(8)<<20,size_t(64)<<20}){char*x=(char*)aligned_alloc(4096,b),*y=(char*)aligned_alloc(4096,b);memset(x,1,b);memset(y,2,b);int reps=std::max<size_t>(1,(size_t(256)<<20)/b);
 double ms=med([&]{for(int i=0;i<reps;++i){memset(x,i,b);asm volatile(""::"r"(x):"memory");}})/reps;
 double mc=med([&]{for(int i=0;i<reps;++i){memcpy(y,x,b);asm volatile(""::"r"(y):"memory");}})/reps;
 std::printf("%9zu B  memset %.1f GB/s   memcpy %.1f GB/s (dst bytes)\n",b,b/ms/1e9,b/mc/1e9);}}
