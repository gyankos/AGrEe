#include <chrono>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdint>
int main(){ const size_t S=4096/8; std::vector<uint64_t> buf(40*S,0);
 for(size_t pg:{1,2,4,16,256}) for(size_t K:{4,8,10,12,13,14,16,24,32}){ if(K*pg*S>buf.size()&&pg>1) { buf.assign(K*pg*S+1,0);} 
   for(size_t i=0;i<K;++i) buf[i*pg*S]=((i+1)%K)*pg*S; size_t p=0; const size_t n=2000000; std::vector<double> t;
   for(int rep=0;rep<5;++rep){ auto t0=std::chrono::steady_clock::now(); for(size_t i=0;i<n;++i) p=buf[p]; asm volatile(""::"r"(p)); t.push_back(std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t0).count()/n);} std::sort(t.begin(),t.end());
   std::printf("stride %zu KiB K=%zu %.2f ns\n",pg*4,K,t[2]); } }
