// Compare the six public extension results with the fixed upstream CPU routine.
// This uses the original ksw.o produced by the release build.
#include "extend.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <random>
#include <vector>
extern "C" int ksw_extend2(int,const uint8_t*,int,const uint8_t*,int,
                          const int8_t*,int,int,int,int,int,int,int,int,
                          int*,int*,int*,int*,int*);
using namespace fw_align;
int main(){
    auto a=allocate(std::getenv("CUDA_VISIBLE_DEVICES"),1024);
    std::mt19937 gen(20261221);
    int mismatches=0,totals=0,paired=0;
    for (int batch=0;batch<96;batch++){
        size_t off=0;
        Result expected[1024];
        for(int j=0;j<1024;j++){
            const int ns[]={1,2,16,31,32,33,63,64,65,95,96,97,127,128,129,150,192,256,511,512};
            int n=(j%4==0?ns[gen()%20]:1+gen()%151);
            int m=(j%113==0?0:j%171==0?MaxT:1+gen()%(2*n+10));
            int od=6,oi=6,de=1,ie=1,clip=5,drop=100,w=100,score=1+gen()%150;
            if (j%3==0) {
                od=gen()%15;oi=gen()%15;de=1+gen()%5;ie=1+gen()%5;
                clip=gen()%11;drop=gen()%100;w=1+gen()%128;
            }
            auto& x=a.requests[j];
            bool second=(j%4==1);
            if(second){score=expected[j-1].score;++paired;}
            x=Extension{n,m,(int)off,od,de,oi,ie,w,clip,drop,second?-1:score,{}};
            for(int k=0;k<25;k++) x.matrix[k]= k/5==4 || k%5==4 ? -1 : (k/5==k%5?1:-4);
            if(j%7==0) for(auto &e:x.matrix)e=int(gen()%15)-10;
            auto q=a.seq+off,t=q+n;
            for(int i=0;i<n;i++)q[i]=gen()%5;
            for(int i=0;i<m;i++)t[i]=i<n && gen()%5 ? q[i] : gen()%5;
            auto &v=expected[j];
            v.score=ksw_extend2(n,q,m,t,5,x.matrix,od,de,oi,ie,w,clip,drop,score,&v.query,&v.target,
                                  &v.global_target,&v.global_score,&v.max_offset);
            off+=n+m;
        }
        evaluate(a,1024,off);
        for(int j=0;j<1024;j++) {
            const auto &a1=a.responses[j], &b1=expected[j]; ++totals;
            if(a1.score!=b1.score || a1.query!=b1.query || a1.target!=b1.target ||
               a1.global_target!=b1.global_target || a1.global_score!=b1.global_score ||
               a1.max_offset!=b1.max_offset) {
                if(mismatches<6)std::printf("mismatch batch=%d job=%d q=%d t=%d expected=%d,%d,%d,%d,%d,%d actual=%d,%d,%d,%d,%d,%d\n",
                   batch,j,a.requests[j].qlen,a.requests[j].tlen,b1.score,b1.query,b1.target,b1.global_target,b1.global_score,b1.max_offset,
                   a1.score,a1.query,a1.target,a1.global_target,a1.global_score,a1.max_offset);
                ++mismatches;
            }
        }
    }
    std::printf("%d cases, %d linked right extensions, %d different\n",totals,paired,mismatches);
    release(a);return mismatches?1:0;
}
