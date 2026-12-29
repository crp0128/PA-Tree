// Allocation by the most recent draft rank, plus an optional all-top1 state.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
struct Cell {double score=0; uint64_t code=0;};
using Table=std::array<std::array<Cell,4>,8>;
extern "C" int path_tree(const float *x,const int *stops,int ns,int budget,
                         int states,double gamma,double floor,double cost,int *result){
 if(states<1||states>3||budget<1||budget>7)return -1;
 const float *raw=x+112,*p=raw+7;
 std::array<Table,4> next{},curr{};
 double path[8]={1.},prior[8]={1.};
 for(int d=0;d<budget;++d){
    path[d+1]=path[d]*p[16*d]*(d?gamma:1.);
    prior[d+1]=prior[d]*raw[d];
 }
 for(int d=budget-1;d>=0;--d){
    const int lim=budget-d;
    curr={};
    for(int st=0;st<states+(floor>0);++st){
      const bool main=st==states;
      const float* s=p+((main?0:st)*7+d)*16;
      auto& f=curr[st];f[0][0].code=1;
      // Preserve stable high-score-first ordering on ties.
      int order[16];
      for(int r=0;r<16;++r)order[r]=r;
      std::sort(order,order+16,[&](int a,int b){return s[a]>s[b]||(s[a]==s[b]&&a<b);});
      for(int r:order){
        const bool terminal=std::find(stops,stops+ns,int(x[16*d+r]))!=stops+ns;
        const bool keep=main&&r==0;
        const int child=keep?states:std::min(r,states-1);
        const double w=(main?path[d]:1.)*s[r]*(d?gamma:1.);
        const double base=w+(keep?floor*std::max(0.,prior[d+1]-w):0.);
        for(int n=lim-1;n>=0;--n)for(int l=0;l<=std::min(n,2);++l){
            const Cell z=f[n][l];if(!z.code)continue;
            auto put=[&](int a,int b,double sum,uint64_t suffix){
                auto& y=f[n+a][l+b];
                if(!y.code||sum>y.score)y={sum,(z.code<<(7*a))|(uint64_t(16*d+r)<<(7*(a-1)))|suffix};
            };
            put(1,1,z.score+base,0);
            if(terminal)continue;
            for(int a=1;a+n<lim;++a)for(int b=1;b<=std::min(a,3-l);++b){
                const Cell sub=next[child][a][b];
                if(sub.code)put(1+a,b,z.score+base+(keep?1.:w)*sub.score,sub.code^(uint64_t(1)<<(7*a)));
            }
        }
      }
    }
    next=curr;
 }
 const auto& opts=next[floor>0?states:0][budget];
 int leaves=0;double best=-1;
 for(int l=1;l<=3;++l){
    if(!opts[l].code)continue;
    double val=(1+opts[l].score)/(l>1?1+cost:1.);
    if(val>best){leaves=l;best=val;}
 }
 if(!leaves)return -2;
 auto code=opts[leaves].code;int stack[7],count=0;
 for(int i=budget-1;i>=0;--i){
    int word=(code>>(7*i))&127,d=word>>4;
    stack[d]=int(x[16*d+(word&15)]);
    if(!i||int((code>>(7*(i-1)))&127)/16<=d){
       result[8*count]=d+1;std::copy(stack,stack+d+1,result+8*count+1);++count;
    }
 }
 return count==leaves?count:-3;
}

