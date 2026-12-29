// Exact position-only tree optimization. Each node stores its rank and depth.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
struct Cell {double score; uint64_t code;};
extern "C" int tree(const float* rows,const int* stop,int nstop,int budget,int cap,
                    double gamma,int clip,double cost,int* out){
 if(budget<1||budget>7||cap<1||cap>4)return -1;
 using Table=Cell[8][5];
 Table next{},curr{};
 for(int d=budget-1;d>=0;--d){
   const float *row=rows+d*32;
   int rank[8],k=0,normal=0,eos=0;
   bool terminal[8];
   for(int r=0;r<16 && normal<cap;r++){
     bool end=std::find(stop,stop+nstop,int(row[r]))!=stop+nstop;
     if(end && eos>=cap)continue;
     if(end)++eos;else ++normal;
     rank[k]=r;terminal[k++]=end;
   }
   std::memset(curr,0,sizeof curr);
   curr[0][0].code=1;
   const int limit=budget-d;
   for(int z=0;z<k;z++){
     int r=rank[z];
     double w=row[16+r]*(d?gamma:1.);
     if(clip)w=std::min(w,1.);
     for(int n=limit-1;n>=0;n--)for(int l=0;l<=std::min(n,cap-1);l++){
       Cell x=curr[n][l];if(!x.code)continue;
       auto put=[&](int a,int b,double score,uint64_t subtree){
         Cell& y=curr[n+a][l+b];
         if(!y.code || score>y.score){
           y.score=score;
           y.code=(x.code<<(7*a)) | (uint64_t(16*d+r)<<(7*(a-1))) | subtree;
         }
       };
       put(1,1,x.score+w,0);
       if(terminal[z])continue;
       for(int a=1;a+n<limit;a++)for(int b=1;b<=std::min(a,cap-l);b++){
         Cell sub=next[a][b];if(!sub.code)continue;
         put(1+a,b,x.score+w*(1+sub.score),sub.code^((uint64_t)1<<(7*a)));
       }
     }
   }
   std::memcpy(next,curr,sizeof curr);
 }
 int leaves=0;double value=-1;
 for(int l=1;l<=cap;l++){
   auto x=next[budget][l];if(!x.code)continue;
   double v=(1+x.score)/(l>1?1+cost:1.);
   if(v>value){leaves=l;value=v;}
 }
 if(!leaves)return -2;
 auto code=next[budget][leaves].code;
 int path[7],count=0;
 for(int i=budget-1;i>=0;i--){
   int word=(code>>(7*i))&127,d=word>>4;
   path[d]=int(rows[32*d+(word&15)]);
   if(i==0 || int((code>>(7*(i-1)))&127)/16<=d){
      out[8*count]=d+1;std::copy(path,path+d+1,out+8*count+1);++count;
   }
 }
 return count==leaves?count:-3;
}

