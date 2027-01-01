// Independent endpoint certificate. Each test consists of a 16-vector
// of integer counts and an upper limit. Count rows of W with Wc <= limit.
// Caller validates sizes, counts and thresholds before this function.
#include <cstdint>
#include <algorithm>
using u8=std::uint8_t;
using i64=std::int64_t;
extern "C" void verify(int rows, int tests, const u8* wt, const u8* profiles,
                       const std::int16_t* limits, i64* output) {
    constexpr int B=128;
    for(int j=0; j<tests; j++){
        auto v=profiles+16*j;
        int lim=limits[j];
        if (*std::min_element(v,v+16)*16 > lim) continue;
        if (*std::max_element(v,v+16)*16 <= lim){output[j]+=rows;continue;}
        int matched=0;
        int idx[16], k=0;
        for(int i=0;i<16;i++) if(v[i]) idx[k++]=i;
        for(int b=0;b<rows;b+=B){
            std::int16_t value[B]={};
            for(int t=0;t<k;t++){
                auto source=wt+idx[t]*rows+b;
                const int scale=v[idx[t]];
                for(int i=0;i<B;i++) value[i]+=source[i]*scale;
            }
            for(int i=0;i<B;i++) matched+=int(value[i]<=lim);
        }
        output[j]+=matched;
    }
}
