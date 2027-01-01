// Synthetic 16 x 64 whole-center replay only. The caller validates each
// multinomial. All counts in a single resampled column fit in 0..1024.
#include <algorithm>
#include <cstdint>
#include <limits>
using u8=std::uint8_t;
using i64=std::int64_t;
constexpr int N=16, T=1024, P=294, A=144;
constexpr int B=64;

// Counts / rank histograms are the exact sufficient statistics of the
// stream's order statistics. Scratch is independent of number of draws.
extern "C" int accumulate(int rows, const u8 *wt, const u8 *events,
                          const u8 *order, i64 *ph, i64 *ah) {
    if (rows < B || rows % B) return 1;
    for (int i=0; i<P; i++) {
        int active[N], count=0;
        auto v=events+i*N;
        for(int c=0;c<N;c++) if (v[c]) active[count++]=c;
        auto hist=ph+i*(T+1);
        if(!count) { hist[0]+=rows; continue; }
        for (int r=0;r<rows;r+=B) {
            std::uint16_t y[B]={};
            for(int k=0;k<count;k++) {
                int c=active[k];
                const auto w=wt+rows*c+r;
                for (int j=0;j<B;j++) y[j]+=w[j]*v[c];
            }
            for (int j=0;j<B;j++) hist[y[j]]++;
        }
    }
    for (int i=0;i<A;i++) {
        auto ss=order+i*T;
        auto lower=ah+i*2*T;
        auto upper=lower+T;
        for (int r=0;r<rows;r+=B) {
            u8 total[B]={}, a[B]={}, b[B]={};
            int k=0;
            // Ascending ranks 1014, 1023 of 1024 correspond exactly to
            // the first descending cumulatives greater than 10 and 1.
            for (;k<64;k++) {
                auto w=wt+ss[k]*rows+r;
                for(int j=0;j<B;j++) {
                    unsigned t=total[j]+w[j];
                    total[j]=std::min(t, 11u);
                    a[j]+=t<=10;
                    b[j]+=t<=1;
                }
                if ((k&7)==7) {
                    unsigned minv=11;
                    for(int j=0;j<B;j++) minv=std::min(minv,(unsigned)total[j]);
                    if(minv==11) break;
                }
            }
            for(int j=0;j<B;j++) {
                int x=a[j], y=b[j];
                // A vanishingly rare long zero prefix may reach any index.
                // Do not truncate the reference distribution at position 64.
                if(x==64) {
                    int t=total[j];
                    for(int h=64;h<T && t<=10;h++) {
                        t+=wt[ss[h]*rows+r+j];
                        x+=t<=10;
                        y+=t<=1;
                    }
                }
                if (x>=T || y>=T) return 2;
                lower[T-1-x]++;
                upper[T-1-y]++;
            }
        }
    }
    return 0;
}
