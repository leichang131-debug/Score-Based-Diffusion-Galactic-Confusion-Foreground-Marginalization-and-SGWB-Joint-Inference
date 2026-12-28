/* Frozen double-double finite-window fitting and projection on selected bins. */
#include <stddef.h>
#include "tdcii_dd.h"

enum { channels = 3, modes = 2 };
static const int basis[3][3] = {{1,-1,0},{1,1,-2},{1,1,1}};

static ddc read_complex(const double *x) {
    return (ddc){{x[0],x[1]},{x[2],x[3]}};
}

/* The finite-window offsets are strictly inside one unaliased period.
 * S_N(t)=sin(pi*t)exp(i*pi*t) [cot(pi*t/N)-i].
 * Its numerator is invariant under integer shifts (both factors change sign).
 * The series below is evaluated in a small-angle domain and rounded only
 * after the complex fit, window projection and real XYZ packing. */
static ddc numerator(dd x) {
    dd r=dd_sub(x,dd_from(nearbyint(x.hi)));
    dd sn,cs;
    dd_sincos(dd_mul(dd_pi,r),&sn,&cs);
    return (ddc){dd_mul(sn,cs),dd_mul(sn,sn)};
}

static dd small_cot(dd x) {
    dd z=dd_mul(x,x);
    dd s=dd_sin_coeffs[8],c=dd_cos_coeffs[8];
    for(int i=7;i>=0;--i) {
        s=dd_add(dd_mul(s,z),dd_sin_coeffs[i]);
        c=dd_add(dd_mul(c,z),dd_cos_coeffs[i]);
    }
    return dd_div(c,dd_mul(s,x));
}

static ddc finite_from_numerator(dd x, ddc u, int length) {
    if(x.hi==0. && x.lo==0.) return ddc_from(length,0.);
    if(u.re.hi==0. && u.re.lo==0. && u.im.hi==0. && u.im.lo==0.)
        return ddc_from(0.,0.);
    dd angle=dd_div(dd_mul(dd_pi,x),dd_from(length));
    dd cot=small_cot(angle);
    return ddc_mul(u,(ddc){cot,dd_from(-1.)});
}

static ddc windowed(dd x, const ddc *u, dd shift, int length) {
    ddc base=finite_from_numerator(x,u[0],length);
    ddc side1=finite_from_numerator(dd_add(x,shift),u[1],length);
    ddc side2=finite_from_numerator(dd_sub(x,shift),u[2],length);
    return ddc_scale(ddc_sub(ddc_scale(base,dd_from(2.)),ddc_add(side1,side2)),dd_from(.25));
}

/* nodes: [variant,source,sample,XYZ,hi/lo complex]; output
 * [variant,source,cos/sin,bin,ReXYZ/-ImXYZ]. */
int tdcii_stable_project(const double *nodes, const double *operator,
                         const double *f, const int *bins, const int *harmonics,
                         int variants, int rows, int ns, int nh, int nf, int nb,
                         double dt, double *output) {
    if(!nodes || !operator || !f || !bins || !harmonics || !output ||
       variants<1 || rows<1 || ns!=16 || nh!=7 || nb<1 || nf<2 || !isfinite(dt)) return 1;
    dd shift=dd_div(dd_from(nf),dd_from(nf-1));
    ddc windows[nb];
    for(int j=0;j<nb;++j) {
        dd x=dd_from(-bins[j]);
        ddc u[3]={numerator(x),numerator(dd_add(x,shift)),numerator(dd_sub(x,shift))};
        windows[j]=windowed(x,u,shift,nf);
    }
    for(int row=0;row<rows;++row) {
        ddc fitted[variants][channels][nh];
        ddc num[nh][3],mean[nh];
        dd frequencies[nh];
        dd source_bin=dd_mul_double(dd_from(f[row]),dt*nf);
        for(int h=0;h<nh;++h) {
            dd x=dd_add(source_bin,dd_from(.5*harmonics[h]));
            frequencies[h]=x;
            num[h][0]=numerator(x);
            num[h][1]=numerator(dd_add(x,shift));
            num[h][2]=numerator(dd_sub(x,shift));
            mean[h]=ddc_scale(finite_from_numerator(x,num[h][0],nf),dd_div(dd_from(1.),dd_from(nf)));
            for(int variant=0;variant<variants;++variant) {
                for(int ch=0;ch<channels;++ch) {
                    ddc acc=ddc_from(0.,0.);
                    for(int sample=0;sample<ns;++sample) {
                        size_t index=((((size_t)variant*rows+row)*ns+sample)*channels+ch)*4;
                        acc=ddc_add(acc,ddc_mul(read_complex(nodes+index),
                                                read_complex(operator+(sample*nh+h)*4)));
                    }
                    fitted[variant][ch][h]=acc;
                }
            }
        }

        for(int j=0;j<nb;++j) {
            ddc positive[nh],negative[nh];
            for(int h=0;h<nh;++h) {
                dd offset=dd_from(bins[j]);
                dd a=dd_sub(frequencies[h],offset), b=dd_add(frequencies[h],offset);
                /* polynomial remainder is negligible for |pi*offset/N| < .25 */
                if(fmax(fabs(a.hi)+2.,fabs(b.hi)+2.)*dd_pi.hi/nf>=.25) return 2;
                positive[h]=ddc_sub(windowed(a,num[h],shift,nf),ddc_mul(mean[h],windows[j]));
                negative[h]=ddc_sub(ddc_conj(windowed(b,num[h],shift,nf)),
                                    ddc_mul(ddc_conj(mean[h]),windows[j]));
            }
            for(int variant=0;variant<variants;++variant) {
                ddc waves[modes][channels];
                for(int ch=0;ch<channels;++ch) {
                    ddc pos=ddc_from(0.,0.),neg=ddc_from(0.,0.);
                    for(int h=0;h<nh;++h) {
                        ddc fit=fitted[variant][ch][h];
                        pos=ddc_add(pos,ddc_mul(positive[h],fit));
                        neg=ddc_add(neg,ddc_mul(negative[h],ddc_conj(fit)));
                    }
                    ddc diff=ddc_sub(pos,neg);
                    waves[0][ch]=ddc_add(pos,neg);
                    waves[1][ch]=(ddc){dd_neg(diff.im),diff.re};
                }
                for(int mode=0;mode<modes;++mode) {
                    size_t idx=((((size_t)variant*rows+row)*modes+mode)*nb+j)*6;
                    for(int ch=0;ch<channels;++ch) {
                        ddc z=ddc_from(0.,0.);
                        for(int raw=0;raw<channels;++raw)
                            if(basis[ch][raw])
                                z=ddc_add(z,ddc_scale(waves[mode][raw],dd_from(basis[ch][raw])));
                        output[idx+ch]=dd_to_double(z.re);
                        output[idx+ch+channels]=-dd_to_double(z.im);
                    }
                }
            }
        }
    }
    return 0;
}
