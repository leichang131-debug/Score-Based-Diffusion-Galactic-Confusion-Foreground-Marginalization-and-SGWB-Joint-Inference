/* Finite-arm XYZ2 envelope evaluated with two-limb delay and spatial nodes. */
#include <stddef.h>
#include "tdcii_dd.h"

static inline dd dot3(dd x, dd y, dd z, const double *v) {
    return dd_add(dd_add(dd_mul(x, (dd){v[0],v[1]}),dd_mul(y, (dd){v[2],v[3]})),
                  dd_mul(z, (dd){v[4],v[5]}));
}

static inline dd sq(dd x) { return dd_mul(x,x); }

static inline dd phase_at(dd x, dd a, dd b, dd c) {
    return dd_mul(x,dd_add(a,dd_mul(x,dd_add(b,dd_mul(x,c)))));
}

static inline dd small_sine(dd x) {
    /* Terms through x^17 put the absolute series remainder below 1e-34
       on |x| <= 1/8. A general reduced-angle sine serves larger phases. */
    if (fabs(x.hi) > .125) {
        dd s,c;
        dd_sincos(x,&s,&c);
        return s;
    }
    dd z=sq(x);
    dd p=dd_sin_coeffs[8];
    for (int i=7; i>=0; --i) p=dd_add(dd_mul(p,z),dd_sin_coeffs[i]);
    return dd_mul(x,p);
}

/* rows [nsource,9], geometry [nterm,ntime,28], output [nsource,ntime,3,4]
   All scalars are written as adjacent high and low limbs. Geometry slots:
   directed arm, polarization arm, reception/sender delays,
   reception position/c, sender position/c. Scalar receiver/sender phases
   use the original cubic drift and all three frozen TDI channels. */
int tdcii_render_precise_spatial_dd(const double *rows, size_t nsource,
                    const double *times, size_t ntime, double start,
                    const double *geometry, const int *channels,
                    const double *signs, size_t nterm, double *output)
{
    const dd third=dd_div(dd_from(1.),dd_from(3.));
    for (size_t source=0; source<nsource; ++source) {
        const double *row=rows+9*source;
        dd amp=dd_from(row[0]), f=dd_from(row[1]), deriv=dd_from(row[2]);
        dd fddot=dd_mul(dd_div(sq(deriv),f),dd_mul_double(third,11.));
        dd si,mu,slon,clon,slat,clat,sp,cp;
        dd_sincos(dd_from(row[4]),&si,&mu);
        dd_sincos(dd_from(row[6]),&slon,&clon);
        dd_sincos(dd_from(row[7]),&slat,&clat);
        dd_sincos(dd_mul_double(dd_from(row[8]),2.),&sp,&cp);
        dd wx=dd_neg(dd_mul(clat,clon)),wy=dd_neg(dd_mul(clat,slon)),wz=dd_neg(slat);
        dd ux=slon,uy=dd_neg(clon),uz=dd_from(0.);
        dd vx=dd_neg(dd_mul(slat,clon)),vy=dd_neg(dd_mul(slat,slon)),vz=clat;
        dd plus_scale=dd_mul_double(dd_add(dd_from(1.),sq(mu)),.5);
        dd minus_mu=dd_neg(mu);
        dd c=dd_neg(dd_mul(dd_pi,dd_mul(third,fddot)));
        dd common_phase=dd_add(dd_mul_double(dd_mul(dd_pi,f),2.*start),dd_from(row[5]));
        for (size_t ti=0; ti<ntime; ++ti) {
            dd t=dd_from(times[ti]),t2=sq(t);
            dd a=dd_neg(dd_mul(dd_pi,dd_add(dd_mul_double(dd_add(f,dd_mul(deriv,t)),2.),
                                          dd_mul(fddot,t2))));
            dd b=dd_mul(dd_pi,dd_add(deriv,dd_mul(fddot,t)));
            dd drift=dd_mul(dd_pi,dd_mul(t2,dd_add(deriv,dd_mul(third,dd_mul(fddot,t)))));
            ddc common=ddc_scale(ddc_exp_i(dd_add(common_phase,drift)),dd_mul_double(amp,.5));
            ddc out[3]={ddc_from(0.,0.),ddc_from(0.,0.),ddc_from(0.,0.)};
            for (size_t k=0; k<nterm; ++k) {
                const double *g=geometry+28*(k*ntime+ti);
                int ch=channels[k];
                if (ch<0 || ch>2) return 1;
                dd un=dot3(ux,uy,uz,g+6),vn=dot3(vx,vy,vz,g+6);
                dd polplus=dd_sub(sq(un),sq(vn)),polcross=dd_mul_double(dd_mul(un,vn),2.);
                ddc antenna={
                    dd_mul(plus_scale,dd_add(dd_mul(cp,polplus),dd_mul(sp,polcross))),
                    dd_mul(minus_mu,dd_sub(dd_mul(cp,polcross),dd_mul(sp,polplus)))
                };
                dd denom=dd_sub(dd_from(1.),dot3(wx,wy,wz,g));
                if (fabs(denom.hi)<1e-12) return 2;
                dd recv=dd_add((dd){g[12],g[13]},dot3(wx,wy,wz,g+16));
                dd send=dd_add((dd){g[14],g[15]},dot3(wx,wy,wz,g+22));
                dd sum=dd_add(send,recv);
                dd quad=dd_add(sq(send),dd_add(dd_mul(send,recv),sq(recv)));
                dd halfdiff=dd_mul_double(dd_mul(dd_sub(send,recv),
                                       dd_add(a,dd_add(dd_mul(b,sum),dd_mul(c,quad)))),.5);
                dd phase_mid=dd_add(phase_at(recv,a,b,c),halfdiff);
                ddc rotor=ddc_exp_i(phase_mid);
                dd mag=dd_div(dd_mul_double(small_sine(halfdiff),2.*signs[k]),denom);
                ddc response={dd_neg(dd_mul(rotor.im,mag)),dd_mul(rotor.re,mag)};
                out[ch]=ddc_add(out[ch],ddc_mul(antenna,response));
            }
            for (size_t ch=0; ch<3; ++ch) {
                ddc z=ddc_mul(common,out[ch]);
                double *record=output+4*((source*ntime+ti)*3+ch);
                record[0]=z.re.hi;
                record[1]=z.re.lo;
                record[2]=z.im.hi;
                record[3]=z.im.lo;
            }
        }
    }
    return 0;
}
