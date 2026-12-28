/* Double-double helpers for frozen native response and Fourier projection.
 * Build without fast-math or implicit FMA contraction: only dd_mul explicitly
 * contracts its leading product. These helpers assume finite normal working
 * values and round-to-nearest; they are not general interval arithmetic.
 */
#ifndef TDCII_DD_H
#define TDCII_DD_H

#include <math.h>

typedef struct { double hi, lo; } dd;
typedef struct { dd re, im; } ddc;

static const dd dd_pi = {3.141592653589793116, 1.224646799147353207e-16};

static inline dd dd_from(double a) { return (dd){a, 0.}; }
static inline dd dd_neg(dd a) { return (dd){-a.hi, -a.lo}; }

static inline dd dd_normalize(double a, double b) {
    double s = a + b;
    double v = s - a;
    return (dd){s, (a-(s-v))+(b-v)};
}

static inline dd dd_add(dd a, dd b) {
    dd s = dd_normalize(a.hi, b.hi);
    dd t = dd_normalize(a.lo, b.lo);
    dd u = dd_normalize(s.lo, t.hi);
    dd v = dd_normalize(s.hi, u.hi);
    return dd_normalize(v.hi, (v.lo+u.lo)+t.lo);
}

static inline dd dd_sub(dd a, dd b) { return dd_add(a, dd_neg(b)); }

static inline dd dd_mul(dd a, dd b) {
    double p = a.hi * b.hi;
    double e = fma(a.hi, b.hi, -p);
    return dd_normalize(p, (e + a.hi*b.lo) + a.lo*b.hi);
}

static inline dd dd_mul_double(dd a, double b) {
    double p = a.hi*b;
    return dd_normalize(p, fma(a.hi,b,-p) + a.lo*b);
}

static inline dd dd_div(dd a, dd b) {
    double q = a.hi/b.hi;
    dd remainder = dd_sub(a, dd_mul_double(b, q));
    return dd_normalize(q, (remainder.hi+remainder.lo)/b.hi);
}

static inline double dd_to_double(dd a) { return a.hi + a.lo; }

static const dd dd_sin_coeffs[] = {
    {0x1.0000000000000p+0, 0x0.0p+0},
    {-0x1.5555555555555p-3, -0x1.5555555555555p-57},
    {0x1.1111111111111p-7, 0x1.1111111111111p-63},
    {-0x1.a01a01a01a01ap-13, -0x1.a01a01a01a01ap-73},
    {0x1.71de3a556c734p-19, -0x1.c154f8ddc6c00p-73},
    {-0x1.ae64567f544e4p-26, 0x1.c062e06d1f209p-80},
    {0x1.6124613a86d09p-33, 0x1.f28e0cc748ebep-87},
    {-0x1.ae7f3e733b81fp-41, -0x1.1d8656b0ee8cbp-97},
    {0x1.952c77030ad4ap-49, 0x1.ac981465ddc6cp-103},
    {-0x1.2f49b46814157p-57, -0x1.2650f61dbdcb4p-112},
    {0x1.71b8ef6dcf572p-66, -0x1.d043ae40c4647p-120},
    {-0x1.761b41316381ap-75, 0x1.3423c7d91404fp-130},
    {0x1.3f3ccdd165fa9p-84, -0x1.58ddadf344487p-139},
    {-0x1.d1ab1c2dccea3p-94, -0x1.054d0c78aea14p-149},
    {0x1.259f98b4358adp-103, 0x1.eaf8c39dd9bc5p-157}
};
static const dd dd_cos_coeffs[] = {
    {0x1.0000000000000p+0, 0x0.0p+0},
    {-0x1.0000000000000p-1, 0x0.0p+0},
    {0x1.5555555555555p-5, 0x1.5555555555555p-59},
    {-0x1.6c16c16c16c17p-10, 0x1.f49f49f49f49fp-65},
    {0x1.a01a01a01a01ap-16, 0x1.a01a01a01a01ap-76},
    {-0x1.27e4fb7789f5cp-22, -0x1.cbbc05b4fa99ap-76},
    {0x1.1eed8eff8d898p-29, -0x1.2aec959e14c06p-83},
    {-0x1.93974a8c07c9dp-37, -0x1.05d6f8a2efd1fp-92},
    {0x1.ae7f3e733b81fp-45, 0x1.1d8656b0ee8cbp-101},
    {-0x1.6827863b97d97p-53, -0x1.eec01221a8b0bp-107},
    {0x1.e542ba4020225p-62, 0x1.ea72b4afe3c2fp-120},
    {-0x1.0ce396db7f853p-70, 0x1.aebcdbd20331cp-124},
    {0x1.f2cf01972f578p-80, -0x1.9ada5fcc1ab14p-135},
    {-0x1.88e85fc6a4e5ap-89, 0x1.71c37ebd16540p-143},
    {0x1.0a18a2635085dp-98, 0x1.b9e2e28e1aa54p-153}
};

static inline void dd_sincos(dd phase, dd *s, dd *c) {
    dd halfpi = dd_mul_double(dd_pi, .5);
    long quadrant = lround(phase.hi/halfpi.hi);
    dd x = dd_sub(phase, dd_mul_double(halfpi, (double)quadrant));
    dd z = dd_mul(x, x);
    dd sinp = dd_sin_coeffs[14], cosp = dd_cos_coeffs[14];
    for (int i=13; i>=0; --i) {
        sinp = dd_add(dd_mul(sinp,z),dd_sin_coeffs[i]);
        cosp = dd_add(dd_mul(cosp,z),dd_cos_coeffs[i]);
    }
    dd sinx=dd_mul(x,sinp), cosx=cosp;
    switch ((unsigned long)quadrant & 3) {
        case 0: *s=sinx; *c=cosx; break;
        case 1: *s=cosx; *c=dd_neg(sinx); break;
        case 2: *s=dd_neg(sinx); *c=dd_neg(cosx); break;
        default: *s=dd_neg(cosx); *c=sinx; break;
    }
}

static inline ddc ddc_from(double re, double im) {
    return (ddc){dd_from(re),dd_from(im)};
}
static inline ddc ddc_add(ddc a, ddc b) {
    return (ddc){dd_add(a.re,b.re),dd_add(a.im,b.im)};
}
static inline ddc ddc_sub(ddc a, ddc b) {
    return (ddc){dd_sub(a.re,b.re),dd_sub(a.im,b.im)};
}
static inline ddc ddc_mul(ddc a, ddc b) {
    return (ddc){dd_sub(dd_mul(a.re,b.re),dd_mul(a.im,b.im)),
                 dd_add(dd_mul(a.re,b.im),dd_mul(a.im,b.re))};
}
static inline ddc ddc_conj(ddc a) { return (ddc){a.re,dd_neg(a.im)}; }
static inline ddc ddc_scale(ddc a, dd x) {
    return (ddc){dd_mul(a.re,x),dd_mul(a.im,x)};
}
static inline ddc ddc_exp_i(dd a) {
    ddc out;
    dd_sincos(a,&out.im,&out.re);
    return out;
}

#endif
