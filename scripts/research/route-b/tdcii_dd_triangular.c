/* Two binary64 limbs for a triangular solve and independent residual enclosure. */
#include <float.h>
#include <math.h>
#include <stddef.h>

static inline double up(double a) {
    return nextafter(a, INFINITY);
}

static inline double two_sum(double a, double b, double *tail) {
    double s = a + b;
    double k = s - a;
    *tail = (a - (s - k)) + (b - k);
    return s;
}

/* Add a decoded scalar and return the discarded third limb. */
static inline double add(double *hi, double *lo, double y) {
    double e, u;
    double s = two_sum(*hi, y, &e);
    double t = two_sum(*lo, e, &u);
    *hi = two_sum(s, t, lo);
    return u;
}

static inline void product_mid(double a, double b, double *hi, double *lo) {
    double m = a*b;
    (void)add(hi, lo, m);
    (void)add(hi, lo, fma(a, b, -m));
}

static inline void product_bounded(double a, double b, double *hi,
                                   double *lo, double *radius) {
    /* Product tails can round in the subnormal range. */
    double m = a*b;
    double u = add(hi, lo, m);
    double v = add(hi, lo, fma(a, b, -m));
    *radius = up(up(*radius + fabs(u)) + up(fabs(v) + DBL_TRUE_MIN));
}

int tdcii_dd_triangular_upper(size_t n, size_t directions,
                              const double *upper, const double *upper_lo,
                              const double *rhs, double *value, double *tail) {
    for (size_t a = 0; a < directions; ++a) {
        const double *t = rhs + a*n;
        double *x = value + a*n, *xl = tail + a*n;
        for (size_t i = n; i-- > 0;) {
            const double *row = upper + i*n, *low = upper_lo + i*n;
            double h = t[i], l = 0.;
            for (size_t j = i+1; j < n; ++j) {
                product_mid(-row[j], x[j], &h, &l);
                product_mid(-row[j], xl[j], &h, &l);
                if (low[j] != 0.) {
                    product_mid(-low[j], x[j], &h, &l);
                    product_mid(-low[j], xl[j], &h, &l);
                }
            }
            if (!(isfinite(row[i]) && isfinite(low[i]) && row[i] > fabs(low[i]))) {
                return 1;
            }
            double q = h/row[i];
            double correction = ((fma(-q, row[i], h)+l)-q*low[i])/row[i];
            x[i] = two_sum(q, correction, xl+i);
            if (!isfinite(x[i]) || !isfinite(xl[i])) return 2;
        }
    }
    return 0;
}

/* Complete residual r = p - (upper+upper_lo)*(value+tail). */
int tdcii_dd_triangular_residual(size_t n, size_t directions,
                                 const double *upper, const double *upper_lo,
                                 const double *rhs, const double *value,
                                 const double *tail, double *residual_hi,
                                 double *residual_lo, double *residual_rad) {
    for (size_t a = 0; a < directions; ++a) {
        const double *t = rhs + a*n, *x = value + a*n, *xl = tail + a*n;
        double *hi = residual_hi + a*n, *lo = residual_lo + a*n;
        double *rad = residual_rad + a*n;
        for (size_t i = 0; i < n; ++i) {
            const double *row = upper + i*n, *low = upper_lo + i*n;
            double h = t[i], l = 0., e = 0.;
            for (size_t j = i; j < n; ++j) {
                product_bounded(-row[j], x[j], &h, &l, &e);
                if (xl[j] != 0.) product_bounded(-row[j], xl[j], &h, &l, &e);
                if (low[j] != 0.) {
                    product_bounded(-low[j], x[j], &h, &l, &e);
                    if (xl[j] != 0.) product_bounded(-low[j], xl[j], &h, &l, &e);
                }
            }
            if (!isfinite(h) || !isfinite(l) || !isfinite(e)) return 2;
            hi[i] = h;
            lo[i] = l;
            rad[i] = e;
        }
    }
    return 0;
}

int tdcii_triangular_ieee_binary64(void) {
    return FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024
        && nextafter(0., 1.) > 0. && nextafter(0., 1.)+nextafter(0., 1.) > nextafter(0., 1.);
}
