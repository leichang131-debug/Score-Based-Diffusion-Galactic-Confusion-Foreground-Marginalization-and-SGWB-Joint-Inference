/* Error-free transforms for directional fourth-order contraction witnesses. */
#include <float.h>
#include <math.h>
#include <stddef.h>

static double twosum(double a, double b, double *tail) {
    double s = a + b;
    double v = s - a;
    *tail = (a - (s - v)) + (b - v);
    return s;
}

/* The scale is an exact decoded binary64. Keep input and arithmetic
   intervals separate through two-limb division. */
void tdcii_direction_divide(size_t n, const double *hi, const double *lo,
                            const double *radius, const double *scale,
                            double *out_hi, double *out_lo,
                            double *arith, double *map) {
    const double tiny = 0x0.0000000000001p-1022;
    for (size_t i = 0; i < n; ++i) {
        double q = hi[i] / scale[i];
        double r = fma(-q, scale[i], hi[i]);
        double sum = r + lo[i];
        double tail = sum / scale[i];
        out_hi[i] = q;
        out_lo[i] = tail;
        double e = 16.0 * DBL_EPSILON * (fabs(r) + fabs(lo[i])) + 16.0 * tiny;
        arith[i] = nextafter(nextafter(e / scale[i], INFINITY) + 8.0 * tiny, INFINITY);
        map[i] = nextafter(radius[i] / scale[i], INFINITY);
    }
}

/* Dot of exact input v with exact hi+lo, with compensated summation.
   arad and mrad propagate already enrolled input radii separately. */
void tdcii_direction_dot(size_t nr, size_t nk, size_t nd,
                         const double *v, const double *hi, const double *lo,
                         const double *ra, const double *rm,
                         double *value, double *arith, double *map) {
    const double tiny = 0x0.0000000000001p-1022;
    const double u = DBL_EPSILON * 0.5;
    const double gamma = ((4.0 * nk + 16.0) * u) / (1.0 - (4.0 * nk + 16.0) * u);
    for (size_t i = 0; i < nr; ++i) {
        const double *row = v + i * nk;
        for (size_t p = 0; p < nd; ++p) {
            const double *h = hi + p * nk;
            const double *l = lo + p * nk;
            const double *ar = ra + p * nk;
            const double *mr = rm + p * nk;
            double head = 0.0, tail = 0.0, residual_sum = 0.0, ap = 0.0, mp = 0.0;
            for (size_t k = 0; k < nk; ++k) {
                double z = row[k];
                double product = z * h[k], e;
                double rp = fma(z, h[k], -product);
                double lp = z * l[k];
                head = twosum(head, product, &e);
                tail += e;
                tail += rp;
                tail += lp;
                residual_sum += fabs(e) + fabs(rp) + fabs(lp);
                ap += fabs(z) * ar[k];
                mp += fabs(z) * mr[k];
            }
            double dropped;
            double midpoint = twosum(head, tail, &dropped);
            double pad = (64.0 * nk + 64.0) * tiny;
            const size_t n = i * nd + p;
            value[n] = midpoint;
            arith[n] = nextafter((gamma * residual_sum + ap + fabs(dropped) + pad)
                                  / (1.0 - 2.0 * gamma), INFINITY);
            map[n] = nextafter((mp + pad) / (1.0 - gamma), INFINITY);
        }
    }
}
