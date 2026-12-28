/* Error-free binary64 accumulators for frozen, finite covariance inputs. */
#include <float.h>
#include <math.h>
#include <stddef.h>

static double outward(double x) {
    return nextafter(x, INFINITY);
}

static double two_sum(double a, double b, double *e) {
    double s = a + b;
    double bv = s - a;
    double av = s - bv;
    *e = (a - av) + (b - bv);
    return s;
}

static void insert(double *hi, double *lo, double *rad, double x) {
    double a, b;
    double s = two_sum(*hi, x, &a);
    double t = two_sum(*lo, a, &b);
    *hi = two_sum(s, t, lo);
    *rad = outward(*rad + fabs(b));
}

void tdcii_cov_dense_add(size_t n, double *hi, double *lo, double *rad,
                         const double *new_hi, const double *new_lo,
                         const double *new_rad, double weight) {
    const double tiny = nextafter(0.0, 1.0);
    for (size_t i = 0; i < n; i++) {
        double a = weight * new_hi[i];
        double b = weight * new_lo[i];
        insert(hi+i, lo+i, rad+i, a);
        insert(hi+i, lo+i, rad+i, fma(weight, new_hi[i], -a));
        insert(hi+i, lo+i, rad+i, b);
        insert(hi+i, lo+i, rad+i, fma(weight, new_lo[i], -b));
        double r = outward(fabs(weight) * new_rad[i]) + 8 * tiny;
        rad[i] = outward(rad[i] + r);
    }
}

void tdcii_cov_insert_banded(size_t n, size_t d, const int *cols,
                             double *hi, double *lo, double *rad,
                             const double *new_hi, const double *new_lo,
                             const double *new_rad) {
    for (size_t i = 0; i < d; i++) {
        for (size_t j = 0; j < d; j++) {
            size_t k = i * d + j;
            size_t target = (size_t)cols[i] * n + (size_t)cols[j];
            insert(hi + target, lo + target, rad + target, .5 * new_hi[k]);
            insert(hi + target, lo + target, rad + target, .5 * new_lo[k]);
            rad[target] = outward(rad[target] + outward(.5 * new_rad[k]));
        }
    }
}

static void divide(double *hi, double *lo, double *radius, double denom) {
    const double u = DBL_EPSILON * .5;
    const double tiny = nextafter(0.0, 1.0);
    double q = *hi / denom;
    double a = fma(-q, denom, *hi);
    double t = (a + *lo) / denom;
    double local = outward(outward((fabs(a) + fabs(*lo)) / denom) * (8 * u));
    *radius = outward(outward(*radius / denom) + local + 16 * tiny);
    *hi = two_sum(q, t, lo);
}

void tdcii_cov_scaled_residual(size_t n, double *ans, double *err,
                               const double *scales, const double *cov_hi,
                               const double *cov_lo, const double *cov_rad,
                               const double *fac_hi, const double *fac_lo,
                               const double *fac_rad) {
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            size_t k = i * n + j;
            double h = cov_hi[k], l = cov_lo[k], r = cov_rad[k];
            divide(&h, &l, &r, scales[i]);
            divide(&h, &l, &r, scales[j]);
            insert(&h, &l, &r, -fac_hi[k]);
            insert(&h, &l, &r, -fac_lo[k]);
            ans[k] = h + l;
            double loss = (h - ans[k]) + l;
            err[k] = outward(outward(r + fac_rad[k]) + fabs(loss));
        }
    }
}
