/* Compensated dot with an error envelope for a specified binary64 input. */
#include <float.h>
#include <math.h>
#include <stddef.h>

static double up(double value)
{
    return nextafter(value, INFINITY);
}

static double gamma_n(size_t count)
{
    const double t = count * (DBL_EPSILON * 0.5);
    return up(t / (1.0 - t));
}

static double two_sum_tail(double a, double b, double rounded)
{
    const double b_virtual = rounded - a;
    return (a - (rounded - b_virtual)) + (b - b_virtual);
}

static void dot_eft(const double *a, const double *b, size_t n, double offset,
                    double *value, double *error)
{
    double head = offset;
    double tail = 0.0;
    double tail_abs = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const double product = a[k] * b[k];
        const double product_tail = fma(a[k], b[k], -product);
        const double next_head = head + product;
        const double sum_tail = two_sum_tail(head, product, next_head);
        head = next_head;
        tail += product_tail + sum_tail;
        tail_abs += fabs(product_tail) + fabs(sum_tail);
    }
    *value = head + tail;
    const double tiny = nextafter(0.0, 1.0);
    const double accumulation_gamma = gamma_n(2 * n + 4);
    const double tail_bound = up(tail_abs / (1.0 - accumulation_gamma));
    *error = up(up(accumulation_gamma * tail_bound) + up(gamma_n(2) * fabs(*value))
                + (8 * n + 16) * tiny);
}

/* Both matrices have an explicitly indexed contiguous inner dimension. */
void tdcii_compensated_product(const double *left, size_t rows,
                               const double *right, size_t columns, size_t inner,
                               const double *offset, double *answer, double *radius)
{
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < columns; ++col) {
            const size_t index = row * columns + col;
            dot_eft(left + row * inner, right + col * inner, inner,
                    offset == NULL ? 0.0 : offset[index],
                    answer + index, radius + index);
        }
    }
}
