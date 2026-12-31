"""Small deterministic algebra checks, not long-window timing or physical validation."""
import json
import math
import numpy as np


def remainder(order, rho):
    first = 1.0
    for k in range(order + 1):
        first *= (k + 3.5) * rho / (k + 1)
    ratio = rho*(order+4.5)/(order+2)
    if ratio >= 1:
        raise ValueError("geometric bound cannot be used")
    return (1 + rho)**3.5 * first / (1-ratio)


def main():
    # No random stream. Commuting and noncommuting examples use direct logdet references.
    examples = []
    for n in (6,24,60):
        x = np.arange(n * n,dtype=float).reshape(n,n)
        v = np.sin(x*.531+.5)
        m = np.eye(n)+v @ v.T/n
        l = np.linalg.cholesky(m)
        y = np.cos(np.arange(n)*.29)
        z = np.linalg.solve(l, y)
        for radius in (.002,.08,.4):
            h = np.cos(x*.41+.3)
            h = h + h.T
            h *= radius/np.linalg.norm(h,2)
            c = m + l @ h @ l.T
            if np.linalg.eigvalsh(c)[0] <= 0:
                raise ValueError("nonpositive test matrix")
            ld = np.linalg.slogdet(c)[1] - np.linalg.slogdet(m)[1]
            quad = y @ np.linalg.solve(c,y) - z @ z
            one = np.trace(h) - z@h@z
            error = abs(.5*(ld+quad-one))
            envelope = .5*(np.sum(h*h)/2+np.sum((h@z)**2))/(1-radius)
            if not (error <= envelope):
                raise ValueError("first-order remainder bound")
            examples.append(dict(n=n,eta=radius,absolute_residual=float(error),analytic_radius=float(envelope)))
    h0, r0, m = .5,.15,10
    # Relative spectral shape errors on a dimensionless grid, before operator projection.
    x = np.linspace(-h0,h0,1001)
    ast = sum(x**i/math.factorial(i) for i in range(m+1))
    ast_error = float(np.max(np.abs(ast/np.exp(x)-1)))
    ast_bound = math.exp(2*h0)*h0**(m+1)/math.factorial(m+1)
    u = np.linspace(-r0,r0,1001)
    term = np.ones_like(u)
    approx = term.copy()
    for k in range(m):
        term *= -u * (k + 3.5)/(k+1)
        approx += term
    sw_error = float(np.max(np.abs(approx*(1+u)**3.5-1)))
    sw_bound = remainder(m,r0)
    if not (ast_error<ast_bound and sw_error<sw_bound):
        raise ValueError("spectral truncation")
    try:
        remainder(1,.99)
    except ValueError:
        pass
    else:
        raise ValueError("invalid tail not rejected")
    # Check the frequency ratio in physical coordinates, separately from series accuracy.
    f = np.geomspace(1e-6,.1,257)
    s = f/10**(-2.7)
    for nu in (-2.72,-2.7,-2.68):
        a = 10**(-2.7-nu)
        shape = lambda x: x**3 * (7/(4+3*x*x))**3.5
        exact = shape(f/(10**nu))/shape(s)
        pred = a**3*(1+3*s*s*(a*a-1)/(4+3*s*s))**(-3.5)
        if not np.allclose(exact,pred,rtol=1e-13,atol=0):
            raise ValueError("sound-wave shape ratio")
    return dict(scope="Deterministic formula checks. No physical model, acceleration or production approval.",
                gaussian_tests=examples, order=m, points=1001, x_max=h0, rho=r0,
                ast_peak=ast_error, ast_real_arithmetic_bound=ast_bound,sw_peak=sw_error,
                sw_real_arithmetic_bound=sw_bound, bad_ratio_rejected=True,
                exact_frequency_ratio_values=3*len(f))

if __name__ == "__main__":
    print(json.dumps(main(),indent=2,sort_keys=True,allow_nan=False))
