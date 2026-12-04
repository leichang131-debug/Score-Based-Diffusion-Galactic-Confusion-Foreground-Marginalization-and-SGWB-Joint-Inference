"""Batched fixed-mesh VP density for the P6 pilot."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .tdcii_route_b_reference import CHANNEL_BASIS


@dataclass(frozen=True)
class FlowBatch:
    """Evaluate the original moving-coordinate density on a log-spaced mesh.

    Use a denser mesh near zero, where small reference eigenvalues change on
    the shortest time scales. The caller validates it against adaptive DOP853.
    """

    target: object
    steps: int
    mesh_stretch: float = 1000.

    def __post_init__(self):
        if self.steps < 2 or self.mesh_stretch <= 0:
            raise ValueError("Invalid VP integration mesh")

    @property
    def nfe(self):
        return 4 * self.steps

    def compile(self):
        t = self.target
        log_grid = np.linspace(0, np.log1p(self.mesh_stretch), self.steps+1)
        grid = np.expm1(log_grid) / self.mesh_stretch
        left, right = grid[:-1], grid[1:]
        mesh = jnp.array(np.column_stack((left, (left+right)/2., right, right-left)))
        obs = jnp.array(t.state)
        white = jnp.array(t.white.matrix)
        mean0 = -(white @ jnp.array(t.white.center)[..., None])[..., 0]
        basis_inverse = jnp.array(np.linalg.inv(CHANNEL_BASIS))
        raw = jnp.array(t.raw_conditioned)
        bounds = jnp.array(t.ref.prior_bounds)
        precision_factor = t.ref.fft_psd_factor / 2
        beta0, beta1 = t.schedule.beta_start, t.schedule.beta_end
        weights = jnp.asarray(t.weights)
        evaluate = t.model.evaluate
        constant = t.base_jac - t.normalization - (raw.size/2)*np.log(2*np.pi)

        def coefficients(time):
            rate = time*(beta0+0.5*(beta1-beta0)*time)
            return jnp.exp(-0.5*rate), jnp.exp(-rate), -jnp.expm1(-rate)

        def density(theta):
            c = t.ref.conditioned_covariance_at(theta)
            real = jnp.concatenate((
                jnp.concatenate((c.real,-c.imag), axis=-1),
                jnp.concatenate((c.imag,c.real), axis=-1)), axis=-2) * precision_factor
            chol = jnp.linalg.cholesky(real)
            root = white @ basis_inverse @ chol
            vectors, singular, _ = jnp.linalg.svd(root, full_matrices=False)
            variance0 = singular**2
            vectors_t = vectors.swapaxes(-1,-2)
            mean = (vectors_t @ mean0[..., None])[..., 0]
            z0 = (vectors_t @ (obs-mean0)[..., None])[..., 0] / singular
            whitened = jax.scipy.linalg.solve_triangular(chol, raw[..., None], lower=True)[..., 0]
            base = constant - .5*jnp.sum(whitened**2) - jnp.log(jnp.diagonal(chol,axis1=-2,axis2=-1)).sum()
            network = 2.*(theta-bounds[:,0])/(bounds[:,1]-bounds[:,0])-1.

            def field(time, displacement):
                alpha, signal, noise = coefficients(time)
                root = jnp.sqrt(signal*variance0+noise)
                x = (vectors @ (alpha*mean+root*(z0+displacement))[...,None])[...,0]
                score, trace = evaluate(weights,x,time,network)
                speed = -.5*(beta0+(beta1-beta0)*time)
                velocity = (vectors_t @ score[...,None])[...,0] / root
                return speed*velocity, speed*trace

            def step(carry, nodes):
                y,tr = carry
                a,m,b,h = nodes
                k1,s1 = field(a,y)
                k2,s2 = field(m,y+.5*h*k1)
                k3,s3 = field(m,y+.5*h*k2)
                k4,s4 = field(b,y+h*k3)
                return (y+(h/6)*(k1+2*k2+2*k3+k4), tr+(h/6)*(s1+2*s2+2*s3+s4)), None

            (difference, integral), _ = jax.lax.scan(step, (jnp.zeros_like(z0),0.), mesh)
            z = z0+difference
            alpha, signal, noise = coefficients(1.)
            mu = alpha*mean
            variance = signal*variance0+noise
            delta = signal*(variance0-1.)
            terminal = .5*jnp.sum(jnp.log(variance)-delta*z*z-2*jnp.sqrt(variance)*z*mu-mu*mu)
            ratio = -.5*jnp.sum(difference*(2*z0+difference))+integral+terminal
            return base+ratio

        return jax.jit(jax.vmap(density))
