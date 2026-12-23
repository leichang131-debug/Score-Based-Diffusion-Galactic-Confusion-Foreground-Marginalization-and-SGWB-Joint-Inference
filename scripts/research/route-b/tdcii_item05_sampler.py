"""Fixed-mixture Metropolis–Hastings in prior-logit coordinates."""
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.special import expit, gammaln, logit, logsumexp

from sgwb_diffusion.data.checkpoint import atomic_npz
from tdcii_budget_data import archive, require

HISTORY = ("theta","eta","target","proposal_eta","proposal_target","log_hastings","log_uniform","branch","accepted")


class Joint:
    def __init__(self, spec):
        mixture = spec["tail_mixture"]
        self.weights = np.asarray(mixture["weights"],float)
        require(mixture["version"] == 1 and (self.weights>0).all()
                and abs(self.weights.sum()-1.) < 1e-12, "Invalid proposal weights")
        self.models = [SimpleNamespace(loc=np.asarray(x["center"]), shape=np.asarray(x["shape"]), df=x["df"])
                       for x in mixture["components"]]
        self.loc = np.stack([x.loc for x in self.models])
        self.shape = np.stack([x.shape for x in self.models])
        self.df = np.asarray([x.df for x in self.models])
        require(self.loc.shape == (len(self.weights),10) and self.shape.shape == (len(self.weights),10,10)
                and np.isfinite(self.loc).all() and np.isfinite(self.shape).all()
                and np.isfinite(self.df).all() and (self.df>2).all()
                and np.allclose(self.shape,self.shape.transpose(0,2,1),rtol=0.,atol=1e-12),
                "Malformed frozen Student-t component")
        self.root = np.linalg.cholesky(self.shape)
        self.inv = np.linalg.inv(self.shape)
        self.constant = (np.log(self.weights)+gammaln((self.df+10)/2)-gammaln(self.df/2)
                         -5*np.log(self.df*np.pi)-np.log(self.root.diagonal(axis1=1,axis2=2)).sum(axis=1))

    def logpdf(self,x):
        delta = x-self.loc
        quad = np.einsum("ki,kij,kj->k",delta,self.inv,delta)
        return float(logsumexp(self.constant-(self.df+10)*np.log1p(quad/self.df)/2))

    def draw(self,rng):
        j = rng.choice(len(self.weights),p=self.weights)
        return self.loc[j]+self.root[j] @ rng.standard_normal(10)*np.sqrt(self.df[j]/rng.chisquare(self.df[j]))


class Frequency:
    """Piecewise physical proposal transformed with the exact logit Jacobian."""

    def __init__(self, design):
        self.edges = np.asarray(design["fp_region_edges"])
        self.mass = np.asarray(design["fp_region_mass"])
        self.width = np.diff(self.edges)
        self.total = self.edges[-1]-self.edges[0]
        require(len(self.edges)==5 and (self.width>0).all() and (self.mass>0).all()
                and abs(self.mass.sum()-1.) < 1e-12, "Invalid frequency strata")

    def logpdf(self, z):
        value = self.edges[0]+self.total*expit(z)
        k = np.clip(np.searchsorted(self.edges,value,side="right")-1,0,len(self.mass)-1)
        return float(np.log(self.mass[k]*self.total/self.width[k])-np.logaddexp(0.,z)-np.logaddexp(0.,-z))

    def draw(self,point,rng):
        k=rng.choice(len(self.mass),p=self.mass)
        new=point.copy()
        new[9]=logit((rng.uniform(self.edges[k],self.edges[k+1])-self.edges[0])/self.total)
        return new,self.logpdf(point[9])-self.logpdf(new[9])


class ConditionalProposal:
    """Condition the frozen multivariate Student-t mixture on the retained axes."""

    def __init__(self, proposal, axes):
        self.axes = np.asarray(axes)
        self.fixed = np.setdiff1d(np.arange(10), axes)
        self.weights = np.log(proposal.weights)
        self.df = np.array([model.df for model in proposal.models])
        means = np.array([model.loc for model in proposal.models])
        shapes = np.array([model.shape for model in proposal.models])
        fixed_cov = shapes[:, self.fixed][:, :, self.fixed]
        cross = shapes[:, self.axes][:, :, self.fixed]
        self.fixed_inv = np.linalg.inv(fixed_cov)
        self.fixed_mean = means[:, self.fixed]
        self.block_mean = means[:, self.axes]
        self.regression = cross @ self.fixed_inv
        covariance = shapes[:, self.axes][:, :, self.axes] - self.regression @ cross.swapaxes(1, 2)
        covariance = (covariance + covariance.swapaxes(1, 2)) / 2
        self.root = np.linalg.cholesky(covariance)
        self.inverse = np.linalg.inv(covariance)
        self.block_logdet = np.linalg.slogdet(covariance)[1]
        self.fixed_logdet = np.linalg.slogdet(fixed_cov)[1]

    @staticmethod
    def log_kernel(mahalanobis, logdet, df, size):
        return (gammaln((df + size) / 2) - gammaln(df / 2)
                - (size * np.log(df * np.pi) + logdet) / 2
                - (df + size) / 2 * np.log1p(mahalanobis / df))

    def draw(self, point, rng):
        delta = point[self.fixed] - self.fixed_mean
        squared = np.einsum("ki,kij,kj->k", delta, self.fixed_inv, delta)
        logweights = self.weights + self.log_kernel(squared, self.fixed_logdet, self.df, len(self.fixed))
        logweights -= logsumexp(logweights)
        df = self.df + len(self.fixed)
        scale = (self.df + squared) / df
        location = self.block_mean + np.einsum("kij,kj->ki", self.regression, delta)
        logdet = self.block_logdet + len(self.axes) * np.log(scale)
        component = rng.choice(len(df), p=np.exp(logweights))
        new = (location[component] + self.root[component] @ rng.standard_normal(len(self.axes))
               * np.sqrt(scale[component] * df[component] / rng.chisquare(df[component])))

        def logpdf(block):
            offset = block - location
            mahalanobis = np.einsum("ki,kij,kj->k", offset, self.inverse, offset) / scale
            return logsumexp(logweights + self.log_kernel(mahalanobis, logdet, df, len(self.axes)))

        result = point.copy()
        result[self.axes] = new
        return result, logpdf(point[self.axes]) - logpdf(new)


class Moves:
    def __init__(self, spec, design):
        self.joint = Joint(spec)
        self.blocks = [ConditionalProposal(self.joint, axes) for axes in design["conditional_axes"]]
        self.fp = Frequency(design)
        self.p = np.asarray(design["branch_probabilities"],float)
        self.scale = np.asarray(design["random_walk_scale"],float)
        require(self.p.shape==(6,) and (self.p>0).all() and abs(self.p.sum()-1.)<1e-12
                and len(self.blocks)==3 and np.isfinite(self.scale).all() and (self.scale>0).all(),
                "Invalid transition schedule")

    def draw(self, point, rng):
        k = rng.choice(6,p=self.p)
        if k == 0:
            z = self.joint.draw(rng)
            return k,z,self.joint.logpdf(point)-self.joint.logpdf(z)
        if k <= 3:
            z,ratio = self.blocks[k-1].draw(point,rng)
            return k,z,ratio
        if k == 4:
            z,ratio = self.fp.draw(point,rng)
            return k,z,ratio
        return k,point+self.scale*rng.standard_normal(10),0.


def sample(target, proposal, design, seeds, steps, path, restart=None):
    """Persist RNG states with the completed transition prefix and likelihood count."""
    path = Path(path)
    require(not path.exists(), "Refusing to replace a short-chain checkpoint")
    rngs = [np.random.Generator(np.random.PCG64(seed)) for seed in seeds]
    moves = Moves(proposal,design)
    starts = np.asarray(proposal["starts"],float)
    require(starts.shape==(4,10) and target.valid(starts).all(), "Invalid dispersed starts")
    arrays = {key:np.empty((4,steps,10) if key in ("theta","eta","proposal_eta") else (4,steps),
                           dtype=np.uint8 if key=="branch" else bool if key=="accepted" else float)
              for key in HISTORY}
    start = perf_counter()
    if restart is None:
        previous = 0
        position = starts.copy()
        start_target = target.values(position)
        values = start_target.copy()
        before = 0.
    else:
        saved = archive(Path(restart))
        np.testing.assert_array_equal(saved["starts"],starts)
        previous = int(saved["next_step"])
        require(0<previous<steps, "Invalid split checkpoint")
        for rng,state in zip(rngs,json.loads(saved["rng_json"].item()),strict=True):
            rng.bit_generator.state = state
        for name in HISTORY:
            arrays[name][:,:previous] = saved[name]
        position = saved["eta"][:,-1].copy()
        values = saved["target"][:,-1].copy()
        start_target = saved["start_target"]
        target.calls = int(saved["likelihood_calls"])
        before = float(saved["wall_seconds"])
    for j in range(previous,steps):
        draws = [moves.draw(point,rng) for point,rng in zip(position,rngs,strict=True)]
        branch, candidate, ratio = zip(*draws,strict=True)
        z = np.asarray(candidate)
        objective = target.values(z)
        u = np.log([rng.random() for rng in rngs])
        take = u<np.minimum(0.,objective-values+ratio)
        position[take] = z[take]
        values[take] = objective[take]
        fields = (target.theta(position),position,values,z,objective,ratio,u,branch,take)
        for key, field in zip(HISTORY,fields,strict=True):
            arrays[key][:,j] = field
    atomic_npz(path,**arrays,starts=starts,start_target=start_target,
               rng_json=np.asarray(json.dumps([r.bit_generator.state for r in rngs],sort_keys=True)),
               next_step=np.asarray(steps), likelihood_calls=np.asarray(target.calls),
               wall_seconds=np.asarray(before+perf_counter()-start))
