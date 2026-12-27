"""Normalized, moment-preserving grouped likelihoods in a Gaussian chart."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp


LOG_TWO_PI = math.log(2 * math.pi)
LOG_TWO = math.log(2)


def _torch_terms(x, delta, logweights, lam, alpha):
    import torch

    if alpha is not None:
        delta = delta * alpha[:,None,None]
    variance = 1.-delta.square()
    t = delta*x/variance
    h = -.5*torch.log1p(-delta.square())-.5*delta.square()*(1.+x.square())/variance
    h = h+torch.logaddexp(t,-t)-LOG_TWO
    if lam == 0.:
        return x[:,0,0]*0., torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x[:,:,0])
    terms = math.log(lam)+logweights+h.sum(dim=-1)
    result = torch.logsumexp(terms,dim=1)
    if lam < 1.:
        result = torch.logaddexp(result, torch.full_like(result,math.log1p(-lam)))
    effective_zero = ~torch.any((delta!=0.).expand_as(x),dim=(1,2))
    result = torch.where(effective_zero,torch.zeros_like(result),result)
    resp = torch.exp(terms-result[:,None])
    t_tanh = torch.tanh(t)
    dx = (delta*t_tanh-delta.square()*x)/variance
    dd = delta/variance+((1.+delta.square())*x*t_tanh-delta*(1.+x.square()))/variance.square()
    if alpha is not None:
        dd = dd * alpha[:,None,None]
    return result,resp[:,:,None]*dx,resp[:,:,None]*dd,resp


def grouped_axis_torch(x,delta,logweights,lam,alpha=None):
    """Differentiable batched log ratio and correction score in group axes.

    x is (observation, group, rank). delta and logweights may respectively
    be (group,rank)/(group,) or have an observation batch.
    """
    value,score,_,_ = _torch_terms(x,delta,logweights,lam,alpha)
    return value,score


def grouped_torch(z,U,delta,logweights,lam,alpha=None,dz=None,dU=None,dd=None,dl=None):
    """Shared batched likelihood, fixed-chart parameter tangents and white score."""
    import torch

    if U.ndim == 3:
        U = U.expand(len(z),-1,-1,-1)
    x = torch.einsum("ngrd,nd->ngr",U,z)
    result,sx,sd,resp = _torch_terms(x,delta,logweights,lam,alpha)
    white = torch.einsum("ngrd,ngr->nd",U,sx)
    terms = []
    if dz is not None:
        terms.append(torch.einsum("nd,npd->np",white,dz))
    if dU is not None:
        terms.append(torch.einsum("ngr,npgrd,nd->np",sx,dU,z))
    if dd is not None:
        terms.append(torch.einsum("ngr,npgr->np",sd,dd))
    if dl is not None:
        terms.append(torch.einsum("ng,npg->np",resp,dl))
    return result,sum(terms) if terms else None,white


@dataclass(frozen=True)
class GroupedValue:
    log_ratio: np.ndarray
    white_score_correction: np.ndarray
    parameter_log_ratio_gradient: np.ndarray | None


@dataclass(frozen=True)
class RawGroupedValue:
    logpdf: np.ndarray
    gaussian_logpdf: np.ndarray
    log_ratio: np.ndarray
    raw_data_score: np.ndarray
    parameter_logpdf_gradient: np.ndarray | None


def _real(values, shape, label):
    array = np.asarray(values)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"Expected finite real {label} with shape {shape}")
    return array.astype(np.float64, copy=False)


def ordered_orthonormalize(templates, derivatives=None, *, min_relative_rcond=1e-10):
    """Thin QR with fixed template order and positive diagonal.

    Templates are (group,dimension,rank) and the optional directional
    derivatives add a leading parameter axis. Return axes as rows.
    """
    shape = np.shape(templates)
    if len(shape) != 3 or not 0 < shape[2] <= shape[1] or not shape[0]:
        raise ValueError("Expected at least one group of ordered independent templates")
    if not np.isfinite(min_relative_rcond) or not 0 < min_relative_rcond <= 1:
        raise ValueError("Invalid QR reciprocal condition threshold")
    templates = _real(templates, shape, "templates")
    q,r = np.linalg.qr(templates, mode="reduced")
    signs = np.where(np.diagonal(r,axis1=-2,axis2=-1)>=0,1.,-1.)
    q = q*signs[:,None,:]
    r = r*signs[:,:,None]
    singular = np.linalg.svd(r,compute_uv=False)
    if np.any(singular[:,-1]<=singular[:,0]*min_relative_rcond):
        raise ValueError("Template group has inadequate rank for ordered orthonormalization")
    axes = q.transpose(0,2,1)
    if derivatives is None:
        return axes,None
    tangent = _real(derivatives,(len(derivatives),*shape),"template tangents")
    tangent_axes = np.empty((len(tangent),*axes.shape))
    for parameter,values in enumerate(tangent):
        for group,(basis,triangular,dt) in enumerate(zip(q,r,values,strict=True)):
            chart = solve_triangular(triangular.T,dt.T,lower=True,check_finite=False).T
            parallel = basis.T@chart
            lower = np.tril(parallel,k=-1)
            skew = lower-lower.T
            tangent_axes[parameter,group] = (chart+basis@(skew-parallel)).T
    return axes,tangent_axes


def _numpy_terms(x, displacement):
    square = np.square(displacement)
    variance = 1.-square
    t = displacement*x/variance
    log_cosh = np.logaddexp(t,-t)-LOG_TWO
    log_axis = -.5*np.log1p(-square)-.5*square*(1.+np.square(x))/variance+log_cosh
    tanh_t = np.tanh(t)
    score_axis = (displacement*tanh_t-square*x)/variance
    delta_axis = displacement/variance+((1.+square)*x*tanh_t-displacement*(1.+np.square(x)))/variance**2
    return log_axis,score_axis,delta_axis


class GroupedNormalization:
    """Positive Gaussian plus groups of independently active symmetric axes.

    Each group has orthonormal direction rows and the scalar axis law is the
    equal mixture N(±delta, 1-delta²). Dependence across groups is unrestricted.
    """

    def __init__(self,directions,deltas,weights,strength,*,orthogonality_tolerance=1e-10):
        shape = np.shape(directions)
        if len(shape) != 3 or not shape[0] or not 0 < shape[1] <= shape[2]:
            raise ValueError("Expected (group,rank,dimension) axes")
        groups,rank,dimension = shape
        if not np.isfinite(orthogonality_tolerance) or not 0 < orthogonality_tolerance < 1:
            raise ValueError("Invalid orthogonality tolerance")
        u = _real(directions,shape,"axis directions")
        delta = _real(deltas,(groups,rank),"displacements")
        w = _real(weights,(groups,),"mixture weights")
        if not np.all(np.abs(delta)<1.):
            raise ValueError("All component variances must be strictly positive")
        if np.any(w<0.) or not np.isclose(w.sum(),1.,atol=1e-14,rtol=0):
            raise ValueError("Group masses must be nonnegative and sum to one")
        if not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Strength must lie in [0,1]")
        if np.max(np.abs(u@u.transpose(0,2,1)-np.eye(rank))) > orthogonality_tolerance:
            raise ValueError("Directions are not orthonormal within each group")
        for name,value in (("directions",u),("deltas",delta),("weights",w)):
            array = value.copy()
            array.flags.writeable = False
            setattr(self,name,array)
        self.strength = float(strength)
        self.dimension = dimension
        self._orthogonality_tolerance = float(orthogonality_tolerance)
        self._logweights = np.full(groups,-np.inf)
        np.log(self.weights,out=self._logweights,where=self.weights>0)

    def evaluate(self,z,*,alpha=1.,d_z=None,d_directions=None,d_deltas=None,d_weights=None,d_strength=None):
        """Evaluate white observations stored as rows.

        Optional tangents use d_z[N,P,d], d_directions[P,G,r,d],
        d_deltas[P,G,r], d_weights[P,G] and d_strength[P]. VP alpha is
        fixed for the parameter-direction derivative. Weights are probabilities.
        """
        shape = np.shape(z)
        if len(shape)!=2 or not shape[0]:
            raise ValueError("Expected observation rows")
        n = shape[0]
        z = _real(z,(n,self.dimension),"white observations")
        alpha_array = np.asarray(alpha)
        if alpha_array.shape == ():
            alpha_array = np.full(n,_real(alpha,(),"VP attenuation"))
        else:
            alpha_array = _real(alpha_array,(n,),"VP attenuation")
        if np.any((alpha_array<0)|(alpha_array>1)):
            raise ValueError("VP attenuation must lie in [0,1]")
        x = np.einsum("grd,nd->ngr",self.directions,z)
        displacement = alpha_array[:,None,None]*self.deltas
        axis_log,axis_dx,axis_delta = _numpy_terms(x,displacement)
        group_log = axis_log.sum(axis=-1)
        group_weighted = self._logweights+group_log
        log_alternative = logsumexp(group_weighted,axis=1)
        if self.strength == 0.:
            value = np.zeros(n)
            resp = np.zeros_like(group_log)
        else:
            group_weighted = math.log(self.strength)+group_weighted
            value = math.log(self.strength)+log_alternative
            if self.strength<1.:
                value = np.logaddexp(math.log1p(-self.strength),value)
            value = np.where(np.any(displacement!=0.,axis=(1,2)),value,0.)
            resp = np.exp(group_weighted-value[:,None])
        white = np.einsum("ng,ngr,grd->nd",resp,axis_dx,self.directions)
        parameter = self._differentiate(
            z,alpha_array,group_log,log_alternative,axis_dx,axis_delta,resp,value,white,
            d_z,d_directions,d_deltas,d_weights,d_strength)
        if not np.isfinite(value).all() or not np.isfinite(white).all() or (
                parameter is not None and not np.isfinite(parameter).all()):
            raise ValueError("Grouped evaluation produced non-finite values")
        return GroupedValue(value,white,parameter)

    def _differentiate(self,z,alpha,group_log,log_alt,axis_dx,axis_dd,resp,value,white,
                       dz,du,dd,dw,dstrength):
        shapes = [np.shape(term) for term in (du,dd,dw,dstrength) if term is not None]
        if dz is not None:
            shapes.append(np.shape(dz)[1:])
        if not shapes:
            return None
        if not shapes[0] or not shapes[0][0] or any(not shape or shape[0]!=shapes[0][0] for shape in shapes):
            raise ValueError("Inconsistent number of parameter directions")
        p = shapes[0][0]
        n = len(z)
        result = np.zeros((n,p))
        basis = self.directions
        if dz is not None:
            dz = _real(dz,(n,p,self.dimension),"white observation tangents")
            result += np.einsum("nd,npd->np",white,dz)
        if du is not None:
            du = _real(du,(p,*basis.shape),"direction tangents")
            cross = du@basis.transpose(0,2,1)
            if np.max(np.abs(cross+cross.swapaxes(-1,-2)))>self._orthogonality_tolerance:
                raise ValueError("Directional tangents must preserve within-group orthogonality")
            result += np.einsum("ng,ngr,pgrd,nd->np",resp,axis_dx,du,z,optimize=True)
        if dd is not None:
            dd = _real(dd,(p,*self.deltas.shape),"displacement tangents")
            result += alpha[:,None]*np.einsum("ng,ngr,pgr->np",resp,axis_dd,dd)
        if dw is not None:
            dw = _real(dw,(p,len(self.weights)),"weight tangents")
            if np.max(np.abs(dw.sum(axis=1)))>1e-12:
                raise ValueError("Mixture weight tangents must sum to zero")
            active = np.any(dw!=0.,axis=0)
            if self.strength != 0. and np.any(active):
                result += np.exp(math.log(self.strength)+group_log[:,active]-value[:,None]) @ dw[:,active].T
        if dstrength is not None:
            ds = _real(dstrength,(p,),"mixture strength tangents")
            difference = np.exp(log_alt-value)-np.exp(-value)
            nearby = np.abs(log_alt)<.5
            difference[nearby] = np.expm1(log_alt[nearby])*np.exp(-value[nearby])
            result += difference[:,None]*ds
        return result

    def evaluate_raw(self,observations,lower,*,log_jacobian=0.,d_lower=None,d_log_jacobian=None,
                     d_directions=None,d_deltas=None,d_weights=None,d_strength=None):
        """Normalized raw density with fixed-observation tangents in the same chart."""
        n,d = len(observations),self.dimension
        y = _real(observations,(n,d),"raw observations")
        lower = _real(lower,(d,d),"Cholesky factor")
        jacobian = _real(log_jacobian,(),"log Jacobian")
        if not n or not np.array_equal(lower,np.tril(lower)) or not np.all(lower.diagonal()>0):
            raise ValueError("Expected a positive lower triangular factor")
        z = solve_triangular(lower,y.T,lower=True,check_finite=False).T
        dz = None
        normalizer_tangent = None
        if d_lower is not None:
            p = len(d_lower)
            dl = _real(d_lower,(p,d,d),"factor tangents")
            if not np.array_equal(dl,np.tril(dl)):
                raise ValueError("Cholesky tangents must be lower triangular")
            change = -np.einsum("pij,nj->ipn",dl,z).reshape(d,p*n)
            dz = solve_triangular(lower,change,lower=True,check_finite=False).reshape(d,p,n).transpose(2,1,0)
            normalizer_tangent = (dl.diagonal(axis1=-2,axis2=-1)/lower.diagonal()).sum(axis=-1)
        terms = self.evaluate(z,d_z=dz,d_directions=d_directions,d_deltas=d_deltas,
                              d_weights=d_weights,d_strength=d_strength)
        base = -.5*(d*LOG_TWO_PI+np.sum(z*z,axis=1))-np.log(lower.diagonal()).sum()+jacobian
        raw_score = solve_triangular(lower,(-z+terms.white_score_correction).T,trans="T",
                                     lower=True,check_finite=False).T
        derivative = terms.parameter_log_ratio_gradient
        if dz is not None:
            derivative = derivative-np.einsum("nd,npd->np",z,dz)-normalizer_tangent
        if d_log_jacobian is not None:
            p = len(d_log_jacobian)
            jac_tangent = _real(d_log_jacobian,(p,),"log Jacobian tangents")
            derivative = (np.zeros((n,p)) if derivative is None else _real(derivative,(n,p),"density tangents"))+jac_tangent
        result = base+terms.log_ratio
        if not np.isfinite(result).all() or not np.isfinite(raw_score).all() or (
                derivative is not None and not np.isfinite(derivative).all()):
            raise ValueError("Normalized Gaussian evaluation produced non-finite values")
        return RawGroupedValue(result,base,terms.log_ratio,raw_score,derivative)

    def fourth_atoms(self):
        """Return axes and signed weights for the exact full fourth cumulant."""
        mass = -2.*self.strength*self.weights[:,None]*self.deltas**4
        return self.directions.reshape(-1,self.dimension),mass.ravel()

    def fourth_trace(self):
        """Return negative double trace of the complete white tensor."""
        return float(-self.fourth_atoms()[1].sum())

    def fourth_iijj(self):
        """Return all K[i,i,j,j] contractions in the white chart."""
        axes,weights = self.fourth_atoms()
        squared = axes**2
        return (squared.T*weights)@squared

    def projected_cumulants(self,directions):
        """Return directional fourth and sixth cumulants in white directions."""
        vectors = _real(directions,(len(directions),self.dimension),"probe directions")
        axes,weights = self.fourth_atoms()
        projection = vectors@axes.T
        fourth = projection**4@weights
        sixth = projection**6@(-8.*weights*self.deltas.ravel()**2)
        return fourth,sixth


def fourth_inner(left_axes,left_weights,right_axes,right_weights,*,block=512):
    """Exact complete rank-one fourth tensor contraction with blocked Gram products."""
    left_shape,right_shape = np.shape(left_axes),np.shape(right_axes)
    if len(left_shape)!=2 or len(right_shape)!=2 or left_shape[1]!=right_shape[1] or not left_shape[1]:
        raise ValueError("Rank-one atoms must use a common nonempty coordinate dimension")
    left = _real(left_axes,left_shape,"left tensor atoms")
    right = _real(right_axes,right_shape,"right tensor atoms")
    lw = _real(left_weights,(len(left),),"left tensor weights")
    rw = _real(right_weights,(len(right),),"right tensor weights")
    if not isinstance(block,(int,np.integer)) or block<1:
        raise ValueError("Expected a positive Gram block size")
    result = 0.
    for start in range(0,len(left),block):
        stop = start+block
        for first in range(0,len(right),block):
            end = first+block
            gram = left[start:stop]@right[first:end].T
            result += float(lw[start:stop]@(gram**4)@rw[first:end])
    return result
