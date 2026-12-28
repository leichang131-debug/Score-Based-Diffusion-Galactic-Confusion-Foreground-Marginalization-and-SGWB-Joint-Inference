"""Independent native triangular checks and deterministic omitted-atom bounds."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import cholesky, solve_triangular


UNIT_ROUNDOFF = np.finfo(np.float64).eps / 2
PHASES = ("cosine", "plus", "sine", "minus")


def gamma(operations):
    product = int(operations)*UNIT_ROUNDOFF
    if not 0 <= product < 1:
        raise ValueError("Floating-point operation bound exceeds its domain")
    return product/(1-product)


def upwards(value):
    return np.nextafter(value,np.inf)


def downwards(value):
    return np.nextafter(value,-np.inf)


def symmetric(matrix):
    return .5*(matrix+matrix.T)


def validate_lower(lower):
    L = np.asarray(lower,dtype=np.float64)
    if L.ndim != 2 or L.shape[0] != L.shape[1] or not L.size or not np.isfinite(L).all():
        raise ValueError("Expected finite square native factor")
    if np.any(L.diagonal() <= 0.) or not np.array_equal(L,np.tril(L)):
        raise ValueError("Expected lower triangular factor with positive diagonal")
    return L


def blocked_factor(covariance, scale, *, block_size=96):
    """Reassemble a native factor using upper panel Cholesky and delayed updates."""
    center = np.asarray(covariance,dtype=np.float64)
    scale = np.asarray(scale,dtype=np.float64)
    n = len(scale)
    if center.shape!=(n,n) or not np.isfinite(center).all() or np.any(scale<=0) or block_size<1:
        raise ValueError("Invalid independent covariance input")
    reference = symmetric(center/scale[:,None]/scale[None,:])
    lower = np.zeros_like(reference)
    for start in range(0,n,block_size):
        stop = min(start+block_size,n)
        diagonal = slice(start,stop)
        before = lower[diagonal,:start]
        trailing = reference[start:,diagonal] - lower[start:,:start] @ before.T
        # LAPACK receives upper-triangular panels, while the registered path
        # factorizes the entire lower triangle at once.
        top = cholesky(symmetric(trailing[:stop-start]),lower=False,check_finite=False).T
        lower[diagonal,diagonal] = top
        below = solve_triangular(top,trailing[stop-start:].T,lower=True,check_finite=False)
        lower[stop:,diagonal] = below.T
    return lower, reference


def forward_whiten(lower,rhs,*,block_size=64):
    """Row-panel forward substitution without constructing or applying an inverse."""
    L = np.asarray(lower,dtype=np.float64)
    raw = np.asarray(rhs,dtype=np.float64)
    if raw.ndim!=2 or L.shape!=(len(raw),len(raw)) or block_size<1:
        raise ValueError("Expected matching native factor and rhs columns")
    out = raw.copy()
    for start in range(0,len(L),block_size):
        stop = min(start+block_size,len(L))
        block = out[start:stop]
        for offset,index in enumerate(range(start,stop)):
            # The preceding panels have already been removed. The current
            # panel is deliberately solved with literal row substitutions.
            block[offset] -= L[index,start:index]@block[:offset]
            block[offset] /= L[index,index]
        out[stop:] -= L[stop:,start:stop] @ block
    return out


def norm_bound(rows):
    """Outward norm enclosure for finite exact input coordinates."""
    n = rows.shape[-1]
    measured = np.linalg.norm(rows,axis=-1)
    factor=gamma(2*n+3)
    lower=np.maximum(0.,downwards(np.maximum(0.,measured/(1+factor))))
    return lower,upwards(measured/(1-factor))


@dataclass
class ActionCertificate:
    inverse: np.ndarray
    left_residual_bound: float
    measured_left_residual_F: float
    product_roundoff_bound_F: float
    condition_proxy_F: float

    @classmethod
    def build(cls,lower,inverse):
        lower=validate_lower(lower)
        inverse=np.asarray(inverse,dtype=np.float64)
        d=len(lower)
        if inverse.shape!=(d,d) or not np.isfinite(inverse).all():
            raise ValueError("Expected finite same-chart triangular inverse matrix")
        product = inverse@lower
        product.flat[::d+1] -= 1.
        residual = norm_bound(product.ravel())[1]
        absolute_product = np.abs(inverse)@np.abs(lower)
        absolute_product_bound = norm_bound(absolute_product.ravel())[1] / (1-gamma(2*d+2))
        rounding = upwards(gamma(2*d+3)*absolute_product_bound)
        delta = upwards(residual+rounding)
        if delta>=1.:
            raise ArithmeticError(f"Unusable triangular inverse certificate residual {delta:.6g}")
        return cls(inverse,float(delta),float(residual),float(rounding),float(
            norm_bound(inverse.ravel())[1]*norm_bound(lower.ravel())[1]))

    def action(self,scaled,columns):
        columns=np.asarray(columns)
        b=np.asarray(scaled,dtype=np.float64)
        if (b.ndim!=2 or b.shape[1]!=len(columns) or columns.ndim!=1
                or len(np.unique(columns))!=len(columns) or columns.dtype.kind not in "iu"
                or np.any(columns<0) or np.any(columns>=len(self.inverse)) or not np.isfinite(b).all()):
            raise ValueError("Invalid sparse scaled source matrix")
        block = self.inverse[:,columns]
        white=b@block.T
        return white,self.error_bound(b,columns,white)

    def error_bound(self,scaled,columns,white,*,include_scaled_input_rounding=False):
        """Fence fl(S @ Â.T) relative to accepted L⁻¹, including local dot rounding.

        The input scaled columns are the exact stored float64 coordinates;
        source-generation, chart-construction, and covariance factor errors
        must be checked separately by the caller.
        """
        block=self.inverse[:,columns]
        # The positive absolute contraction is also the tighter quadratic
        # bound when large raw chart entries cancel under whitening.
        convolution=np.abs(scaled)@np.abs(block.T)
        marker=gamma(2*len(columns)+2)
        eta=upwards(marker*norm_bound(convolution)[1]/(1-marker))
        if include_scaled_input_rounding:
            eta=upwards(eta + gamma(1)*upwards(norm_bound(convolution)[1]/(1-marker)))
        white_norm=norm_bound(white)[1]
        error=upwards((eta+self.left_residual_bound*white_norm)/(1-self.left_residual_bound))
        return error

    def report(self):
        return {"left_inverse_residual_frobenius":self.measured_left_residual_F,
                "left_inverse_product_rounding_bound_frobenius":self.product_roundoff_bound_F,
                "left_inverse_operator_bound_via_frobenius":self.left_residual_bound,
                "factor_times_inverse_frobenius_condition_upper":self.condition_proxy_F,
                "rounding_model":"binary64 round to nearest, finite normal-range products and sums. Propagated against accepted native Cholesky factor."}


def phase_norm2_intervals(white_cos,white_sin,cos_error,sin_error):
    """Enclose ||L⁻¹a||² for all four analytic uniform-phase rays per source."""
    c,s=np.asarray(white_cos),np.asarray(white_sin)
    if c.shape!=s.shape or c.ndim!=2:
        raise ValueError("Expected matched cosine and sine source matrices")
    # Form the ± phase squares using exact algebra and avoid an unnecessary
    # rounded sqrt(2) phase coefficient in the represented vectors.
    rays=(c,c+s,s,c-s)
    absolute=norm_bound(np.abs(c)+np.abs(s))[1]
    summation_error=upwards(gamma(4)*absolute)
    combined=upwards(upwards(cos_error+sin_error)+summation_error)
    errors=(cos_error,combined,sin_error,combined)
    lo=[]; hi=[]
    for i,(ray,error) in enumerate(zip(rays,errors,strict=True)):
        lower,upper=norm_bound(ray)
        factor=.5 if i in (1,3) else 1.
        min_radius=np.maximum(0.,downwards(lower-error))
        max_radius=upwards(upper+error)
        lo.append(np.maximum(0.,downwards(factor*downwards(min_radius**2))))
        hi.append(upwards(factor*upwards(max_radius**2)))
    return np.stack(lo,axis=1),np.stack(hi,axis=1)


def phase_mass_intervals(norm_lo,norm_hi):
    low=np.maximum(0.,downwards(.25*downwards(norm_lo**2)))
    high=upwards(.25*upwards(norm_hi**2))
    return low,high


def outward_sum(value,upper=True):
    a=np.asarray(value,dtype=np.float64).ravel()
    if np.any(a<0.) or not np.isfinite(a).all():
        raise ValueError("Outward accumulation is defined on finite nonnegative values")
    num=float(math.fsum(a))
    if num == 0.:
        return 0.
    guard=gamma(len(a)+1)
    return upwards(num/(1-guard)) if upper else max(0.,float(downwards(num/(1+guard))))


class OmissionCertificate:
    """Store per-atom scalar enclosed mass and exact deterministic roster order."""

    def __init__(self):
        self._blocks=[]

    def add(self,norm_lo,norm_hi):
        lo,hi=phase_mass_intervals(norm_lo,norm_hi)
        self._blocks.append((norm_hi.ravel().copy(),lo.ravel().copy(),hi.ravel().copy()))

    def finalize(self, retained, *, foreground_covariance_white_upper=None):
        n2,low,high=map(np.concatenate,zip(*self._blocks))
        retained=np.asarray(retained)
        if (retained.ndim!=1 or (retained.size and retained.dtype.kind not in "iu")
                or np.any(retained<0) or np.any(retained>=len(n2)) or len(np.unique(retained))!=len(retained)):
            raise ValueError("Invalid atom positions in the frozen source-phase roster")
        keep=np.ones(len(n2),dtype=bool)
        keep[retained.astype(int)]=False
        rho=float(n2[keep].max()) if keep.any() else 0.
        remaining=outward_sum(high[keep])
        mass_high=outward_sum(high)
        mass_low=outward_sum(low,False)
        # Generic omitted covariance bound is its trace, sum over the four
        # phase weights 1/4. A separately proved white covariance dominance
        # bound can strengthen it. We do not assume it in this function.
        eta=upwards(.25*outward_sum(n2[keep])) if keep.any() else 0.
        if foreground_covariance_white_upper is not None:
            if not np.isfinite(foreground_covariance_white_upper) or foreground_covariance_white_upper<0:
                raise ValueError("Invalid certified foreground covariance upper")
            eta=min(eta,foreground_covariance_white_upper)
        symmetric_operator=upwards(rho*eta)
        gram_norm=upwards(np.sqrt(upwards(symmetric_operator*remaining)))
        return {"atoms":len(n2),"retained_atoms":len(retained),"total_H_interval":[mass_low,mass_high],
                "omitted_H_upper":remaining,"omitted_phase_max_squared_norm_upper":rho,
                "omitted_covariance_operator_upper":eta,"omitted_flattened_tensor_operator_upper":symmetric_operator,
                "omitted_full_frobenius_upper":min(remaining,gram_norm),
                "omitted_coordinate_gram_frobenius_upper":min(remaining,gram_norm),
                "omitted_strict_upper_triangle_frobenius_upper":min(.5*remaining,gram_norm/np.sqrt(2)),
                "covariance_upper_external":foreground_covariance_white_upper is not None}


def _accelerate_blas():
    """Optional vendor triangular solve, distinct from the primary inverse GEMM."""
    import ctypes
    try:
        lib=ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        fn=lib.cblas_dtrsm
        syrk=lib.cblas_dsyrk
    except (OSError,AttributeError):
        return None,None
    fn.argtypes=[ctypes.c_int]*7+[ctypes.c_double,ctypes.c_void_p,ctypes.c_int,
                                 ctypes.c_void_p,ctypes.c_int]
    fn.restype=None
    syrk.argtypes=[ctypes.c_int]*5+[ctypes.c_double,ctypes.c_void_p,ctypes.c_int,ctypes.c_double,ctypes.c_void_p,ctypes.c_int]
    syrk.restype=None
    return fn,syrk


_ACCEL_TRSM, _ACCEL_SYRK = _accelerate_blas()


class NativeReference:
    """Validate every reference norm using independent Cholesky/TRSM and phase Gram."""

    def __init__(self,covariance,primary,*,factor_block=160,coordinates=False,action_factor="registered"):
        lower,balanced=blocked_factor(covariance,primary.scale,block_size=factor_block)
        lower=np.asfortranarray(lower)
        if action_factor not in {"registered","independent"}:
            raise ValueError("Unknown factor choice for reference action")
        self.lower=(np.asfortranarray(validate_lower(primary.lower)) if action_factor=="registered" else lower)
        self.action_factor=action_factor
        self.scale=primary.scale
        self.coordinate_upper = np.zeros(lower.shape,order="F") if coordinates else None
        self.source_count=0
        self.block_count=0
        self.nonempty_blocks=0
        self.total=0.
        self.total_alt=0.
        self.batch_formula_max_relative=0.
        self.checks={}
        self.checks["relative_native_factor_F"]=float(
            np.linalg.norm(lower-primary.lower)/np.linalg.norm(primary.lower))
        self.checks["independent_factor_closure_relative_F"]=float(
            np.linalg.norm(lower@lower.T-balanced)/np.linalg.norm(balanced))
        self.checks["primary_factor_closure_relative_F"]=float(
            np.linalg.norm(primary.lower@primary.lower.T-balanced)/np.linalg.norm(balanced))
        self.checks["native_factor_block_width"]=factor_block
        self.checks["scope"]="Native diagonal-scaled covariance, independent upper-panel blocked Cholesky for factor closure, then tail triangular solve. All source rows."
        self.checks["reference_action_factor"]=action_factor

    def whiten(self,cols,raw):
        d=len(self.lower)
        n=len(raw)
        cut=int(np.min(cols))
        b=np.zeros((d-cut,n),order="F")
        b[cols-cut]=(raw/self.scale[cols]).T
        if _ACCEL_TRSM is None:
            return solve_triangular(self.lower[cut:,cut:],b,lower=True,check_finite=False).T
        _ACCEL_TRSM(102,141,122,111,131,len(b),n,1.,self.lower[cut:,cut:].ctypes.data,d,
                    b.ctypes.data,len(b))
        return b.T

    def add(self,col,cos,sin):
        self.block_count+=1
        self.source_count+=len(cos)
        if not len(col) or not len(cos):
            return
        self.nonempty_blocks+=1
        both=self.whiten(col,np.concatenate((cos,sin),axis=0))
        x,y=np.split(both,2)
        xx=np.einsum("ij,ij->i",x,x)
        yy=np.einsum("ij,ij->i",y,y)
        xy=np.einsum("ij,ij->i",x,y)
        mean=.125*(3.*(xx**2+yy**2)+2.*xx*yy+4.*xy**2)
        # Explicit four phase vector norms, independent of the analytic trace formula.
        plus=x+y
        minus=x-y
        alt=.25*(xx**2+yy**2+.25*(np.einsum("ij,ij->i",plus,plus)**2
                                         +np.einsum("ij,ij->i",minus,minus)**2))
        h=float(np.sum(mean))
        alt_h=float(np.sum(alt))
        self.total+=h
        self.total_alt+=alt_h
        gap=abs(h-alt_h)/max(abs(h),np.finfo(float).tiny)
        self.batch_formula_max_relative=max(self.batch_formula_max_relative,gap)
        if self.coordinate_upper is not None:
            cut=int(np.min(col))
            for white,coefficient in ((x,.25),(plus,.0625),(y,.25),(minus,.0625)):
                self._coordinate_syrk(white,cut,coefficient)

    def _coordinate_syrk(self,white,cut,weight):
        squared = np.asfortranarray(np.square(white).T)
        n,width=squared.shape
        tile=self.coordinate_upper[cut:,cut:]
        if _ACCEL_SYRK is None:
            tile += np.triu(weight*(squared@squared.T))
        else:
            _ACCEL_SYRK(102,121,111,n,width,weight,squared.ctypes.data,n,
                        1.,tile.ctypes.data,len(self.lower))

    def coordinate_summary(self,axes,masses,names,*,block_columns=128):
        """Direct nonnegative diagonal and each upper-triangle term, no cancellation."""
        if self.coordinate_upper is None:
            raise ValueError("Coordinate reference was not requested")
        axes=np.asarray(axes)
        masses=np.atleast_2d(masses)
        dim=len(self.lower)
        if axes.ndim!=2 or axes.shape[1]!=dim or masses.shape[1]!=len(axes) or len(names)!=len(masses):
            raise ValueError("Malformed comparison candidate geometry")
        diagonal=self.coordinate_upper.diagonal().copy()
        if np.any(diagonal<0) or not np.isfinite(diagonal).all():
            raise ValueError("Invalid physical coordinate diagonal")
        truth_mixed=[]
        model_mixed=[[] for _ in masses]
        cross_mixed=[[] for _ in masses]
        axis_sq=axes**2
        radius=np.arange(dim)
        for start in range(0,dim,block_columns):
            end=min(start+block_columns,dim)
            mask=radius[None,:]>radius[start:end,None]
            truth=self.coordinate_upper[start:end][mask]
            truth_mixed.append(float(truth@truth))
            for index,row in enumerate(masses):
                fitted=((axis_sq[:,start:end].T*row)@axis_sq)[mask]
                model_mixed[index].append(float(fitted@fitted))
                cross_mixed[index].append(float(fitted@truth))
        candidates={}
        for index,(name,row) in enumerate(zip(names,masses,strict=True)):
            diag_fit=row@(axis_sq**2)
            diag_sq=float(diag_fit@diag_fit)
            diag_cross=float(diag_fit@diagonal)
            mixed_sq=math.fsum(model_mixed[index])
            mixed_cross=math.fsum(cross_mixed[index])
            candidates[name]={"diagonal":{"model_norm_squared":diag_sq,"physical_contraction":diag_cross,
                                           "signed_squared_error_delta":diag_sq-2*diag_cross},
                              "mixed":{"model_norm_squared":mixed_sq,"physical_contraction":mixed_cross,
                                        "signed_squared_error_delta":mixed_sq-2*mixed_cross}}
        return {"physical_diagonal_norm_squared":float(diagonal@diagonal),
                "physical_mixed_norm_squared":math.fsum(truth_mixed),
                "physical_coordinate_trace":float(diagonal.sum()),
                "physical_fourth_double_trace_coordinate":float(diagonal.sum()+2*np.sum(
                    np.triu(self.coordinate_upper,k=1))),
                "diagonal_coordinate_count":dim,"mixed_coordinate_count":dim*(dim-1)//2,
                "candidate":candidates}

    def finish(self):
        return {**self.checks,"all_source_independent_H":float(self.total),
                "independent_H_by_four_phase":float(self.total_alt),
                "all_source_analytic_vs_phase_H_relative":float(
                    abs(self.total-self.total_alt)/max(abs(self.total),np.finfo(float).tiny)),
                "largest_analytic_vs_phase_batch_H_relative":self.batch_formula_max_relative,
                "triangular_reference_source_count":self.source_count,"source_blocks":self.block_count,
                "nonempty_source_blocks":self.nonempty_blocks,
                "reference_action":"Accelerate column-major dtrsm" if _ACCEL_TRSM is not None else "SciPy solve_triangular"}


class CoordinateRounding:
    """Frobenius certificate on all coordinate diagonal and strict upper slices."""

    def __init__(self):
        self.atoms=0
        self.max_source_support=0
        self.block_count=0
        self.max_batch_rows=0
        self._rank_one_error=[]
        self._computed_mass=[]

    def add(self,white_cos,white_sin,cos_error,sin_error,*,source_support):
        c,s=white_cos,white_sin
        # Use unscaled sum/difference and attach half-wave factors analytically.
        combine_error=upwards(gamma(4)*norm_bound(np.abs(c)+np.abs(s))[1])
        eps=upwards(cos_error+sin_error+combine_error)
        slab=(c,c+s,s,c-s)
        radii=(cos_error,eps,sin_error,eps)
        self.max_source_support=max(self.max_source_support,source_support)
        self.block_count+=1
        self.max_batch_rows=max(self.max_batch_rows,len(c))
        self.atoms+=4*len(c)
        for rays,err,phase_weight in zip(slab,radii, (.25,.0625,.25,.0625),strict=True):
            magnitude=norm_bound(rays)[1]
            # Let z=x^2 coordinatewise. Error in z is at most (2||xhat||+e)e.
            data_sq=norm_bound(np.square(rays))[1] / (1-UNIT_ROUNDOFF)
            projected=upwards(upwards(2*magnitude+err)*err)
            # Frobenius error of zz^T bounded by (2||zhat||+dz)dz.
            norm_error=upwards(upwards(2*data_sq+projected)*projected)
            self._rank_one_error.append(outward_sum(upwards(phase_weight*norm_error)))
            self._computed_mass.append(outward_sum(upwards(phase_weight*upwards(magnitude**4))))

    def finalize(self):
        bound=outward_sum(self._rank_one_error)
        magnitude=outward_sum(self._computed_mass)
        # One explicit phase SYRK dot has at most max_batch_rows terms,
        # then its nonnegative contribution is added to the shared sheet.
        # Bound the longest path through any entry, including multiplication,
        # fresh vector squares and matrix scalar weights.
        operations=2*self.max_batch_rows+4*self.block_count+8
        accumulation=upwards(gamma(operations)*magnitude)
        all_error=upwards(bound+accumulation)
        return {"explicit_phase_count":self.atoms,
                "maximum_source_support":self.max_source_support,
                "source_blocks":self.block_count,
                "maximum_positive_accumulation_path_operations":operations,
                "input_and_whitening_sheet_error_frobenius_upper":bound,
                "nonnegative_phase_accumulation_error_frobenius_upper":accumulation,
                "all_coordinate_sheet_error_frobenius_upper":float(all_error),
                "diagonal_error_norm_upper":float(all_error),
                "strict_upper_triangle_error_norm_upper":float(upwards(all_error/np.sqrt(2))),
                "computed_double_trace_magnitude_upper":magnitude,
                "guard_scope":"frobenius coordinate-sheet guard for explicit positive phase sum against exact accepted factor; does not estimate data/transfer/training errors"}


def symmetric_error_endpoint(q,c,model_norm,physical_error,*,q_rounding=0.,cross_rounding=0.):
    """Enclose q−2c using guards on positive terms, independent of observed sign."""
    if not np.isfinite([q,c,model_norm,physical_error,q_rounding,cross_rounding]).all() or min(
            q,c,model_norm,physical_error,q_rounding,cross_rounding)<0:
        raise ValueError("Expected finite nonnegative model quantities and guards")
    qlo=max(0.,downwards(q-q_rounding))
    qhi=upwards(q+q_rounding)
    radius=upwards(upwards(model_norm*physical_error)+cross_rounding)
    clo=max(0.,downwards(c-radius))
    chi=upwards(c+radius)
    lo=float(downwards(qlo-2*chi))
    hi=float(upwards(qhi-2*clo))
    return {"positive_model_norm_squared_interval":[float(qlo),float(qhi)],
            "positive_physical_inner_product_interval":[float(clo),float(chi)],
            "raw_signed_delta_interval":[lo,hi],
            "coordinate_classification":"negative" if hi<0 else ("positive" if lo>0 else "unresolved")}
