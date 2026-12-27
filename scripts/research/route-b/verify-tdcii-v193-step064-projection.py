#!/usr/bin/env python3
"""Audit full conditional marginal replacement and physical projection information loss."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.integrate import quad
from scipy.linalg import cho_solve
from scipy.special import ndtr
from scipy.stats import beta, norm

from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds
from tdcii_v193_step064_projection import (
    ConditionalMarginalReplacement, analytic_projected_logpdf_tangent, ratio_1d, require,
)


PROTOCOL = Path("configs/research/route-b/v193-step064/protocol.json")
PARENT = Path("results/research/route-b/v193-step063")
PARENT_CFG = Path("configs/research/route-b/v193-step063/protocol.json")
SPECTRA = Path("results/research/route-b/v193-step0603/spectral-tables.npz")
REFERENCE = Path("scripts/research/route-b/verify-tdcii-v193-step0603-reference.py")
TAIL_BINS = [87,100,284,300,465,481]
TAIL_COMPONENT = 1


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def array_hash(array):
    return sha256(np.ascontiguousarray(array,dtype="<f8")).hexdigest()


def write(path,values):
    with path.open("x") as stream:
        json.dump(values,stream,indent=2,allow_nan=False)
        stream.write("\n")


def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), np.finfo(float).tiny))


def q_ratio(z,axis,delta,strength=.5):
    return ratio_1d(z@axis,delta,strength)[0]


def diagnostic_axis(dimension):
    axis = np.zeros(dimension)
    axis[0] = axis[dimension//2] = np.sqrt(.5)
    return axis


def synthetic(cfg):
    """Orthogonal complement and 1D normal/doublet density checked by quadrature."""
    delta = cfg["projection"]["control_delta"]
    limits = cfg["acceptance"]
    covariance = np.array([[2.,.6,-.36],[.6,1.4,.37],[-.36,.37,.9]])
    dc = np.array([[.3,.1,.12],[.1,.1,-.2],[.12,-.2,.15]])
    rng = rng_for(cfg,0,0)
    y = rng.normal(size=(3,16))
    selector = np.array([2])
    axis = np.ones(1)
    model = ConditionalMarginalReplacement.factor(covariance,selector)
    evaluate = lambda t,shift: ConditionalMarginalReplacement.factor(covariance+t*dc,selector).logpdf(
        y,lambda z:q_ratio(z,axis,delta+t*shift))
    normal = lambda x:np.exp(-x*x/2)/np.sqrt(2*np.pi)
    moments = [quad(lambda x: x**i * normal(x)*np.exp(ratio_1d(x,delta)[0]),-np.inf,np.inf,
                    epsabs=2e-12,epsrel=2e-12)[0] for i in range(5)]
    analytic = np.array([1.,0.,1.,0.,3.-delta**4])
    whitened = model.lift()
    closure = model.logpdf(y,lambda x:q_ratio(x,axis,delta))
    independent = model.independent_logpdf(y,lambda x:q_ratio(x,axis,delta))
    tangent = analytic_projected_logpdf_tangent(model,y,dc,axis,delta,delta_tangent=.13)
    step = 1e-5
    fd = (evaluate(step,.13)-evaluate(-step,.13))/(2*step)
    failures = {}
    for label, invalid in (("duplicate",[0,0]),("negative",[-1]),("full",[0,1,2]),
                           ("wrong_D_shape",[0.25]),("empty",[])):
        try:
            ConditionalMarginalReplacement.factor(covariance,np.array(invalid))
        except ValueError:
            failures[label] = True
        else:
            failures[label] = False
    result = {
        "quadrature_moments_0_through_4":moments,"exact_moments":analytic.tolist(),
        "quadrature_moment_max_abs_gap":float(np.max(np.abs(analytic-moments))),
        "zero_correction_exact":bool(np.array_equal(model.full.logpdf(y),model.logpdf(y,lambda z:np.zeros(len(z))))),
        "schur_logpdf_max_abs_gap":float(np.max(np.abs(independent-closure))),
        "tangent_max_abs_gap":float(np.max(np.abs(fd-tangent))),
        "orthogonality_relative":relative(whitened.T@whitened,np.eye(1)),
        "negative_cases_rejected":failures,
    }
    result["passed"] = bool(result["quadrature_moment_max_abs_gap"]<=limits["normalized_small_quadrature_abs_max"]
                            and result["orthogonality_relative"]<=limits["orthogonality_relative_max"]
                            and result["tangent_max_abs_gap"]<=limits["toy_derivative_abs_max"]
                            and result["schur_logpdf_max_abs_gap"]<=limits["zero_correction_nat_max"]
                            and result["zero_correction_exact"] and all(failures.values()))
    return result


def rng_for(cfg,center,role):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([cfg["projection"]["seed"],center,role])))


def selected_index(cfg):
    layout = cfg["layout"]
    n = layout["full_real_dimension"]
    start,end = layout["full_fft_bin_inclusive"]
    return np.arange(n).reshape(2,end-start+1,6)[:,np.array(layout["projection_fft_bins"])-start,:].ravel()


def raw_contrasts(cov,cfg):
    n=len(cov)
    start,end = cfg["layout"]["full_fft_bin_inclusive"]
    require(all(start<=idx<=end for idx in TAIL_BINS),"Unregistered contrast frequencies")
    width = end-start+1
    fields = np.zeros((n,4*len(TAIL_BINS)))
    for index,fft in enumerate(TAIL_BINS):
        left,right = 6*(fft-start)+TAIL_COMPONENT,6*(width+fft-start)+TAIL_COMPONENT
        fields[left,index*4:index*4+4] = [1.,0.,1.,1.]
        fields[right,index*4:index*4+4] = [0.,1.,1.,-1.]
    var = np.sum(fields*(cov@fields),axis=0)
    require(np.all(var>0.),"Zero variance in physical cross-day contrast")
    return fields/np.sqrt(var)


def shared_acc(cfg,out):
    """Build the fixed exact unit ACC component of 06.3 for a fixed-y derivative test."""
    with np.load(SPECTRA,allow_pickle=False) as raw:
        spectra = dict(raw)
    layout=cfg["layout"]
    reference=runpy.run_path(str(REFERENCE))["dense_band_periodic"]
    theta=np.ones(10)
    theta[8:]=-2.
    unit=stationary_component_psds(spectra,theta,float(spectra["hubble_si"]))["ACC"]
    bins=np.arange(layout["full_fft_bin_inclusive"][0],layout["full_fft_bin_inclusive"][1]+1)
    kwargs=(layout["raw_samples_per_day"],layout["fft_samples"],bins)
    cov=reference(unit.conj()/(2*layout["cadence_s"]),*kwargs)
    out.append(array_hash(cov))
    return cov


def numerical_physical(cfg,cov,acc,theta,observations,center):
    limit = cfg["acceptance"]
    delta = cfg["projection"]["control_delta"]
    S = selected_index(cfg)
    model = ConditionalMarginalReplacement.factor(cov,S)
    lift = model.lift()
    axis = diagnostic_axis(len(S))
    obs = observations.T
    if obs.shape[1]<6:
        raise ValueError("Expected replay of disclosed G and P plus historical G observations")
    rng = rng_for(cfg,center+1,0)
    # Supplement old disclosed inputs with four deterministically generated D probes.
    obs=np.concatenate((obs,model.full.unwhiten(rng.standard_normal((len(cov),4)))),axis=1)
    rawxyz = True
    ywhite = model.full.whiten(obs)
    swhite = model.marginal_white(obs)
    white_error = relative(swhite,ywhite.T@lift)
    projected = model.logpdf(obs,lambda z:q_ratio(z,axis,delta),raw_xyz_measure=rawxyz)
    conditional = model.independent_logpdf(obs,lambda z:q_ratio(z,axis,delta),raw_xyz_measure=rawxyz)
    base = model.full.logpdf(obs,raw_xyz_measure=rawxyz)
    zero = model.logpdf(obs,lambda z:np.zeros(len(z)),raw_xyz_measure=rawxyz)
    # True full physical covariance at changed ACC; retain raw y and all other parameters.
    scale = 1.
    step_values = []
    derivatives = []
    tangent = analytic_projected_logpdf_tangent(model,obs,2*theta[0]*scale*acc,
                                                 axis,delta,strength=.5)
    for step in (5e-4,2.5e-4):
        results=[]
        for offset in (-step,step):
            changed = cov+((theta[0]+offset*scale)**2-theta[0]**2)*acc
            other = ConditionalMarginalReplacement.factor(changed,S)
            results.append(other.logpdf(obs,lambda z:q_ratio(z,axis,delta),raw_xyz_measure=rawxyz))
        derivatives.append((results[1]-results[0])/(2*step))
        step_values.append(step)
    max_errors = np.max(np.abs(np.asarray(derivatives)-tangent),axis=1)
    tol = limit["fixed_y_derivative_abs_nat_per_u_max"]
    result = {
        "orthogonality_relative":relative(lift.T@lift,np.eye(len(S))),
        "selected_white_bridge_relative":white_error,
        "selected_white_measure_correction_norm":float(np.linalg.norm(projected-base)),
        "zero_correction_exact":bool(np.array_equal(base,zero)),
        "independent_schur_joint_nat_max":float(np.max(np.abs(conditional-projected))),
        "fixed_raw_y_ACC_derivative_steps":step_values,
        "fixed_raw_y_ACC_derivative_errors_nat_per_unit":max_errors.tolist(),
        "fixed_raw_y_obs_count":obs.shape[1],
    }
    result["passed"] = bool(result["orthogonality_relative"]<=limit["orthogonality_relative_max"]
                            and result["selected_white_bridge_relative"]<=limit["whitening_covariance_relative_max"]
                            and result["zero_correction_exact"]
                            and result["independent_schur_joint_nat_max"]<=limit["zero_correction_nat_max"]
                            and max(max_errors)<=tol)
    return result,model,lift,{"density_baseline":base,"density_projected":projected,
                             "density_conditional":conditional,"ACC_gradient":tangent,
                             "ACC_gradient_finite_difference":np.asarray(derivatives)}


def clopper_pearson(count,total,alpha=.05):
    lower = np.zeros(len(count))
    upper = np.ones(len(count))
    hit = count>0
    miss = count<total
    lower[hit] = beta.ppf(alpha*.5,count[hit],total-count[hit]+1)
    upper[miss] = beta.ppf(1-alpha*.5,count[miss]+1,total-count[miss])
    return np.stack((lower,upper),axis=-1)


def tails(values,prob):
    """Two-sided exceedance relative to each unit Gaussian target quantile."""
    result = {}
    for level in prob:
        threshold = norm.ppf((1+level)/2)
        count = np.sum(np.abs(values)>threshold,axis=0)
        lo,hi = clopper_pearson(count,len(values)).T
        result[str(level)]={"gaussian_threshold":float(threshold),"count":count.tolist(),
                            "draws":len(values),"probability":(count/len(values)).tolist(),
                            "binomial_95_lower":lo.tolist(),"binomial_95_upper":hi.tolist()}
    return result


def covariance_draws(cov,rng,size):
    w,v=np.linalg.eigh(.5*(cov+cov.T))
    require(w.min()>=-1e-10,"Contrast covariance must be positive semidefinite")
    return rng.standard_normal((size,len(w)))@(v*np.sqrt(np.maximum(w,0.))).T


def scalar_doublet_cdf_tail(values,d,prob):
    """Analytic marginal tails after lifting one same-moment doublet."""
    result={}
    for level in prob:
        z=norm.ppf((1+level)/2)
        mean = d*values
        sigma = np.sqrt(1-mean*mean)
        result[str(level)] = (.5*(1-level)+.5*(ndtr((mean-z)/sigma)+ndtr((-mean-z)/sigma))).tolist()
    return result


def dual_precision(factor):
    q = cho_solve((factor.lower,True),np.eye(factor.dimension),check_finite=False)
    return q/factor.scale[:,None]/factor.scale[None,:]


def quadratic_parts(c,s,q):
    c_q,s_q = c@q,s@q
    return (np.einsum("ij,ij->i",c_q,c),np.einsum("ij,ij->i",s_q,s),
            np.einsum("ij,ij->i",c_q,s))


def quartic_norm(aa,bb,ab):
    return (3*(aa*aa+bb*bb)+2*aa*bb+4*ab*ab)/8


def quartic_mixed(first,second):
    aa,bb,ab=first
    cc,dd,cd=second
    return (3*(aa*cc+bb*dd)+aa*dd+bb*cc+4*ab*cd)/8


def projected_physical(cfg,model,lift,source_dir,source,weights,node,parent_stats):
    """Exact source cumulant loss for replacing the marginal and retaining D(R|S)."""
    begin=perf_counter()
    s=model.selected
    d=len(model.covariance)
    contrast=raw_contrasts(model.covariance,cfg)
    white_contrast = model.full.unwhiten_adjoint(contrast)
    white_projected = lift@(lift.T@white_contrast)
    selected_contrast = np.zeros_like(contrast)
    selected_contrast[s]=model.marginal.whiten_adjoint(lift.T@white_contrast)
    observed_contrast_cov = contrast.T@model.covariance@contrast
    # In full white geometry, a selected P marginal retains B B^T source parts only.
    q,q_s=dual_precision(model.full),dual_precision(model.marginal)
    q_s=.5*(q_s+q_s.T)
    column_map=np.full(d,-1,dtype=int)
    column_map[s]=np.arange(len(s))
    h=np.zeros(4)
    gmatrix=np.zeros((2,contrast.shape[1],contrast.shape[1]))
    physical_k4=np.zeros((2,contrast.shape[1]))
    day_k4=np.zeros((2,len(TAIL_BINS)))
    tail_n=cfg["projection"]["physical_tail_draws"]
    tail_real=np.zeros((2,tail_n,contrast.shape[1]))
    phase_rng=rng_for(cfg,node+1,1)
    indices=np.arange(len(TAIL_BINS))*4
    roster=np.zeros(source["source_count"],dtype=bool)
    # c/s vectors remain coherent across both dates. Selected marginal cube and complement
    # are compared with the same original source population and physical power weights.
    for entry in source["coefficient_files"]:
        with np.load(source_dir/entry["file"],allow_pickle=False) as f:
            columns,rows,c0,s0=(f[k] for k in ("columns","source_rows","cosine","sine"))
        require(not roster[rows].any() and len(rows)==len(np.unique(rows)),"Source roster duplicated")
        roster[rows]=True
        c = c0*np.sqrt(weights[entry["band_index"]])
        t = s0*np.sqrt(weights[entry["band_index"]])
        full=quadratic_parts(c,t,q[np.ix_(columns,columns)])
        sc=column_map[columns]
        selected=sc>=0
        if selected.any():
            sq=q_s[np.ix_(sc[selected],sc[selected])]
            retained=quadratic_parts(c[:,selected],t[:,selected],sq)
        else:
            retained=tuple(np.zeros(len(rows)) for _ in range(3))
        remainder=tuple(a-b for a,b in zip(full,retained,strict=True))
        h[0]+=quartic_norm(*full).sum()
        h[1]+=quartic_norm(*retained).sum()
        h[2]+=quartic_norm(*remainder).sum()
        h[3]+=quartic_mixed(retained,remainder).sum()
        # These 24 original signed cross-day contrasts are exactly Gaussianized under the
        # projected model only where their covariance-induced S overlap is absent.
        phi=phase_rng.uniform(0.,2*np.pi,size=(tail_n,len(rows)))
        cps,sps=np.cos(phi),np.sin(phi)
        for i,fields in enumerate((contrast,selected_contrast)):
            a,b=c@fields[columns],t@fields[columns]
            gmatrix[i] += .5*(a.T@a+b.T@b)
            physical_k4[i] -= .375*((a*a+b*b)**2).sum(axis=0)
            left=(a[:,indices]**2,b[:,indices]**2,a[:,indices]*b[:,indices])
            right=(a[:,indices+1]**2,b[:,indices+1]**2,a[:,indices+1]*b[:,indices+1])
            day_k4[i] -= quartic_mixed(left,right).sum(axis=0)
            tail_real[i] += cps@a+sps@b
    require(roster.all(),"Source roster incomplete")
    # Actual P: add stationary D components. Ideal projection: additionally average all
    # non-S foreground, preserving the same net C and exact D conditional complement.
    for i in range(2):
        cov = observed_contrast_cov-gmatrix[i]
        tail_real[i] += covariance_draws(cov,rng_for(cfg,node+1,2+i),tail_n)
    mc_n=cfg["projection"]["tail_draws"]
    signal=lift@diagnostic_axis(len(s))
    cov_control = white_contrast.T@signal
    d_draw=covariance_draws(observed_contrast_cov,rng_for(cfg,node+1,4),mc_n)
    control_rng=rng_for(cfg,node+1,5)
    base=covariance_draws(observed_contrast_cov-np.outer(cov_control,cov_control),control_rng,mc_n)
    x=control_rng.standard_normal(mc_n)
    doublet=control_rng.integers(0,2,mc_n).astype(bool)
    signs=2.*control_rng.integers(0,2,mc_n)-1.
    delta = cfg["projection"]["control_delta"]
    x[doublet] = np.sqrt(1-delta**2)*x[doublet]+signs[doublet]*delta
    simulated=base+x[:,None]*cov_control
    probs=cfg["projection"]["tail_probs"]
    total_ref = parent_stats[cfg["projection"]["parent_id"]]["quadrature"]["H_P"]
    retained_ref = parent_stats[cfg["projection"]["selector_id"]]["quadrature"]["H_P"]
    expected= np.array([total_ref,retained_ref])
    error = {
        "independent_total_versus_06_3_relative":relative(h[0],expected[0]),
        "independent_marginal_versus_06_3_relative":relative(h[1],expected[1]),
        "full_selected_complement_decomposition_relative":relative(h[0],h[1]+h[2]+2*h[3]),
        "raw_and_white_selected_contrast_relative":relative(model.full.unwhiten_adjoint(selected_contrast),white_projected),
    }
    passed=max(error.values())<=cfg["acceptance"]["tensor_contraction_relative_max"]
    result={
        "parent_white_H":float(h[0]),"selected_white_H":float(h[1]),
        "complement_white_H_missing":float(h[2]),"mixed_selected_complement_H_missing":float(2*h[3]),
        "ideal_retained_H_fraction":float(h[1]/h[0]),
        "ideal_lift_white_covariance_relative":relative(lift.T@lift,np.eye(len(s))),
        "true_P_cross_day_mixed_K4":day_k4[0].tolist(),
        "ideal_projected_cross_day_mixed_K4":day_k4[1].tolist(),
        "cross_day_contrast_K4_selected_and_full":physical_k4.tolist(),
        "contrast_variance_relative":relative(np.diag(observed_contrast_cov),np.ones(contrast.shape[1])),
        "tail_D":tails(d_draw,probs),"tail_executable_doublet_projection":tails(simulated,probs),
        "tail_executable_doublet_projection_exact":scalar_doublet_cdf_tail(cov_control,delta,probs),
        "tail_physical_P":tails(tail_real[0],probs),"tail_ideal_physical_marginal_lift":tails(tail_real[1],probs),
        "physical_tail_draws":tail_n,"executable_tail_draws":mc_n,"source_count":len(roster),
        "tensor_closure_relative":error,"passed":bool(passed),"elapsed_seconds":perf_counter()-begin,
    }
    return result,{"H_decomposition":h,"physical_k4":physical_k4,"day_mixed_k4":day_k4,
                   "contrast_covariance":observed_contrast_cov,
                   "tail_D":d_draw,"tail_qproj":simulated,"tail_P":tail_real[0],"tail_Pideal":tail_real[1]}


def inherited_obs():
    previous=read(Path("configs/research/route-b/v193-step062/protocol.json"))
    entries=previous["inputs"]
    result=[]
    for label in ["historical_g","disclosed_gp"]:
        file=entries[label]
        path=Path(file["archive"])
        require(digest(path)==file["sha256"],"Inherited observation archive changed")
        with np.load(path,allow_pickle=False) as a:
            values=a[file["key"]]
        result.append(values)
    evidence=np.vstack(result)
    require(evidence.shape==(66,4740),"Incomplete inherited observations")
    return evidence


def load_inputs(protocol,parent_dir,source_dir,physical):
    cfg=read(protocol)
    for k,signature in cfg["pinned_repository_sha256"].items():
        require(digest(Path(k))==signature,f"Changed registered input: {k}")
    parent=read(PARENT/"independent-verification.json")
    require(parent["eligible_for_06_4_engineering"] and not parent["B_full_band_production_admitted"],
            "Invalid parent stage")
    bfile,sfile=parent_dir/"covariance-bank.json",source_dir/"source-bank.json"
    for file in (bfile,sfile):
        require(digest(file)==digest(PARENT/file.name),f"Changed frozen bank receipt {file.name}")
    bank,source=read(bfile),read(sfile)
    require(source["phase_epoch_tcb_s"]==cfg["foreground"]["phase_epoch_tcb_s"]
            and source["source_ids_sha256"]==cfg["foreground"]["source_ids_sha256"]
            and source["source_count"]==cfg["foreground"]["source_ids_count"],
            "Projection source custody changed")
    require(source["source_count"]==218547 and len(bank["nodes"])==6 and len(TAIL_BINS)*4==cfg["projection"]["probe_count"],
            "Incomplete registered projection panel")
    if physical:
        for row in source["coefficient_files"]:
            require(digest(source_dir/row["file"])==row["sha256"],"Changed source bank batch")
    for row in bank["nodes"]:
        require(digest(parent_dir/row["file"])==row["sha256"],"Changed dense parent covariance")
    return cfg,parent,bank,source


def run(protocol,parent_dir,source_dir,out,physical_only):
    start=perf_counter()
    cfg,parent,bank,source=load_inputs(protocol,parent_dir,source_dir,physical_only)
    out.mkdir(parents=True,exist_ok=False)
    design={"protocol_sha256":digest(protocol),"source_bank_sha256":digest(source_dir/"source-bank.json"),
            "parent_D_bank_sha256":digest(parent_dir/"covariance-bank.json"),
            "selected_indices":selected_index(cfg).tolist(),
            "tail_fft_bins":TAIL_BINS,"tail_real_component_index":TAIL_COMPONENT,
            "cross_day_contrast_order":["day1","day2","day1_plus_day2","day1_minus_day2"],
            "seed_roles":{"synthetic":0,"D_new_whitening":0,"coherent_source_phase":1,
                          "physical_Gaussian_residual":2,"P_lift_Gaussian_residual":3,
                          "D_contrast":4,"projected_executable_contrast":5}}
    write(out/"projection-design.json",design)
    toy=synthetic(cfg)
    print("Projection low-dimensional normalization, density and derivative:",toy["passed"],flush=True)
    states=[]
    rows={}
    waves={}
    if physical_only:
        for i,row in enumerate(bank["nodes"]):
            cov=np.load(parent_dir/row["file"],allow_pickle=False,mmap_mode="r")
            model=ConditionalMarginalReplacement.factor(cov,selected_index(cfg))
            results,witness=projected_physical(cfg,model,model.lift(),source_dir,source,
                    row["foreground_band_weights"],i,parent["centers"][row["id"]]["windows"])
            rows[row["id"]]=results
            waves.update({f"{row['id']}__{k}":v for k,v in witness.items()})
            print(f"Physical projection {i+1}/6 H/full={results['ideal_retained_H_fraction']:.6g} "
                  f"closure={max(results['tensor_closure_relative'].values()):.4g} ({results['elapsed_seconds']:.1f} s)",
                  flush=True)
        name="projection-physical"
        kind="physical ideal marginal tensor and cross-day tail diagnostic"
    else:
        history=inherited_obs()
        aux=[]
        acc=shared_acc(cfg,aux)
        for i,row in enumerate(bank["nodes"]):
            cov=np.load(parent_dir/row["file"],allow_pickle=False,mmap_mode="r")
            values,_,_,witness=numerical_physical(cfg,cov,acc,row["theta"],history,i)
            rows[row["id"]]=values
            waves.update({f"{row['id']}__{k}":v for k,v in witness.items()})
            print(f"Fixed observation projection {i+1}/6: passed={values['passed']} "
                  f"Schur difference={values['independent_schur_joint_nat_max']:.4g} "
                  f"derivative differences={values['fixed_raw_y_ACC_derivative_errors_nat_per_unit']}",flush=True)
        name="projection"
        kind="strict Schur conditional, normalization and parameter derivative"
    path=out/(name+"-witness.npz")
    np.savez_compressed(path,**waves)
    write(out/(name+".json"),{
        "stage":"v1.9.3 06.4 D conditional complement","scope":kind,
        "protocol_sha256":digest(protocol),"script_sha256":digest(Path(__file__)),
        "projection_module_sha256":digest(Path(__file__).with_name("tdcii_v193_step064_projection.py")),
        "design_sha256":digest(out/"projection-design.json"),"witness_sha256":digest(path),
        "numerical_control":toy,"centers":rows,
        "passed":bool(toy["passed"] and all(x["passed"] for x in rows.values())),
        "tail_scope":"Per-contrast two-sided exceedance over fixed Gaussian thresholds; Clopper-Pearson intervals are per row. 256 physical draws are engineering diagnostics only, especially at 99.9%.",
        "elapsed_seconds":perf_counter()-start,"legacy_sampling":cfg["legacy_sampling"],
        "held_out_physical_confirmation_opened":False,
    })


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--parent-bank",type=Path,required=True)
    parser.add_argument("--source-bank",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--physical",action="store_true",help="Also use all coherent foreground source batches for tensor and tail checks")
    opts=parser.parse_args()
    run(opts.protocol,opts.parent_bank,opts.source_bank,opts.out,opts.physical)


if __name__=="__main__":
    main()
