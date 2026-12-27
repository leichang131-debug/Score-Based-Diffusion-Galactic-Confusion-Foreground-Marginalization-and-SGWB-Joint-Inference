"""Compare retained Gram evaluation pathways on a frozen historical center."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular,cho_solve

from tdcii_v193_step062_gaussian import DenseGaussian


def main(args):
    historical = args.historical
    source = args.source
    phase_bank = np.array([[1.,0.],[.5**.5,.5**.5],[0.,1.],[-.5**.5,.5**.5]])
    cov = np.load(historical/"cov-00.npy",mmap_mode="r")
    factor = DenseGaussian.factor(cov)
    book = json.loads((historical/"covariance-bank.json").read_text())
    ratios = np.asarray(book["nodes"][0]["foreground_band_weights"])
    manifest = json.loads((source/"source-bank.json").read_text())
    with np.load(args.witness,allow_pickle=False) as probe:
        rows = probe["f395-0__top_atom_rows"][0]
        phases = probe["f395-0__top_atom_phases"][0]
    inverse = cho_solve((factor.lower,True),np.eye(len(cov)),check_finite=False)
    raw = np.zeros((len(cov),len(rows)))
    precision_native,kahan,factor_product,factor_product_guard = (np.empty(len(rows)) for _ in range(4))
    symmetric = (inverse.T+inverse)*.5
    inverse_l = solve_triangular(factor.lower,np.eye(len(cov)),lower=True,check_finite=False)
    precision_gram = inverse_l.T@inverse_l
    for entry in manifest["coefficient_files"]:
        with np.load(source/entry["file"],allow_pickle=False) as block:
            keys = block["source_rows"]
            matched = np.flatnonzero(np.isin(rows,keys))
            if not len(matched):
                continue
            cols = block["columns"]
            idx = [int(np.where(keys==r)[0][0]) for r in rows[matched]]
            c,s = block["cosine"][idx],block["sine"][idx]
            uv = phase_bank[phases[matched]]
            wave = (uv[:,0,None]*c+uv[:,1,None]*s)*np.sqrt(ratios[entry["band_index"]])
        raw[np.ix_(cols,matched)] = wave.T
        white = wave/factor.scale[cols]
        block_corr = symmetric[np.ix_(cols,cols)]
        abs_product = np.abs(white)@np.abs(block_corr)*np.abs(white)
        factor_product_guard[matched] = abs_product.sum(axis=1)
        precision_native[matched] = np.sum((white@block_corr)*white,axis=1)
        wave128 = white.astype(np.longdouble)
        block128 = block_corr.astype(np.longdouble)
        kahan[matched] = np.sum((wave128@block128)*wave128,axis=1,dtype=np.longdouble)
        factor_product[matched] = np.sum((white@precision_gram[np.ix_(cols,cols)])*white,axis=1)
    W = factor.whiten(raw)
    direct = np.sum(W**2,axis=0)
    gram = np.diag(W.T@W)
    explicit_white = np.sum((inverse_l@(raw/factor.scale[:,None]))**2,axis=0)
    bound_ratio = (factor_product_guard/direct)*np.finfo(float).eps
    result = {"scope":"historical 06.4 original-chart top atoms, exploratory numerical witness",
              "atom_count":len(rows),"largest_sum_condition_times_machine_eps":float(np.max(bound_ratio)),
              "norm_squared_comparison":{}}
    for name,value in {"sparse_cho_solve":precision_native,"float128_summation_sparse_cho_solve":kahan,
                       "sparse_explicit_gram":factor_product,"direct_white_gram_diagonal":gram,
                       "explicit_inverse_triangular_action":explicit_white}.items():
        error=np.linalg.norm(value-direct)/np.linalg.norm(direct)
        max_error=np.max(np.abs(value-direct)/direct)
        result["norm_squared_comparison"][name]={"vector_relative":float(error),"max_atom_relative":float(max_error)}
    with args.out.open("x") as file:
        json.dump(result,file,allow_nan=False,indent=2)
        file.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("historical","source","witness","out"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
