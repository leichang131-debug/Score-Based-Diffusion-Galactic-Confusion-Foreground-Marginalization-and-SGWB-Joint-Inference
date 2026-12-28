"""Synthetic replay of independent delay reference and the native two-limb ABI."""

from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import mpmath as mp
import numpy as np

from tdcii_precise_delay_nodes import (
    PreciseDelayFiniteArm, as_binary64, precise_reference_envelope, snapshot_nodes,
)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def source():
    return np.array([1e-20,.03,5e-10,0.,.5,1.,.2,.9,1.7])


def term(channel,sign):
    return SimpleNamespace(
        channel=channel, sign=sign, arm=np.tile([1.,0.,0.],(16,1)),
        polarization_arm=np.tile([1.,0.,0.],(16,1)), receiver_delay=np.ones(16),
        sender_delay=2*np.ones(16), receiver_position_s=np.tile([4.,5.,6.],(16,1)),
        sender_position_s=np.tile([5.,6.,7.],(16,1)))


def relative(rendered, reference):
    pairs=rendered.reshape(-1,4)
    out=[mp.mpc(as_binary64(a)+as_binary64(b),as_binary64(c)+as_binary64(d))
         for a,b,c,d in pairs]
    scale=mp.fsum(abs(x)**2 for x in reference)
    return mp.sqrt(mp.fsum(abs(x-y)**2 for x,y in zip(out,reference,strict=True))/scale)


def run(library):
    knots=[0.]*6+[1000.]*6
    coefficients=[1.,2.,3.,4.,5.,6.]+[0.]*6
    labels=['12','13','21','23','31','32']
    banks={label: SimpleNamespace(_eval_args=(knots,[v*(1+.2*i) for v in coefficients],5))
           for i,label in enumerate(labels)}
    orbit=SimpleNamespace(LTTfunctions=lambda: banks)
    paths=[
        {link:[(1. if j==i==k==0 else 0.,('12','13','32')) for j in range(4)]
         for i,link in enumerate(labels[:4])} for k in range(3)]
    times=[np.arange(16)+160.,np.arange(16)+260.]
    terms=[term(channel,sign) for channel,path in enumerate(paths)
           for branches in path.values() for sign,_ in branches]
    policy={"node_packing_limit_s":1e-26,"basis_crosscheck_limit_s":1e-55}
    limbs,refs,receipt=snapshot_nodes(orbit,paths,[[terms,terms],[terms,terms]],times,policy)
    assert receipt["nodes"]==3072 and receipt["scalar_delay_values"]==6144
    comparisons=[]
    for side in range(2):
        prec=PreciseDelayFiniteArm(library,terms,times[0],160.,limbs[side,0])
        no_lo=limbs[side,0].copy()
        no_lo[...,1]=0.
        short=PreciseDelayFiniteArm(library,terms,times[0],160.,no_lo)
        both=prec.render(source()[None,:])[0]
        dropped=short.render(source()[None,:])[0]
        with mp.workdps(100):
            answer=precise_reference_envelope(terms,times[0],160.,source(),refs[0][1][side])
            reference=np.asarray(answer,dtype=object).T.ravel()
            e_full=relative(both,reference)
            e_hi=relative(dropped,reference)
            assert e_full<1e-27 and e_hi>e_full*1e4 and not np.array_equal(both,dropped)
            comparisons.append({"path":"AB"[side],"both_limbs_relative":float(e_full),
                                "dropped_limb_relative":float(e_hi)})
    return {"schema":"tdcii-v193-step065a-synthetic-delay-abi-v1",
            "scope":"Synthetic quintic splines and source. No physical corpus or random draw.",
            "script_sha256":digest(__file__),"library_sha256":digest(library),
            "native_comparisons":comparisons,"node_audit":receipt}


if __name__=="__main__":
    library,out=sys.argv[1:]
    with Path(out).open("x") as f:
        json.dump(run(library),f,indent=2,allow_nan=False)
        f.write("\n")
