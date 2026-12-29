#!/usr/bin/env python3
"""Check the explicit batch-product-plus-sum policy against exact BLAS fixtures."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import runpy

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    engine=runpy.run_path(str(args.kernel))
    method=engine["module"]("verify-tdcii-v193-step065a-canonical-cells-tight.py")
    details=engine["batch_rank_update_known_answer"](method)
    method["require"](details["passed"],"Batch rank-update exact fixture did not pass")
    result={"kernel_sha256":engine["digest"](args.kernel),"fixture":details,
            "original_whitening_gate":2e-11,"original_total_gate":1e-10,"new_observations":0}
    engine["write"](args.out,result)


if __name__=="__main__":
    main()
