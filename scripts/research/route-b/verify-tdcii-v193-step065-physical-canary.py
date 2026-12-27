"""Independent replay of accepted 06.4 source moments at its historical anchor."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_tensor import audit_tensor


def read(path):
    return json.loads(path.read_text())


def main(args):
    start = perf_counter()
    covariance_book = read(args.dense/"covariance-bank.json")
    node = covariance_book["nodes"][0]
    source_book = read(args.source/"source-bank.json")
    window,dimension = "f395-0",4740
    with np.load(args.panel/"frames.npz",allow_pickle=False) as bank:
        axes = bank[window+"__axis"].reshape(-1,dimension)
    with np.load(args.panel/"panel-00.npz",allow_pickle=False) as anchor:
        expected_h = float(anchor[window+"__H"])
        expected_b = anchor[window+"__b"].ravel()
    raw_probe = np.sin(np.arange(dimension*24).reshape(24,dimension)/np.sqrt(3.))
    probes = raw_probe/np.linalg.norm(raw_probe,axis=-1,keepdims=True)
    cosine_mask = np.asarray(node["foreground_band_weights"])**.5
    n_sources = source_book["source_count"]

    def batches():
        visited = np.zeros(n_sources,dtype=bool)
        for row in source_book["coefficient_files"]:
            with np.load(args.source/row["file"],allow_pickle=False) as saved:
                cols,ids,cosine,sine = (saved[key] for key in ("columns","source_rows","cosine","sine"))
            if len(np.unique(ids))!=len(ids) or visited[ids].any():
                raise ValueError("Duplicated historical source rows")
            visited[ids] = True
            amplitude = cosine_mask[row["band_index"]]
            yield cols,amplitude*cosine,amplitude*sine
        if not visited.all():
            raise ValueError("Incomplete historical source roster")

    factor = DenseGaussian.factor(np.load(args.dense/node["file"],mmap_mode="r"))
    pre = perf_counter()
    result = audit_tensor(factor,batches,axes,expected_b[None,:]*.7,probes,
                          retained_atoms=args.retention,candidate_names=["moment_engineering_probe"])
    moments = result["physical"]
    h_relative = abs(moments["total_atom_mass"]-expected_h)/expected_h
    b_relative = np.linalg.norm(-np.array(moments["axis_k4"])-expected_b)/np.linalg.norm(expected_b)
    assert moments["source_count"] == n_sources
    assert max(h_relative,b_relative,moments["mass_phase_closure_relative_error"],
               moments["direction_phase_closure_relative_error"]) < 1e-10
    assert result["projection_count"]==24
    result["historical_receipt_relative_error"] = {"double_trace_H":h_relative,"axis_k4":float(b_relative)}
    result["historical_064_case_not_065_data"] = True
    result["factor_setup_seconds"] = pre-start
    result["moment_audit_seconds"] = perf_counter()-pre
    result["historical_archives_sha256"] = {
        "06.4 source bank manifest":sha256((args.source/"source-bank.json").read_bytes()).hexdigest(),
        "06.4 frame file":sha256((args.panel/"frames.npz").read_bytes()).hexdigest(),
        "06.4 cov matrix manifest":sha256((args.dense/"covariance-bank.json").read_bytes()).hexdigest(),
        "06.4 panel receipt":sha256((args.panel/"panel-receipt.json").read_bytes()).hexdigest(),
    }
    result["verdict"] = "pass"
    with args.out.open("x") as stream:
        json.dump(result,stream,allow_nan=False,indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","dense","panel","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--retention",type=int,default=1024)
    main(parser.parse_args())
