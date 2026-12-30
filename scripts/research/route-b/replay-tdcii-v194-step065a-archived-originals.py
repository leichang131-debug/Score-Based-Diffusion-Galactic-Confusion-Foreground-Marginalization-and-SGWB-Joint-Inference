#!/usr/bin/env python3
"""Freeze the archived matrix inventory, then verify matching source-host copies."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import platform
import runpy
from tarfile import open as open_tar
from time import perf_counter
from types import FunctionType, SimpleNamespace


SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b/v194-step065a-joint-whitening")
BASE = "verify-tdcii-v194-step065a-local-matrices.py"
WRAPPER = "verify-tdcii-v194-step065a-original-matrices.py"
FROZEN_PROTOCOL_SHA = "518ef647af12dc0e6f6f9bca738e26293a9c1e9adb96b9ca383f5f259c2f5240"
RECEIPTS = ("chart/chart.json", "factor/receipt.json", "dominance.json")
THRESHOLDS = {"total_relative": 1e-10, "source_relative_allocation": 4e-11,
              "whitening_relative": 2e-11, "arithmetic_relative_allocation": 4e-11}
SCHEMA = "tdcii-v194-step065a-original-host-replay-registration-v1"
# Bind code imported by the original matrix/contraction verifiers as well as
# the two frozen numerical tables read during covariance reconstruction.
DEPENDENCIES = (
    "verify-tdcii-v193-step065a-refined-cholesky.py",
    "audit-tdcii-v193-step065a-endpoint-cholesky.py",
    "audit-tdcii-v193-step065a-cholesky-rounding.py",
    "audit-tdcii-v193-step065a-covariance-rounding.py",
    "replay-tdcii-v193-step065a-precise-delay-local-bounds.py",
    "verify-tdcii-v193-step065a-rebuild-canary.py",
    "measure-tdcii-v193-step063-information.py",
    "verify-tdcii-v193-step0603-reference.py",
    "tdcii_v193_step062_gaussian.py",
    "tdcii_v193_step065_direct.py",
    "tdcii_v193_step065_physical.py",
    "tdcii_v193_step065_reference.py",
    "replay-tdcii-v193-step065a-repaired-whitening.py",
    "tdcii_fine_direction_solve.py", "tdcii_v193_step065a_direction_contract.py",
    "verify-tdcii-v193-step065a-weighted-direction.py",
    "tdcii_direction_eft.c", "tdcii_dd_triangular.c",
)
DATA = (
    "configs/research/route-b/v193-step065a/protocol.json",
    "results/research/route-b/v193-step0603/spectral-tables.npz",
    "results/research/route-b/p66-tdcii-lc57/kernel/kernel.npz",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def freeze(args):
    extension = runpy.run_path(str(Path(__file__).with_name(WRAPPER)))
    plan,base = extension["bind_protocol"]()
    require(sha(extension["PLAN"]) == FROZEN_PROTOCOL_SHA, "Unexpected frozen protocol")
    allowed = {"a-008", "a-022"}
    centers = args.center or sorted(allowed)
    # Permit the existing positive control through precisely the same data path.
    require(len(set(centers)) == len(centers) and set(centers) <= allowed | {"a-004"},
            "Supply distinct enrolled failures")
    with open_tar(extension["SNAPSHOT"], "r:gz") as archive:
        matrices = {center: extension["archive_chart"](archive,center)[1] for center in centers}
    compatible = {**base["implementation_sha256"], Path(__file__).name:sha(Path(__file__))}
    dependencies = {str(SCRIPTS/name):sha(SCRIPTS/name) for name in DEPENDENCIES}
    dependencies.update({path:sha(Path(path)) for path in DATA})
    write(args.out, {
        "schema":SCHEMA, "protocol_sha256":FROZEN_PROTOCOL_SHA,
        "source_snapshot_sha256":sha(extension["SNAPSHOT"]),
        "archive_ledger_sha256":sha(RESULTS/"archive-ledger.json"),
        "matrix_pins":matrices, "inherited_thresholds":THRESHOLDS,
        "bank_pins":base["frozen_bank_inputs_sha256"],
        "implementation_sha256":compatible,
        "dependency_sha256":dependencies,
        "model_spec":{key:plan[key] for key in ("dimension", "probes", "sources", "batches",
                                                "models", "rebuilt_source_manifest_sha256")},
        "legacy_sampling":plan["legacy_sampling"],
        "sealed_streams":plan["sealed_streams"],
        "original_sha256_gate_passed":False,
    })


def run(args):
    require(sha(args.registration) == args.registration_sha256,
            "Compact registration SHA-256 changed")
    reg = load(args.registration)
    require(reg["schema"] == SCHEMA and reg["protocol_sha256"] == FROZEN_PROTOCOL_SHA
            and reg["inherited_thresholds"] == THRESHOLDS, "Wrong compact registration or budget")
    inherited = dict(reg["implementation_sha256"])
    for name,expected in inherited.items():
        if name == Path(__file__).name:
            path = Path(__file__)
        elif name == BASE:
            path = Path(__file__).with_name(BASE)
        else:
            path = SCRIPTS/name
        require(sha(path) == expected, f"Changed verifier source: {name}")
    for name,expected in reg["dependency_sha256"].items():
        require(sha(Path(name)) == expected, f"Changed frozen dependency: {name}")
    require(args.center in reg["matrix_pins"], "Center was not registered")
    center = args.center
    chart_root = args.chart.resolve(strict=True)
    bank_root = args.bank.resolve(strict=True)
    out = args.out.resolve()
    require(not any(out == parent or parent in out.parents for parent in (chart_root, bank_root, Path.cwd().resolve())),
            "Choose an isolated output directory outside production inputs and frozen repository")
    pins = reg["matrix_pins"][center]
    for name,expected in pins.items():
        require(sha(chart_root/name) == expected, f"{center} archived matrix changed: {name}")
    out.mkdir()
    started = perf_counter()
    matrix = runpy.run_path(str(Path(__file__).with_name(BASE)))
    np = matrix["np"]
    scipy = matrix["scipy"]
    bank,fine,fine_sha,bands,bank_pins = matrix["bound_gram"](bank_root,reg["model_spec"])
    require(bank_pins == reg["bank_pins"], "Pinned bank bytes changed")
    geometry = runpy.run_path(str(matrix["GEOMETRY_CODE"]))
    stationary = runpy.run_path(str(matrix["STATIONARY_CODE"]))
    native,native_info = matrix["CORE"]["PART"]["native_engine"](
        matrix["NATIVE_CODE"],out/("covariance.dylib" if platform.system() == "Darwin" else "covariance.so"))
    known = {
        "dot_product":matrix["product"].known_answer(),
        "direction_geometry":geometry["known_answer"](),
        "stationary_positivity":stationary["check_positive"](
            native,np.array([[2., .375],[.375+2**-40,1.]])),
    }
    require(known["dot_product"]["passed"] and known["direction_geometry"]["passed"]
            and known["stationary_positivity"]["positive_definite"],"Known answer regression")
    expected = {name:load(chart_root/name) for name in RECEIPTS}
    row = matrix["run_center"](center,chart_root,expected,reg["model_spec"],
                               bank,fine,fine_sha,bands,native,geometry,stationary)
    row["archive_chart_checkpoint_sha256"] = pins["checkpoint.json"]
    row["original_terminal_passed"] = False
    write(out/"matrix-receipt.json", {
        "schema":"tdcii-v194-step065a-local-raw-matrix-verification-v1",
        "protocol_sha256":FROZEN_PROTOCOL_SHA,
        "compact_registration_sha256":args.registration_sha256,
        "source_snapshot_sha256":reg["source_snapshot_sha256"],
        "implementation_sha256":inherited,
        "toolchain":{"python":platform.python_version(),"numpy":np.__version__,
                     "scipy":scipy.__version__,"platform":platform.machine(),"native":native_info},
        "frozen_bank_inputs_sha256":bank_pins,"known_answers":known,
        "centers":{center:row},"raw_center_count":1,
        "scope":"Original source-host chart verified against the archived raw SHA-256 inventory.",
        "formal_handoff_issued":False,"elapsed_seconds":perf_counter()-started,
    })
    folder = out/"local-replays"/center
    folder.mkdir(parents=True)
    reg_direction = {"protocol_sha256":FROZEN_PROTOCOL_SHA,"mode":"joint-whitening-local-replay",
                     "center":center,"bank":"A","thresholds":THRESHOLDS,
                     "input_sha256":{name:pins[name] for name in RECEIPTS},
                     "bank_sha256":bank_pins["source-bank.json"],"fine_gram_sha256":fine_sha}
    write(folder/"registration.json",reg_direction)
    direction = runpy.run_path(str(SCRIPTS/"replay-tdcii-v193-step065a-repaired-whitening.py"))["run"]
    combined = FunctionType(direction.__code__,{**direction.__globals__, "TARGETS":("combined",)},"combined_run")
    combined(SimpleNamespace(out=folder,chart=chart_root/"chart",factor=chart_root/"factor",
                             source=bank_root,scope="formal",contract_native=SCRIPTS/"tdcii_direction_eft.c"),
             reg_direction, {"chart":expected[RECEIPTS[0]],"factor":expected[RECEIPTS[1]],
                             "dominance":expected[RECEIPTS[2]],"bank":bank})
    print(center, "matrix and direction receipts ready", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    seal = commands.add_parser("freeze")
    seal.add_argument("--center", action="append", default=[])
    seal.add_argument("--out", type=Path, required=True)
    replay = commands.add_parser("replay")
    for key in ("registration","chart","bank","out"):
        replay.add_argument("--"+key,type=Path,required=True)
    replay.add_argument("--registration-sha256",required=True)
    replay.add_argument("--center",required=True)
    args = parser.parse_args()
    (freeze if args.mode == "freeze" else run)(args)


if __name__ == "__main__":
    main()
