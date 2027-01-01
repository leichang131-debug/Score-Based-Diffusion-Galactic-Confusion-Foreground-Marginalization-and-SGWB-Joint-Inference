"""Recompute the three independent receipts and combine the admission decisions."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

SCRIPTS = Path(__file__).resolve().parent
CFG = Path("configs/research/route-b/v1961-d2-variance-pilot")
ORIGINAL = Path("results/research/route-b/v1961-d2-round8/closeout.json")


def require(test, label):
    if not test:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(program, *args):
    return subprocess.check_output([sys.executable, "-B", str(SCRIPTS / program), *map(str, args)])


def close(folder):
    pilot, current, history = (folder / name for name in ("d2", "c6-current", "c6-history"))
    protocol = CFG / "protocol.json"
    run = SCRIPTS / "run-tdcii-v1961-d2-variance-pilot.py"
    plan = read(protocol)
    results = (
        pilot / "audit.json",
        pilot / "rerun.json",
        current / "verification.json",
        current / "contrasts.npz",
        history / "verification.json",
        history / "curvature.json",
        history / "search.json",
    )
    require(verify("verify-tdcii-v1961-d2-variance.py",
                   "--protocol", protocol, "--runner", run,
                   "--raw", pilot / "development.json.gz", "--negative-controls") == results[0].read_bytes(),
            "D2 statistical or negative-control receipt differs")
    require(verify("audit-tdcii-v1961-d2-variance-resume.py",
                   "--protocol", protocol, "--raw", pilot / "development.json.gz") == results[1].read_bytes(),
            "D2 focal terminal replay differs")
    with TemporaryDirectory(prefix="tdcii-variance-closeout-") as tmp:
        check = Path(tmp)
        verify("verify-tdcii-v1961-c6-current-panel.py",
               "--protocol", CFG / "c6-current/protocol.json",
               "--runner", SCRIPTS / "run-tdcii-v1961-c6-current-panel.py",
               "--raw", current / "raw", "--out", check)
        require(all((check / f.name).read_bytes() == f.read_bytes() for f in results[2:4]),
                "C6 current-bank contrast or verdict differs")
        implementation = SCRIPTS / "audit-tdcii-v1961-c6-historical-trace.py"
        verify("verify-tdcii-v1961-c6-historical-trace.py",
               "--protocol", CFG / "c6-history/protocol.json", "--search", history / "search.json",
               "--curvature", history / "curvature.json", "--implementation", implementation,
               "--out", check / "historical-verification.json")
        require((check / "historical-verification.json").read_bytes() == results[4].read_bytes(),
                "C6 historical source or numerical evidence differs")
    d2, c6, historical = map(read, (results[0], results[2], results[4]))
    restrictions = plan["restrictions"]
    previous = read(ORIGINAL)
    require(not d2["planning"]["independent_confirmation_started"] and
            not d2["planning"]["synthetic_confirmation_authorized"] and
            d2["restrictions"] == restrictions, "D2 confirmation boundary")
    require(c6["seal"] == {"synthetic_confirmation": True, "physical": True,
                           "LC59_paused": True, "P666_paused": True} and
            c6["prior_historical_failure_retained"] and not historical["physical_reserved_streams_opened"],
            "C6 scope expanded")
    require(not c6["formal_c62a_issued"] and not historical["formal_history_gate_issued"],
            "Engineering subreceipts may not issue formal acceptance")
    require(sha(ORIGINAL) == plan["inputs_sha256"][str(ORIGINAL)], "Prior closes changed")
    require(all(restrictions[k] == v for k,v in previous["restrictions"].items()), "Changed physical scope")
    require(historical["historical"]["n"] == 576 and c6["denominator"]["nodes"] == 30 and
            c6["denominator"]["paired_differences_each_target"] == 21450, "C6 denominators")
    return dict(
        schema="tdcii-v1961-d2-variance-and-c6-closeout-v1",
        base_git=plan["base_git"], protocol_sha256=sha(protocol),
        receipts={f.relative_to(folder).as_posix(): sha(f) for f in results},
        d2=dict(
            independent_units=d2["audit"]["independent_episodes"],
            optimizer_updates=d2["audit"]["optimizer_updates"],
            development_passed=d2["performance"]["development_passed"],
            confirmation_sizing_signed=d2["planning"]["sized"],
            selected_design=d2["planning"]["selected_design"],
            confirmation_started=d2["planning"]["independent_confirmation_started"],
        ),
        c6_2a=dict(
            nodes=c6["denominator"]["nodes"], passing_nodes=c6["nodes_pass"],
            pairs_each_target=c6["denominator"]["paired_differences_each_target"],
            current_bank_pairs_and_stencils_pass=c6["current_bank_pairs_and_stencils_pass"],
            current_bank_pass=c6["current_bank_pass"],
            historical_original_matrices_recovered=historical["byte_identical_originals_recovered"],
            historical_curvature=historical["historical"],
            formal_c62a_issued=False,
        ),
        d3=previous["d3"], may_start_d3=all(previous["d3"].values()), restrictions=restrictions,
    )


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("directory", type=Path)
    print(json.dumps(close(cmd.parse_args().directory), indent=2, allow_nan=False))
