"""Independently combine the R8 synthetic, open-matrix and inherited D3 receipts."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy

SCRIPTS = Path(__file__).resolve().parent
CFG = Path("configs/research/route-b/v1961-d2-round8")
PREVIOUS = Path("results/research/route-b/v1961-d2-round7")


def main(folder):
    verify = runpy.run_path(str(SCRIPTS / "verify-tdcii-v1961-d2-r8-selection.py"))
    pin, ensure = verify["pin"], verify["ensure"]
    protocol = json.loads((CFG / "protocol.json").read_text())
    prior = runpy.run_path(str(SCRIPTS / "close-tdcii-v1961-d2-round7.py"))
    old = json.loads((PREVIOUS / "closeout.json").read_text())
    archive = json.loads((folder / "archive/replay.json").read_text())
    c6 = json.loads((folder / "cache/receipt.json").read_text())
    ensure(archive["protocol_sha256"] == pin(CFG / "archive/protocol.json"), "Archive protocol")
    ensure(c6["protocol_sha256"] == pin(CFG / "cache/protocol.json"), "C6 protocol")
    ensure(archive["parent_sha256"] == c6["parent_protocol_sha256"] ==
           pin(CFG / "protocol.json"), "Cross-phase protocol")
    ensure(archive["trajectories_sha256"] == pin(folder / "archive/trajectories.json.gz"),
           "Archived trajectories")
    ensure(archive["rerun_exact"] and archive["archived_adam_ema_updates"] == 1872
           and not archive["actual_new_candidates_opened"] and archive["all_physical_streams_sealed"],
           "Unverified archive replay")
    ensure(not c6["formal_c6_2a_issued"] and not c6["full_panel_started"] and
           not c6["held_streams_opened"], "C6 campaign exceeded admitted domain")
    ensure(c6["original_historical_templates"] ==
           old["c6_2a"]["original_historical_templates"], "Historical C6 result changed")
    replay_check = runpy.run_path(str(SCRIPTS / "verify-tdcii-v1961-d2-r8-replay.py"))
    ensure(replay_check["verify"](folder / "archive") ==
           json.loads((folder / "archive/verification.json").read_text()), "Archive verification")
    passed = verify["audit"](folder / "d2")
    ensure(passed == json.loads((folder / "d2/selection-audit.json").read_text()),
           "Selection verification")
    working_dir = folder / "d2"
    engineering_check = runpy.run_path(str(SCRIPTS / "verify-tdcii-v1961-d2-r8-engineering.py"))
    ensure(engineering_check["audit"](working_dir) ==
           json.loads((working_dir / "engineering-audit.json").read_text()), "Engineering verification")
    supplement = engineering_check["verify_supplement"](working_dir)
    with TemporaryDirectory() as tmp:
        result = Path(tmp) / "verification.json"
        prior["run"]("verify-tdcii-v1961-r8-c6.py", "--protocol", CFG / "cache/protocol.json",
                     "--parent", CFG / "protocol.json", "--receipt", folder / "cache/receipt.json",
                     "--runner", SCRIPTS / "audit-tdcii-v1961-r8-c6.py", "--out", result)
        ensure(result.read_bytes() == (folder / "cache/verification.json").read_bytes(),
               "C6 verification")
    d3 = dict(old["d3"], independent_synthetic_candidate_confirmed=passed["confirmation_passed"])
    ensure(list(d3) == protocol["d3_gates"], "D3 roster")
    ensure(prior["audit"](PREVIOUS) == old, "Historical closeout changed")
    ensure(old["restrictions"] == protocol["restrictions"], "Stream restrictions changed")
    return {
        "schema": "tdcii-v1961-d2-r8-closeout-v1",
        "base_git": protocol["base_git"],
        "protocol_sha256": pin(CFG / "protocol.json"),
        "receipt_sha256": {
            name: pin(folder / name) for name in
            ("archive/replay.json", "d2/decision.json", "d2/selection-audit.json",
             "cache/receipt.json", "cache/verification.json", "d2/engineering-supplement.json")
        },
        "distinct_restart_check": supplement,
        "replay_updates": archive["archived_adam_ema_updates"],
        "development_updates": passed["development_updates"],
        "locked": passed["locked"],
        "confirmation_updates": passed["confirmation_updates"],
        "confirmation_passed": passed["confirmation_passed"],
        "formal_c6_2a_issued": c6["formal_c6_2a_issued"],
        "d3": d3,
        "may_start_d3": all(d3.values()),
        "restrictions": protocol["restrictions"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(main(parser.parse_args().directory), indent=2, allow_nan=False))
