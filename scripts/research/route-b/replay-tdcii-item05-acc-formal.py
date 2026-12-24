#!/usr/bin/env python3
"""Replay the registered ACC formal budget using the pinned independent verifier."""
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from tdcii_budget_data import require, sha


def main():
    runner = import_module("run-tdcii-item05-acc-formal")
    verifier = import_module("verify-tdcii-item05-acc-formal")
    registered = runner.register
    source = Path(__file__).resolve().relative_to(Path.cwd())
    runner.qualification.published(source)

    def verifier_registration():
        cfg, commit, base = registered()
        require(cfg["pinned_sha256"][str(source.with_name("verify-tdcii-item05-acc-formal.py"))]
                == sha(verifier.__file__), "Verifier differs from the registered source")
        require(cfg["new_confirmation_roots"] is None and not cfg["confirmation_streams_opened"],
                "Unexpected confirmation authorization")
        # The verifier reads the legacy nested stream nomenclature. The on-disk
        # registry and its hash still bind the original flat production master.
        return {**cfg, "streams": {"production_master": cfg["production_master"]}}, commit, base

    with patch.object(runner, "register", verifier_registration):
        verifier.main()


if __name__ == "__main__":
    main()
