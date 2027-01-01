"""Reproduce M1 from the rebuilt bank, with no writes to publication inputs."""
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

CFG = Path("configs/research/route-b/v1961-first-parallel")
OLD = Path("docs/research-plan/route-ab/v1.9.6.1-audit/reanalysis")
QP = Path("results/research/route-b/v196-first-parallel/capacity")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cpu():
    use = resource.getrusage(resource.RUSAGE_CHILDREN)
    return use.ru_utime + use.ru_stime


def replay(out):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    cfg = CFG / "moments/protocol.json"
    assert digest(cfg) == "e6cf95a2dc62f98ad21b11235e3fa7f9dee95e34dd3d9afe5ae32bfc35e364d1"
    protocol = json.loads(cfg.read_bytes())
    for name, sha in protocol["pins"].items():
        assert digest(Path(name)) == sha, name
    for name, sha in json.loads((CFG / "protocol.json").read_bytes())["inputs_sha256"].items():
        assert digest(Path(name)) == sha, name
    out.mkdir(exist_ok=True, parents=True)
    jobs = {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for script, artifacts in (("moments", ["moments.csv", "moments.json"]),
                                  ("strength", ["strength.json"]), ("bounds", ["bounds.csv", "bounds.json"]),
                                  ("frontier", ["frontier.json"]), ("verify", ["verification.json"]),
                                  ("verify-exact", ["verification-exact.log"])):
            t0, start = time.monotonic(), cpu()
            if script.startswith("verify"):
                source = QP
                run = subprocess.check_output([sys.executable, "-B", str(QP / (script+".py")), str(QP)])
                (work / artifacts[0]).write_bytes(run)
            else:
                source = OLD
                path = shutil.copy(OLD / (script + ".py"), work)
                subprocess.run([sys.executable, "-B", path], check=True, stdout=subprocess.DEVNULL)
            hashes = {key: digest(work / key) for key in artifacts}
            for key, sha in hashes.items():
                assert sha == digest(source / key), (key, sha)
            jobs[script] = dict(identical=hashes, elapsed_s=time.monotonic()-t0, cpu_s=cpu()-start)
            print(script, jobs[script], flush=True)
    (out / "replay.json").write_text(json.dumps(jobs, indent=2) + "\n")


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
