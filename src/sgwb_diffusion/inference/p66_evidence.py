"""Hash-bound verification receipts and registered P6.6 random streams."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


SCHEMA = "tdcii-p66-verification-v1"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write_receipt(path, payload):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def stream_keys(master_seed, purpose, binding, count=4):
    """Derive stable SeedSequence entropy without Python's process-specific hash."""
    if type(master_seed) is not int or not 0 <= master_seed < 2**128:
        raise ValueError("P6.6 master seed must be an integer in [0, 2**128)")
    raw = json.dumps(["tdcii-p66-rng-v1", purpose, binding], sort_keys=True).encode()
    material = sha256(raw).digest()
    namespace = [int.from_bytes(material[i:i+4], "big") for i in range(0, len(material), 4)]
    return [[master_seed, *namespace, i] for i in range(count)]


def run_streams(plan_path, stage, name, target_sha, proposal_sha):
    plan = read(plan_path)
    binding = dict(attempt=plan["attempt"], target_sha256=target_sha,
                   proposal_sha256=proposal_sha)
    if (plan["version"] != 1 or not isinstance(binding["attempt"], str)
            or not binding["attempt"].strip() or
            any(plan[key] != value for key, value in binding.items())):
        raise ValueError("RNG plan does not identify the frozen attempt, target and proposal")
    confirmation = plan["confirmation"]
    if not isinstance(confirmation, dict) or len(confirmation) < 2 or any(
            not key.startswith("confirm-") for key in confirmation):
        raise ValueError("Register at least two named confirmation streams (confirm-...)")
    seeds = {"proposal-fit": plan["proposal_fit"], "pilot": plan["pilot"],
             "production": plan["production"], **confirmation}
    if any(type(seed) is not int or not 0 <= seed < 2**128 for seed in seeds.values()):
        raise ValueError("Invalid registered P6.6 master seed")
    if len(set(seeds.values())) != len(seeds):
        raise ValueError("P6.6 masters must be distinct across stages and confirmations")
    purpose = "pilot" if stage == "pilot" else name
    if purpose not in ({"pilot"} if stage == "pilot" else {"production", *confirmation}):
        raise ValueError("Requested RNG stream is not registered for this stage")
    return dict(plan_sha256=digest(plan_path), attempt=plan["attempt"], purpose=purpose,
                master_seed=seeds[purpose],
                initialization_keys=stream_keys(seeds[purpose], [purpose, "initialization"], binding),
                transition_keys=stream_keys(seeds[purpose], [purpose, "transition"], binding))


def require_receipt(audit_path, checkpoint=None, *, receipt_path=None):
    """Fail closed when the independently issued result is absent or stale."""
    audit_path = Path(audit_path)
    checkpoint = checkpoint or audit_path.with_name("checkpoint.npz")
    receipt_path = receipt_path or audit_path.with_name("verification-receipt.json")
    if not receipt_path.is_file():
        raise ValueError(f"Missing independent verification receipt for {audit_path}")
    report = read(audit_path)
    receipt = read(receipt_path)
    expected = dict(schema=SCHEMA, audit_sha256=digest(audit_path),
                    checkpoint_sha256=digest(checkpoint), identity=report["identity"],
                    stage=report["identity"]["stage"], passed=report["passed"],
                    extend_eligible=report["extend_eligible"], steps=report["steps"],
                    calls=report["calls"], wall_seconds=report["wall_seconds"])
    if (any(receipt.get(key) != value for key, value in expected.items())
            or report["checkpoint_sha256"] != expected["checkpoint_sha256"]):
        raise ValueError(f"Stale or inconsistent verification receipt for {audit_path}")
    root = Path(__file__).resolve().parents[3]
    verifier = root / "scripts/research/route-b/verify-tdcii-p66-retry.py"
    if (receipt.get("verifier_sha256") != digest(verifier)
            or receipt.get("receipt_interface_sha256") != digest(Path(__file__))):
        raise ValueError(f"Reissue receipt with the current independent verifier: {audit_path}")
    return receipt
