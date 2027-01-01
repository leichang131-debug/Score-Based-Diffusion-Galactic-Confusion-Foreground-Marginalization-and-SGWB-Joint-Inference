#!/usr/bin/env python3
"""Look for original C6.2a matrices and replay archived historical curvature."""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import file_digest
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import zipfile

import numpy as np

RESULT = Path("results/research/route-b")
PIN = "a8d9477ce28559d87c11a5fd910a20cc8d5d4ab85ce6bf190df064fa7a39b0ab"
SKIP_DIRS = {
    ".git", ".agents", ".codex", ".aws", ".python-runtimes", ".venv",
    "__pycache__", "node_modules", "site-packages", "environments", "external",
    "third_party", "venv", "lost+found",
}
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tgz", ".tar.gz")
SEALED_TAGS = ("sealed", "held-out", "held_out", "holdout", "reserved", "confirm", "development-b", "development_b")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def run(args):
    try:
        result = subprocess.run(args, text=True, capture_output=True, check=False, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None, ""
    return result.returncode, result.stdout


def manifests(search):
    names = set()
    result = {}
    for family, spec in search["families"].items():
        ledger = read(spec["manifest"])
        nodes = {row["index"]:row for row in ledger.get("nodes", [])}
        for node in search["nodes"]:
            expected_name = spec["file_template"].format(node=node)
            if family == "lc54":
                hash_value = ledger["dense_sha256"][node]
            else:
                require(nodes[node]["file"] == expected_name, "06.2 original filename disagrees")
                hash_value = nodes[node]["sha256"]
            require(len(hash_value) == 64, "Missing historical fingerprint")
            names.add(expected_name)
            result[(family, node)] = (hash_value, expected_name)
    require(len({v[0] for v in result.values()}) == len(result) == 6, "Repeated historical identity")
    return names, result


def scan(roots, search, manifests, names):
    sizes = set(search["size_bytes_candidates"])
    dimension = search["dimension"]
    expected = {v[0] for v in manifests.values()}
    name_substrings = ("covariance", "step062", "lc54", "lc5.4", "c6.2a", "v062")
    archive_limit = 20 * 1024 ** 3
    index = {}
    archives = []
    metadata = {}
    path_hashes = {}
    serial = dict.fromkeys(roots, 0)
    known_replay_files = {search["reconstruction_basename"].format(family=family, node=node)
                          for family, node in manifests}

    def add_file(alias, root, path):
        fpr = digest(path)
        known_replay = path.parent.name == "work" and path.parent.parent.name == "c6v1961"
        evidence_name = path.name in names or (known_replay and path.name in known_replay_files)
        serial[alias] += 1
        shown = (f"{alias}/{path.relative_to(root).as_posix()}" if evidence_name or fpr in expected
                 else f"{alias}/candidate-{serial[alias]:04d}")
        path_hashes[path] = fpr
        index[shown] = dict(sha256=fpr, original_basename=path.name in names, matches_original=fpr in expected)

    def archive_members(path, alias, root):
        shown = f"{alias}/{path.relative_to(root).as_posix()}"
        if not path.name.lower().endswith(".zip"):
            # tar -tf is a metadata-only listing. No file extraction.
            rc, stdout = run(["tar", "-tf", str(path)])
            matches = [str(PurePosixPath(m)) for m in stdout.splitlines()
                       if PurePosixPath(m).name in names]
            archives.append(dict(archive=shown, returncode=rc, original_basenames=matches, checked_sha256=[]))
            return
        candidates = []
        try:
            with zipfile.ZipFile(path) as package:
                for member in package.infolist():
                    nested = PurePosixPath(member.filename)
                    if any(s in nested.as_posix().lower() for s in SEALED_TAGS):
                        continue
                    if nested.name not in names or member.file_size not in sizes:
                        continue
                    with package.open(member) as f:
                        match = file_digest(f, "sha256").hexdigest()
                    candidates.append(dict(member=member.filename, sha256=match,
                                           matches_original=match in expected))
        except (OSError, zipfile.BadZipFile):
            archives.append(dict(archive=shown, unreadable=True, checked_sha256=candidates))
        else:
            archives.append(dict(archive=shown, unreadable=False, checked_sha256=candidates))

    for alias, root in roots.items():
        if not root.is_dir():
            metadata[alias] = dict(searched=False, directory_errors=0, file_errors=0)
            continue
        status = dict(searched=True, directory_errors=0, file_errors=0)

        def onerror(_):
            status["directory_errors"] += 1

        for root_dir, folders, filenames in os.walk(root, topdown=True, onerror=onerror,
                                                    followlinks=False):
            folders[:] = sorted(f for f in folders if f not in SKIP_DIRS and
                                not any(t in f.lower() for t in SEALED_TAGS))
            current = Path(root_dir)
            for name in sorted(filenames):
                lowered = name.lower()
                path = current / name
                if any(t in lowered for t in SEALED_TAGS):
                    continue
                candidate = name in names or lowered.endswith(".npy")
                archive = lowered.endswith(ARCHIVE_SUFFIXES) and any(x in lowered for x in name_substrings)
                if not (candidate or archive):
                    continue
                try:
                    info = path.stat(follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    if archive:
                        if info.st_size <= archive_limit:
                            archive_members(path, alias, root)
                        continue
                    if name not in names and info.st_size not in sizes:
                        continue
                    # A different NumPy header representation cannot have the original hash.
                    # Check the shape and dtype of aliases before spending time on full-file SHA-256.
                    if name not in names:
                        array = np.load(path, mmap_mode="r", allow_pickle=False)
                        relevant = array.shape == (dimension, dimension) and str(array.dtype) == search["dtype"]
                        del array
                        if not relevant:
                            continue
                    add_file(alias, root, path)
                except (OSError, ValueError):
                    status["file_errors"] += 1
        metadata[alias] = status
    return index, archives, path_hashes, metadata


def backup_availability(names, socket_path):
    git, files = run(["git", "ls-files", "--", *[f":(glob)**/{n}" for n in sorted(names)]])
    rc, snap = run(["tmutil", "listlocalsnapshots", "/"])
    settings, result = run(["tmutil", "destinationinfo"])
    configured = "Name" in result and "ID" in result if settings == 0 else None
    try:
        control = stat.S_ISSOCK(socket_path.stat().st_mode)
    except FileNotFoundError:
        control = False
    if control:
        ctrl_rc, _ = run(["ssh", "-S", str(socket_path), "-O", "check", "taiji-a800"])
    else:
        ctrl_rc = None
    return dict(
        git_tracked_file_query_exit=git,
        git_tracked_original_named_files=files.splitlines(),
        time_machine_snapshot_query_exit=rc,
        time_machine_local_snapshot_count=sum("com.apple.TimeMachine" in x for x in snap.splitlines()),
        time_machine_destination_query_exit=settings,
        time_machine_local_destination_visible=configured,
        time_machine_destination_status=("configured" if configured else
                                         "no_destinations" if "No destinations configured" in result else
                                         "none_or_unavailable"),
        named_a800_socket_present=control,
        named_a800_control_check_exit=ctrl_rc,
        remote_matrix_search_performed=False,
    )


def identity(protocol, roots, reconstructions, socket_path):
    search = protocol["search"]
    names, expected = manifests(search)
    previous = read(RESULT / "v1961-first-parallel/cache/history-identity.json")["nodes"]
    index, archives, all_paths, local = scan(roots, search, expected, names)
    rows = []
    for (family, node), (expected_hash, original_name) in expected.items():
        path = reconstructions / search["reconstruction_basename"].format(family=family, node=node)
        archived = previous[family][str(node)]
        require(archived["expected"] == expected_hash, "Original manifest identity disagrees with prior receipt")
        actual = (all_paths.get(path) or digest(path)) if path.is_file() else None
        require(actual is None or archived["actual"] == actual, "Prior reconstruction bytes changed")
        local_matches = sorted(label for label, r in index.items() if r["sha256"] == expected_hash)
        archive_matches = [f"{archive['archive']}::{item['member']}"
                           for archive in archives for item in archive.get("checked_sha256", [])
                           if item["sha256"] == expected_hash]
        rows.append(dict(family=family, node=node, registered_original_basename=original_name,
                         expected_sha256=expected_hash, reconstruction_sha256=actual,
                         reconstruction_matches_original=actual == expected_hash,
                         local_byte_exact_matches=local_matches, archive_byte_exact_matches=archive_matches))
    return dict(rows=rows, local_search=local, candidates=index, archive_metadata=archives,
                backup_availability=backup_availability(names, socket_path),
                rehashed_prior_reconstructions=sum(r["reconstruction_sha256"] is not None for r in rows),
                prior_reconstruction_original_matches=sum(r["reconstruction_matches_original"] for r in rows),
                originals_recovered=sum(bool(r["local_byte_exact_matches"] or
                                             r["archive_byte_exact_matches"]) for r in rows),
                formal_history_gate_issued=False)


def stencil(panel, indices, column, step):
    left, center, right = (Fraction(float(panel[i][column])) for i in indices)
    return (left - 2 * center + right) / step ** 2


def budget(ref, baseline_lu, legacy, candidate, cut, denominator):
    errors = [abs(x - ref) / denominator for x in (legacy, baseline_lu, candidate)]
    combined = sum(errors)
    return dict(legacy_abs=float(errors[0]), lu_abs=float(errors[1]), compared_abs=float(errors[2]),
                compared_signed=float((candidate - ref) / denominator), total=float(combined),
                within_unchanged_gate=combined <= cut)


def analyse_curvature(spec):
    with np.load(RESULT / "v193-step062/solver-witness.npz", allow_pickle=False) as witness:
        direct = witness["f395-0__dense__relative_cholesky"]
        direct_lu = witness["f395-0__dense__relative_lu"]
        nearest, steps = witness["near"], witness["steps"]
    with np.load(RESULT / "p66-tdcii-lc54/curvature.npz", allow_pickle=False) as witness:
        legacy = witness["full_stable_reference"]
    archived = [json.loads(line)["value"]["D"] for line in
                (RESULT / "v196-first-parallel/cache/raw/nodes.jsonl").read_text().splitlines()]
    r8_receipt = read(RESULT / "v1961-d2-round8/cache/receipt.json")
    r8 = {node["node"]:node["normalized_D"] for node in r8_receipt["nodes"]}
    legacy_centered = read(RESULT / "v1961-first-parallel/cache/centered.json")["rows"]["current"]["nodes"]
    r7_curves = read(RESULT / "v1961-d2-round7/cache/receipt.json")["open_engineering_panel"]["curvature"]
    direction, level, observation = spec["index"]
    target_nodes = tuple(spec["node_ids"])
    h = Fraction(spec["step"])
    cut = Fraction(str(spec["limit"]))
    require(nearest.shape == (spec["directions"], spec["steps"], 2), "Original stencil roster changed")
    require(target_nodes == (int(nearest[direction, level, 0]), 0, int(nearest[direction, level, 1]))
            and h == Fraction(float(steps[level])), "Original stress stencil identity changed")
    original, r8_rows = [], []
    for axis, row in enumerate(nearest):
        for step_index, (left, right) in enumerate(row):
            ids = (int(left), 0, int(right))
            step = Fraction(float(steps[step_index]))
            for col in range(spec["historical_columns"]):
                ref, lu, orig, old = [
                    stencil(panel, ids, col, step) for panel in (direct, direct_lu, legacy, archived)
                ]
                denominator = max(1, abs(ref))
                original.append(dict(direction=axis, step_index=step_index, observation=col,
                                     **budget(ref, lu, orig, old, cut, denominator)))
                if axis != direction or step_index != level:
                    continue
                current = stencil(r8, ids, col, h)
                r8_rows.append(dict(observation=col, curvature=float(current),
                                    **budget(ref, lu, orig, current, cut, denominator)))
    largest = max(original, key=lambda row:row["total"])
    certificate = dict(n=len(original),
                       exceeds=sum(not row["within_unchanged_gate"] for row in original),
                       max_original_budget=largest["total"],
                       max_row=[largest["direction"], largest["step_index"], largest["observation"]])
    require(certificate == r8_receipt["original_historical_templates"],
            "Archived historical original result changed")
    stress = r8_rows[observation]
    stress_r7 = r7_curves["delta_cholesky"]["columns"][observation]
    centered_ref = {0: np.zeros(len(direct[0]))}
    for node in target_nodes[::2]:
        centered_ref[node] = legacy_centered[str(node)]["relative_chol"]
    ref, lu, orig, old, new, center = [
        stencil(panel, target_nodes, observation, h)
        for panel in (direct, direct_lu, legacy, archived, r8, centered_ref)
    ]
    denominator = max(1, abs(ref))
    spent = (abs(lu-ref) + abs(orig-ref)) / denominator
    allowance = cut - spent
    require(allowance > 0, "No remaining original cross-bank budget")
    exact = dict(
        lc54_relative_curvature=float(orig), step062_cholesky_curvature=float(ref),
        step062_lu_curvature=float(lu), current_direct_curvature=float(old),
        r8_node_local_curvature=float(new), r6_centered_diagnostic_curvature=float(center),
        r8_differential_curvature_vs_current_direct=float(new-old),
        curvature_denominator=float(denominator),
        remaining_cross_bank_scaled_curvature_budget=float(allowance),
        equivalent_centered_likelihood_difference_budget_nat=float(allowance * denominator * h**2),
        original_target=largest, r8_target=stress, r7_centered_target=stress_r7,
    )
    return dict(original_historical_templates=certificate, targeted_stencil=exact,
                original_rows=original, r8_open_template_rows=r8_rows,
                r8_open_template_exceeds=sum(not x["within_unchanged_gate"] for x in r8_rows),
                existing_historical_failure_retained=True,
                formal_history_gate_issued=False)


def write(path, evidence):
    with path.open("x") as out:
        json.dump(evidence, out, indent=2, allow_nan=False)
        out.write("\n")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--protocol", type=Path, required=True)
    args.add_argument("--curvature-output", type=Path)
    args.add_argument("--identity-output", type=Path)
    args.add_argument("--reconstructions", type=Path)
    args.add_argument("--scratch", type=Path, default=Path("/private/tmp"))
    args.add_argument("--project", type=Path, default=Path.cwd().resolve().parent)
    args.add_argument("--codex", type=Path, default=Path.home() / "Documents/Codex")
    args.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    args.add_argument("--control-socket", type=Path, default=Path("/tmp/tdcii-a800-leichang.sock"))
    options = args.parse_args()
    require(options.curvature_output or options.identity_output, "Select a receipt to produce")
    require(not options.identity_output or options.reconstructions, "Supply the reconstruction path")
    protocol_hash = digest(options.protocol)
    require(protocol_hash == PIN, "Historical trace protocol pin changed")
    protocol = read(options.protocol)
    for path, fpr in protocol["frozen_inputs_sha256"].items():
        require(digest(path) == fpr, f"Frozen evidence changed: {path}")
    common = dict(protocol_sha256=protocol_hash, implementation_sha256=digest(__file__),
                  restrictions=protocol["scope"])
    if options.curvature_output:
        write(options.curvature_output,
              dict(**common, curvature=analyse_curvature(protocol["curvature"])))
    if options.identity_output:
        roots = {alias:getattr(options, alias).resolve() for alias in protocol["search"]["local_roots"]}
        write(options.identity_output,
              dict(**common, checked_utc=datetime.now(timezone.utc).isoformat(),
                   identity=identity(protocol, roots, options.reconstructions.resolve(),
                                     options.control_socket)))


if __name__ == "__main__":
    main()
