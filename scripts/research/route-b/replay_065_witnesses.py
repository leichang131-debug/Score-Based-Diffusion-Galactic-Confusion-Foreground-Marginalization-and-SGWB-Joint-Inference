"""Directly re-evaluate paired observations, tails and scores from 06.5a arrays."""
from hashlib import sha256
import numpy as np
from scipy.special import ndtri
from tdcii_065_moment_audit import require


def close(actual, expected, label, relative=2e-10):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), f"Invalid {label}")
    scale = max(np.max(np.abs(a)), np.max(np.abs(b)), 1e-300)
    require(np.max(np.abs(a-b)) <= relative * scale, f"Changed {label}")


def verify_rng_block(record, center, dimension, source_count, root, roles):
    """Reproduce frozen development A innovations from their independent keys."""
    indices = range(record["draw_index_first"],record["draw_index_stop"])
    ordinal = center["ordinal"]
    require(record["ordinal"] == ordinal and record["source_count"] == source_count and indices,
            "Wrong phase or instrumental RNG block")
    def rng(role, i):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([root,roles[role],ordinal,i])))
    common = np.column_stack([rng("stationary",i).standard_normal(dimension) for i in indices])
    direct = np.stack([rng("matched_foreground",i).standard_normal((2,source_count))
                       for i in indices],axis=-1)/np.sqrt(2.)
    phase = np.column_stack([rng("random_phase",i).uniform(0.,2*np.pi,source_count) for i in indices])
    keys = {"stationary_innovations_sha256":common,"matched_gaussian_coefficient_sha256":direct,"phase_sha256":phase}
    for name,x in keys.items():
        require(record[name] == sha256(np.ascontiguousarray(x,dtype="<f8").tobytes()).hexdigest(),
                f"RNG digest mismatches independently regenerated {name}")


def replay_observation(path, report, windows, cases, draws, protocol_id, registry_id, config):
    """Recompute published summaries without invoking simulator or grouped model."""
    custody = report["custody"]
    require(custody["protocol_sha256"] == protocol_id and custody["registry_sha256"] == registry_id
            and custody["stream"] == "development_a" and custody["tensor"]
            and (not report["center"]["fixed_y_probe"] or custody["scores"] and custody["verify_fd"])
            and not custody["held_out_physical_confirmation_opened"], "Witness custody mismatch")
    require(custody["source_and_model_custody"]["source_ids_sha256"] == config["foreground"]["source_ids_sha256"],
            "Wrong verified source IDs")
    witness = path.parent / report["witness_file"]
    require(witness.parent == path.parent and witness.suffix == ".npz" and witness.stem == path.stem,
            "Unexpected witness name")
    require(sha256(witness.read_bytes()).hexdigest() == report["witness_sha256"], "Changed witness")
    thresholds = ndtri((1 + np.asarray(config["physical_runner"]["tail_probs"]))/2)
    with np.load(witness, allow_pickle=False) as data:
        raw = data["raw_GP"]
        expected_dim = config["layout"]["full_real_dimension"]
        require(raw.shape == (2,draws,expected_dim) and np.isfinite(raw).all(), "Wrong realized observation dimensions")
        require(sha256(np.ascontiguousarray(raw.transpose(0,2,1), dtype="<f8").tobytes()).hexdigest()
                == report["raw_GP_sha256"], "Realized observation disagreement")
        verify_rng_roles = config["physical_runner"]["root_roles"]
        root = config["physical_runner"]["stream_roots"]["development_a"]
        require(custody["stream_root"] == root, "Changed development A namespace")
        for block in report["draw_blocks"]:
            begin, end = block["draw_index_first"], block["draw_index_stop"]
            block_raw = np.ascontiguousarray(raw[:,begin:end,:].transpose(0,2,1), dtype="<f8")
            require(sha256(block_raw.tobytes()).hexdigest() == block["raw_pair_sha256"], "Wrong raw G/P block")
            verify_rng_block(block,report["center"],expected_dim,report["independent_source_count"],root,verify_rng_roles)
        for w in windows:
            record = report["windows"][w["id"]]
            key = w["id"]+"__"
            seen = data[key+"fixed_projections"]
            require(seen.shape == (2,draws,w["projection_count"]) and np.isfinite(seen).all(),
                    "Wrong realized projection dimensions")
            record["replayed_abs_projected_data"] = np.abs(seen)
            exceed = np.abs(seen[:,:,None,:]) > thresholds[None,None,:,None]
            joint = exceed[:,:,0,0] & exceed[:,:,0,1]
            require(np.array_equal(exceed, data[key+"tail_events"]) and
                    np.array_equal(exceed.sum(axis=1),record["tail_counts_by_law_prob_projection"]) and
                    np.array_equal(joint, data[key+"joint_tail_events"]) and
                    np.array_equal(joint.sum(axis=1), record["joint_tail_count_by_law"]),
                    "Tail receipts and numerical observations disagree")
            if custody["scores"]:
                teacher = data[key+"acc_ast__P_joint_score_teacher"]
                baseline = data[key+"acc_ast__D_score"]
                require(teacher.shape == (draws,) and baseline.shape == (2,draws) and
                        np.isfinite(teacher).all() and np.isfinite(baseline).all(), "Wrong directional teacher denominator")
            for name in cases:
                ratio = data[key+name+"_log_ratio"]
                require(ratio.shape == (2,draws) and np.isfinite(ratio).all(), "Wrong likelihood denominator")
                nll = -np.mean(ratio, axis=1)/w["dimension"]
                close(nll, record["mean_G_P_NLL_diff_per_dimension"][name], "Replayed dimension normalized NLL")
                if custody["scores"]:
                    score = data[key+"acc_ast__"+name+"_score"]
                    require(score.shape == (2,draws) and np.isfinite(score).all(), "Wrong score denominator")
                    risk_terms = (score[1]-teacher)**2 - (baseline[1]-teacher)**2
                    record.setdefault("replayed_P_acc_ast_score_squared_risk",{})[name] = float(risk_terms.mean())
            for direction, fd in report["fixed_y"].items():
                for name, recip in fd["windows"].get(w["id"],{}).items():
                    term = key+direction+"__"+name
                    comp = data[term+"__finite_difference"]
                    n_law = config["physical_runner"]["fd_observations_per_law"]
                    require(comp.shape == (2,2*n_law) and np.isfinite(comp).all(),
                            "Fixed-y witness lost probes or steps")
                    analytical = data[term][:,:n_law].ravel()
                    close(np.max(np.abs(analytical-comp[1])), recip["analytic_fine_max"],
                          "Replayed analytic vs finite-difference score")
                    close(np.max(np.abs(comp[0]-comp[1])), recip["coarse_fine_max"],
                          "Replayed two-step score")
