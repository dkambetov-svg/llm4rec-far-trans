"""Read-only, standard-library analysis of the three archived HW3 runs.

Only aggregate statistics and collision-checked six-character user prefixes leave
this module.  No archive text, model output, asset identifier, or path is copied
into a report or diagnostic.

Usage: python hw3/analyze.py outputs/kaggle_hw3 [--data-dir /path/to/FAR-Trans]
Reports default to hw3/results/analysis.json and analysis.md. Source CSV files
are discovered via --data-dir, FAR_TRANS_DATA_DIR, data/FAR-Trans or the sibling
data/FAR-Trans folder; missing or hash-mismatched CSVs yield explicitly unknown
historical fractions and hit ranks, not invented zeros.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile

try:
    from .analyze_support import compare_ruslan, load_source_data, render_markdown
except ImportError:
    from analyze_support import compare_ruslan, load_source_data, render_markdown


BASELINES = ("popularity", "cbf", "latest_buy", "latest_buy_or_sell",
             "candidate_order_first10")
ARMS = {
    "mixed": ("hw3_mixed", "llmrank", "mixed"),
    "split": ("hw3_split", "llmrank_split", "split_semantic"),
    "neutral": ("hw3_split_neutral", "llmrank_split_neutral", "split_neutral"),
}


def _require(condition):
    if not condition:
        raise ValueError("ARCHIVE_VALIDATION_FAILED")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result)
        result[key] = value
    return result


def _json(text):
    return json.loads(text, object_pairs_hook=_pairs)


def _read(path):
    return _json(path.read_text(encoding="utf-8"))


def _lines(path):
    return [_json(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value))
    return float(value)


def _count(value):
    _require(type(value) is int and value >= 0)
    return value


def _optional_count(mapping, key):
    return _count(mapping[key]) if mapping.get(key) is not None else None


def _mean(values):
    return math.fsum(values) / len(values) if values else 0.0


def _close(left, right):
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)


def _outputs(root):
    for path in (root / "outputs", root / "project/far-trans-llm/outputs"):
        if all((path / spec[0]).is_dir() for spec in ARMS.values()):
            return path
    raise ValueError("ARCHIVE_VALIDATION_FAILED")


def _user_map(rows, users):
    result = {}
    _require(isinstance(rows, list))
    for row in rows:
        _require(isinstance(row, dict))
        uid = row.get("user_id")
        _require(isinstance(uid, str) and uid in users and uid not in result)
        result[uid] = row
    _require(set(result) == set(users))
    return result


def _load_arm(directory, method):
    manifest = _read(directory / "run_manifest.json")
    users = manifest["users"]
    _require(isinstance(users, list) and users and
             all(isinstance(uid, str) and len(uid) > 6 for uid in users))
    _require(len(users) == len(set(users)))
    _require(manifest.get("method", method) == method)
    methods = set(BASELINES) | {method}
    metrics = _read(directory / "metrics.json")
    _require(isinstance(metrics, dict) and set(metrics) == methods)
    per_user = {name: {} for name in methods}
    rows = _read(directory / "per_user.json")
    _require(isinstance(rows, list))
    for row in rows:
        uid, name = row["user_id"], row["method"]
        _require(name in methods and uid in users and uid not in per_user[name])
        relevant = _count(row["relevant_count"])
        score = _number(row["ndcg_at_10"])
        _require(0 <= score <= 1 and (relevant > 0 or score == 0))
        per_user[name][uid] = (relevant, score)
    for name in methods:
        _require(set(per_user[name]) == set(users))
    truth_counts = {uid: per_user[method][uid][0] for uid in users}
    summary = {}
    for name in methods:
        _require(all(per_user[name][uid][0] == truth_counts[uid] for uid in users))
        nonempty = [per_user[name][uid][1] for uid in users if truth_counts[uid]]
        all_scores = [per_user[name][uid][1] for uid in users]
        metric = metrics[name]
        _require(_count(metric["users"]) == len(users))
        _require(_count(metric["nonempty_truth_users"]) == len(nonempty))
        _require(_count(metric["empty_truth_users"]) == len(users) - len(nonempty))
        _require(_close(_number(metric["ndcg_at_10"]), _mean(all_scores)))
        _require(_close(_number(metric["ndcg_at_10_nonempty"]), _mean(nonempty)))
        summary[name] = {"method": name, "users": len(users),
                         "nonempty_users": len(nonempty),
                         "ndcg_all": _mean(all_scores),
                         "ndcg_nonempty": _mean(nonempty)}
    predictions = {name: {uid: {} for uid in users} for name in methods}
    with (directory / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require(reader.fieldnames is not None and
                 len(reader.fieldnames) == len(set(reader.fieldnames)) and
                 {"method", "user_id", "rank", "ISIN"} <= set(reader.fieldnames))
        for row in reader:
            name, uid = row["method"], row["user_id"]
            _require(name in methods and uid in users)
            rank = int(row["rank"])
            _require(1 <= rank <= 10 and rank not in predictions[name][uid])
            asset = row["ISIN"]
            _require(isinstance(asset, str) and bool(asset))
            predictions[name][uid][rank] = asset
    for name in methods:
        for uid in users:
            ranking = predictions[name][uid]
            _require(set(ranking) == set(range(1, 11)))
            _require(len(set(ranking.values())) == 10)
            predictions[name][uid] = [ranking[i] for i in range(1, 11)]
    responses = _user_map(_lines(directory / "final_responses.jsonl"), users)
    for row in responses.values():
        _require(type(row.get("fallback")) is bool)
        _require(row.get("error") is None or isinstance(row["error"], str))
    failures = manifest.get("failures", [])
    _require(isinstance(failures, list))
    _require(all(isinstance(row, dict) and row.get("user_id") in users
                 for row in failures))
    _require(len({row["user_id"] for row in failures}) == len(failures))
    return {"manifest": manifest, "users": users, "truth_counts": truth_counts,
            "summary": summary, "per_user": per_user, "predictions": predictions,
            "responses": responses, "directory": directory, "method": method}


def _error_class(error):
    if "ISIN outside candidate set" in error:
        return "outside_candidates"
    if "Duplicate ISINs" in error:
        return "duplicates"
    if "Expected exactly ten string ISINs" in error:
        return "wrong_length"
    if "No JSON array found" in error or "Malformed JSON array" in error:
        return "no_json"
    return "other"


def _array(text):
    """Find a JSON array inside an optional prose/Markdown wrapper."""
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character == "[":
            try:
                value, _ = decoder.raw_decode(text[index:])
            except ValueError:
                continue
            if isinstance(value, list):
                return value
    return None


def _candidates(path, users):
    if not path.is_file():
        return {}
    result = {}
    for row in _lines(path):
        uid = row["user_id"]
        _require(uid in users and uid not in result)
        assets = row.get("candidate_assets")
        if assets is None:
            prompt = row.get("prompt")
            _require(isinstance(prompt, str))
            payload = None
            decoder = json.JSONDecoder()
            for index, character in enumerate(prompt):
                if character == "{":
                    try:
                        candidate, _ = decoder.raw_decode(prompt[index:])
                    except ValueError:
                        continue
                    if isinstance(candidate, dict) and "candidate_assets" in candidate:
                        payload = candidate
                        break
            _require(payload is not None)
            assets = payload["candidate_assets"]
        _require(isinstance(assets, list))
        strings = [asset.get("ISIN") if isinstance(asset, dict) else asset
                   for asset in assets]
        _require(all(isinstance(asset, str) and asset for asset in strings))
        _require(len(strings) == len(set(strings)))
        result[uid] = set(strings)
    return result


def _invalid(arm, candidates, source_data, nonempty):
    responses = arm["responses"]
    errors = dict.fromkeys(("outside_candidates", "duplicates", "wrong_length",
                            "no_json", "other"), 0)
    outside = []
    for uid, response in responses.items():
        if response.get("error"):
            kind = _error_class(response["error"])
            errors[kind] += 1
            if kind == "outside_candidates":
                outside.append(uid)
    foreign_total = historical_total = 0
    candidates_covered = parsed_covered = history_covered = 0
    for uid in outside:
        if uid not in candidates:
            continue
        candidates_covered += 1
        array = _array(responses[uid].get("raw_response"))
        if array is None:
            continue
        parsed_covered += 1
        foreign = {asset for asset in array if isinstance(asset, str)} - candidates[uid]
        foreign_total += len(foreign)
        history = source_data.get("history", {}) if source_data is not None else {}
        if source_data is not None:
            history_covered += 1
            # Like truth, starter history is sparse: an absent entry means zero
            # observed pre-cutoff buys, not unknown source-data coverage.
            historical_total += sum(history.get(uid, {}).get(asset, 0) > 0 for asset in foreign)
    foreign_complete = parsed_covered == len(outside)
    history_complete = foreign_complete and source_data is not None and history_covered == len(outside)
    runtime = arm["manifest"].get("runtime", {})
    return {
        "raw_invalid_count": _optional_count(runtime, "raw_invalid_count"),
        "parse_repair_count": _optional_count(runtime, "parse_repair_count"),
        "fallback_count": sum(row["fallback"] for row in responses.values()),
        "failure_count": len(arm["manifest"].get("failures", [])),
        "errors": errors,
        "nonempty_fallback_count": sum(responses[uid]["fallback"] for uid in nonempty),
        "outside_candidate_history": {
            "foreign_isins": foreign_total if foreign_complete else None,
            "historical_foreign_isins": historical_total if history_complete else None,
            "fraction": historical_total / foreign_total
            if history_complete and foreign_total else None,
            "outside_responses": len(outside),
            "candidate_covered_responses": candidates_covered,
            "parsed_covered_responses": parsed_covered,
            "history_covered_responses": history_covered,
        },
    }


def _timing(arm):
    runtime = arm["manifest"].get("runtime", {})
    path = arm["directory"] / "generations.jsonl"
    seconds = None
    new_count = cache_hits = None
    if path.is_file():
        values = []
        new_count = cache_hits = 0
        for row in _lines(path):
            _require(type(row.get("cache_hit")) is bool)
            if row["cache_hit"] is False:
                new_count += 1
                elapsed = _number(row["response"]["seconds"])
                _require(elapsed >= 0)
                values.append(elapsed)
            else:
                cache_hits += 1
        seconds = math.fsum(values)
    path = arm["directory"] / "run_timing.json"
    saved = _read(path) if path.is_file() else None
    if saved is not None:
        _require(saved.get("exit_code") in (None, 0))
    wall = _number(saved["wall_seconds"]) if saved is not None else None
    _require(wall is None or wall >= 0)
    return {"new_call_count": new_count if new_count is not None else _optional_count(runtime, "new_calls"),
            "cache_hits": cache_hits if cache_hits is not None else _optional_count(runtime, "cache_hits"),
            "generation_seconds": seconds, "wall_seconds": wall}


def _paired_stats(differences):
    return {"users": len(differences), "mean_difference": _mean(differences),
            "positive": sum(value > 0 for value in differences),
            "zero": sum(value == 0 for value in differences),
            "negative": sum(value < 0 for value in differences)}


def _analyze(root, source_data):
    outputs = _outputs(Path(root))
    arms = {name: _load_arm(outputs / directory, method)
            for name, (directory, method, _) in ARMS.items()}
    reference = arms["mixed"]
    users = sorted(reference["users"])
    _require(len({uid[:6] for uid in users}) == len(users))
    counts = reference["truth_counts"]
    for arm in arms.values():
        _require(set(arm["users"]) == set(users) and arm["truth_counts"] == counts)
        for key in ("cutoff", "end_exclusive", "data_sha256"):
            _require(arm["manifest"].get(key) == reference["manifest"].get(key))
        for method in BASELINES:
            _require(arm["per_user"][method] == reference["per_user"][method])
            _require(arm["predictions"][method] == reference["predictions"][method])
    nonempty = [uid for uid in users if counts[uid] > 0]
    warnings = []
    if len(users) != 100 or len(nonempty) != 11:
        warnings.append("COHORT_DIFFERS_FROM_EXPECTED_100_11")
    if source_data is None:
        warnings.append("SOURCE_DATA_UNAVAILABLE_OR_UNVERIFIED")
    else:
        _require(isinstance(source_data, dict) and
                 all(key in source_data for key in ("truth", "history", "eligible_assets")))
        for uid in users:
            # The authoritative loader returns a sparse mapping: no entry means
            # no eligible Buy in the evaluation window, not missing coverage.
            truth = source_data["truth"].get(uid, set())
            _require(len(truth) == counts[uid])
            _require(set(truth) <= set(source_data["eligible_assets"]))
    summary = [reference["summary"][method] for method in BASELINES]
    summary.extend(arms[name]["summary"][spec[1]] for name, spec in ARMS.items())
    invalid, coverage, timing, statuses, scores = {}, {}, {}, {}, {}
    for name, arm in arms.items():
        candidates = _candidates(outputs / "hw3/prepare" / ARMS[name][2] /
                                 "ranker_prompts.jsonl", users)
        if set(candidates) != set(users):
            warnings.append("ARCHIVED_CANDIDATES_INCOMPLETE_" + name.upper())
        invalid[name] = _invalid(arm, candidates, source_data, nonempty)
        timing[name] = _timing(arm)
        statuses[name] = {
            uid: "fallback" if row["fallback"] else "invalid" if row.get("error") else "valid"
            for uid, row in arm["responses"].items()}
        scores[name] = {uid: arm["per_user"][arm["method"]][uid][1] for uid in users}
        same = {uid for uid in users if arm["predictions"][arm["method"]][uid] ==
                arm["predictions"]["candidate_order_first10"][uid]}
        valid = {uid for uid in users if statuses[name][uid] == "valid"}
        coverage[name] = {
            "users": len(users), "same_candidate_top10_count": len(same),
            "same_candidate_top10_fraction": len(same) / len(users),
            "valid_users": len(valid), "valid_same_candidate_top10_count": len(valid & same),
            "valid_same_candidate_top10_fraction": len(valid & same) / len(valid) if valid else None,
        }
    nonempty_rows = [dict(user=uid[:6], **{
        name: {"status": statuses[name][uid], "ndcg": scores[name][uid]}
        for name in ARMS}) for uid in nonempty]
    paired = {}
    for before, after in (("mixed", "split"), ("split", "neutral")):
        changed = []
        for uid in nonempty:
            if scores[before][uid] == scores[after][uid]:
                continue
            ranks = {}
            for name, arm in arms.items():
                ranks[name] = None if source_data is None else [
                    index for index, asset in enumerate(arm["predictions"][arm["method"]][uid], 1)
                    if asset in source_data["truth"].get(uid, set())]
            changed.append({"user": uid[:6], "from_ndcg": scores[before][uid],
                            "to_ndcg": scores[after][uid], "hit_ranks": ranks})
        paired[after + "_minus_" + before] = {
            "all": _paired_stats([scores[after][uid] - scores[before][uid] for uid in users]),
            "nonempty": _paired_stats([scores[after][uid] - scores[before][uid] for uid in nonempty]),
            "changed_nonempty": changed,
        }
    return {
        "summary": summary,
        "checks": {"same_users": True, "same_truth_counts": True,
                   "baseline_metrics_equal": True, "baseline_predictions_equal": True,
                   "aggregate_metrics_match": True, "unique_user_prefixes": True,
                   "users": len(users), "nonempty_users": len(nonempty),
                   "expected_cohort": len(users) == 100 and len(nonempty) == 11,
                   "source_data_available": source_data is not None},
        "paired": paired, "nonempty_users": nonempty_rows, "invalid": invalid,
        "invalid_all_three": sum(all(statuses[name][uid] != "valid" for name in ARMS)
                                 for uid in users),
        "coverage": coverage, "timing": timing,
        "ruslan_comparison": compare_ruslan(summary, nonempty_rows, invalid),
        "warnings": warnings,
    }


def analyze(root, source_data=None):
    """Validate an extracted archive and return a privacy-safe report.

    Source data is optional and must already have been verified by the caller.
    This function never discovers or loads the original dataset itself.
    """
    try:
        return _analyze(root, source_data)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, csv.Error):
        raise ValueError("ARCHIVE_VALIDATION_FAILED") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted archive root")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args(argv)
    try:
        outputs = _outputs(args.root)
        manifest = _read(outputs / ARMS["mixed"][0] / "run_manifest.json")
        repo = Path(__file__).resolve().parent.parent
        choices = [args.data_dir] if args.data_dir is not None else [
            Path(os.environ["FAR_TRANS_DATA_DIR"]) if os.environ.get("FAR_TRANS_DATA_DIR") else None,
            repo / "data/FAR-Trans", repo.parent / "data/FAR-Trans"]
        source_data = None
        for data_dir in choices:
            if data_dir is None or not data_dir.is_dir():
                continue
            try:
                source_data = load_source_data(data_dir, manifest.get("cutoff"),
                                               manifest.get("end_exclusive"),
                                               manifest.get("data_sha256"))
                break
            except (ValueError, OSError):
                continue
        report = analyze(args.root, source_data=source_data)
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        markdown = render_markdown(report)
        # Do not let a misplaced output directory mutate the source archive/data.
        destination = args.output_dir.resolve()
        protected = [args.root.resolve()] + [path.resolve() for path in choices if path is not None]
        _require(not any(destination == path or path in destination.parents for path in protected))
        for name in ("analysis.json", "analysis.md"):
            target = destination / name
            _require(not target.is_symlink())
            _require(not any(target.resolve() == path or path in target.resolve().parents
                             for path in protected))
        destination.mkdir(parents=True, exist_ok=True)
        # Replace output inodes instead of following links/truncating existing
        # files. Even an external hard link must never mutate an archive inode.
        with tempfile.TemporaryDirectory(prefix=".analysis-", dir=destination) as staging:
            for name, content in (("analysis.json", serialized), ("analysis.md", markdown)):
                path = Path(staging) / name
                path.write_text(content, encoding="utf-8")
            for name in ("analysis.json", "analysis.md"):
                os.replace(Path(staging) / name, destination / name)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, csv.Error):
        print("ANALYSIS_FAILED: archive validation or report writing failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
