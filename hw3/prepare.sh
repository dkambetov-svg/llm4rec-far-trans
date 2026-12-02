#!/usr/bin/env bash
# Preparation only: no model loading, downloads, generation, or evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
data_dir=${1:?Usage: bash hw3/prepare.sh /path/to/FAR-Trans}
export PYTHONHASHSEED=0

# Invalidate any previous PASS before starting. Keep raw errors local: they can
# contain identifiers from malformed dataset rows.
printf '%s\n' '{"passed": false, "errors": [{"code": "preparation_not_completed"}]}' \
    > hw3/prepare_check.json
trap 'printf "%s\n" '\''{"passed": false, "errors": [{"code": "preparation_failed"}]}'\'' > hw3/prepare_check.json; printf "%s\n" "Preparation failed; inspect the local ignored logs." >&2' ERR

for arm in mixed split_semantic split_neutral; do
    out="outputs/hw3/prepare/$arm"
    mkdir -p "$out"
    # Independently export the starter protocol and contexts for each arm.
    python project/far-trans/starter.py export-prompts \
        --data-dir "$data_dir" --output-dir "$out" \
        --cutoff 2021-06-01 --horizon-days 30 --max-users 100 \
        --candidate-count 50 --cohort warm > "$out/starter_prepare.log" 2>&1
    options=(--history-format mixed)
    if [[ "$arm" != mixed ]]; then
        options=(--history-format split --short-term-mode last_k \
                 --split-labels "${arm#split_}")
    fi
    python project/far-trans-llm/ranker.py --prepare-only \
        --data-dir "$data_dir" --output-dir "$out" \
        --cutoff 2021-06-01 --horizon-days 30 --max-users 100 \
        --candidate-count 50 --history-events 15 \
        --model Qwen/Qwen3-1.7B \
        --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
        --on-invalid fallback "${options[@]}" > "$out/ranker_prepare.log" 2>&1
done
trap - ERR
python hw3/check_prepare.py
