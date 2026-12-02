"""HW3: independent re-evaluation of saved ranker runs (read-only).

Reads saved run folders (predictions.csv, metrics.json, run_manifest.json,
generations.jsonl, final_responses.jsonl) and the baseline protocol.json, rebuilds the
ground truth from transactions.csv, recomputes nDCG@10 per user and both means, and
compares them with each run's metrics.json. It never writes into a run folder; its only
output is outputs/hw3_checks/main_table.json (path configurable).

    PYTHONHASHSEED=0 python hw3_checks/hw3_main_table.py --data-dir <FAR-Trans dir>
    PYTHONHASHSEED=0 python hw3_checks/hw3_main_table.py --data-dir <dir> \
        kaggle/hw8_mixed kaggle/hw8_split kaggle/hw8_split_window_v2 \
        kaggle/hw3_split_shuffle1 kaggle/hw3_mixed_shuffle1 \
        --pair hw3_split_shuffle1:llmrank_split hw8_split:llmrank_split

Run folders are paths relative to outputs/ (or absolute). The first run folder supplies
the baseline rows of the table; every method in every run is still recomputed and checked.

Reused from the course starter (project/far-trans/starter.py), not re-implemented:
  rows (CSV reader), latest_before (as-of metadata), ndcg10 (binary nDCG@10), and
  load_data (used only as a cross-check of the independently built ground truth).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent          # project/far-trans-llm
OUTPUTS = PACKAGE / 'outputs'
DEFAULT_RUNS = ['kaggle/hw8_mixed', 'kaggle/hw8_split', 'kaggle/hw8_split_window_v2']
DEFAULT_PAIRS = [('hw8_split:llmrank_split', 'hw8_mixed:llmrank'),
                 ('hw8_split_window_v2:llmrank_split_window', 'hw8_split:llmrank_split'),
                 ('hw8_split:llmrank_split', 'hw8_mixed:candidate_order_first10')]
DISPLAY = {'popularity': 'Popularity', 'cbf': 'CBF', 'latest_buy': 'Latest buy',
           'latest_buy_or_sell': 'Latest buy or sell'}
DATA_FILES = ('transactions.csv', 'asset_information.csv', 'customer_information.csv',
              'close_prices.csv')


def load_starter():
    path = PACKAGE.parent / 'far-trans' / 'starter.py'
    spec = importlib.util.spec_from_file_location('provided_far_trans_starter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonl(path):
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def build_truth(starter, data_dir, cutoff, end, users):
    """Buy transactions of `users` with cutoff <= date < end on assets eligible at the cutoff.

    Rules as in starter.load_data: eligible = latest asset row before the cutoff AND a
    positive close price before the cutoff; exact duplicate full rows dropped; negative
    transactionID (reconstructed initial positions) dropped; only transactionType Buy.
    """
    assets = starter.latest_before(data_dir / 'asset_information.csv', 'ISIN', cutoff)
    priced = {r['ISIN'] for r in starter.rows(data_dir / 'close_prices.csv')
              if r['timestamp'][:10] < cutoff and float(r['closePrice']) > 0}
    eligible = set(assets) & priced
    wanted = set(users)
    truth, seen = defaultdict(set), set()
    for row in starter.rows(data_dir / 'transactions.csv'):
        key = tuple(sorted(row.items()))
        if key in seen:
            continue
        seen.add(key)
        if int(row['transactionID']) < 0 or row['transactionType'] != 'Buy':
            continue
        if row['customerID'] in wanted and row['ISIN'] in eligible and cutoff <= row['timestamp'][:10] < end:
            truth[row['customerID']].add(row['ISIN'])
    return {u: truth.get(u, set()) for u in users}, eligible


def read_predictions(path):
    rankings = defaultdict(lambda: defaultdict(list))
    with open(path, encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            rankings[row['method']][row['user_id']].append((int(row['rank']), row['ISIN']))
    return {m: {u: [i for _r, i in sorted(v)] for u, v in per.items()} for m, per in rankings.items()}


def prompt_candidates(gen_path, users):
    """Candidate ISINs in prompt order, from the logged prompts (one record per user, in order)."""
    records = jsonl(gen_path)
    if len(records) != len(users):
        raise ValueError(f'{gen_path}: {len(records)} records for {len(users)} users')
    return {u: [c['ISIN'] for c in json.loads(r['prompt'].rsplit('\n', 1)[1])['candidate_assets']]
            for u, r in zip(users, records)}


def sign_test(wins, losses):
    """Exact two-sided sign test: p = min(1, 2 * sum_{i=0..k} C(n, i) / 2^n), n = wins + losses,
    k = min(wins, losses); ties are dropped. None when n = 0."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def rel(path):
    """Path relative to outputs/ (POSIX style), so saved results hold no local user paths."""
    try:
        return Path(path).resolve().relative_to(OUTPUTS.resolve()).as_posix()
    except ValueError:
        return Path(path).name


def f4(x):
    return 'n/a' if x is None else f'{x:.4f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('runs', nargs='*', default=DEFAULT_RUNS,
                        help='Run folders relative to outputs/ (or absolute); the first supplies baselines')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=OUTPUTS / 'hw8_baselines' / 'protocol.json')
    parser.add_argument('--pair', nargs=2, action='append', metavar=('A', 'B'),
                        help='Paired comparison run:method vs run:method (replaces the defaults)')
    parser.add_argument('--out', type=Path, default=OUTPUTS / 'hw3_checks' / 'main_table.json')
    args = parser.parse_args()
    starter = load_starter()
    print(f'PYTHONHASHSEED={os.environ.get("PYTHONHASHSEED", "<unset>")} python {sys.version.split()[0]}')

    # ---- protocol and ground truth ------------------------------------------------------
    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    users, cutoff, end = protocol['users'], protocol['cutoff'], protocol['end_exclusive']
    horizon = (date.fromisoformat(end) - date.fromisoformat(cutoff)).days
    if (date.fromisoformat(cutoff) + timedelta(days=horizon)).isoformat() != end:
        raise ValueError('end_exclusive is not cutoff + whole days')
    truth, eligible = build_truth(starter, args.data_dir, cutoff, end, users)
    nonempty_users = [u for u in users if truth[u]]
    _a, _p, _h, s_truth, s_end, _x = starter.load_data(args.data_dir, cutoff, horizon)
    truth_check = {'starter_end_exclusive': s_end,
                   'users_where_own_truth_equals_starter_load_data':
                       sum(truth[u] == s_truth.get(u, set()) for u in users),
                   'eligible_assets_equal_protocol': sorted(eligible) == protocol['eligible_assets'],
                   'eligible_asset_count': len(eligible),
                   'users_with_future_purchases': len(nonempty_users),
                   'future_buy_pairs': sum(len(truth[u]) for u in users)}
    print('\n## 1. Ground truth (built here from transactions.csv)')
    print(json.dumps(truth_check))

    # ---- runs ---------------------------------------------------------------------------
    runs = {}
    for spec in args.runs:
        path = Path(spec) if Path(spec).is_absolute() else OUTPUTS / spec
        label = path.name
        if label in runs:
            raise ValueError(f'Duplicate run label {label}')
        manifest = json.loads((path / 'run_manifest.json').read_text(encoding='utf-8'))
        runs[label] = {'path': path, 'manifest': manifest,
                       'metrics': json.loads((path / 'metrics.json').read_text(encoding='utf-8')),
                       'predictions': read_predictions(path / 'predictions.csv'),
                       'final': jsonl(path / 'final_responses.jsonl'),
                       'generations': jsonl(path / 'generations.jsonl')}

    # ---- 2/3. recompute and compare ------------------------------------------------------
    print('\n## 2-3. Recomputed nDCG@10 vs metrics.json (4 decimals)')
    per_user, recomputed, mismatches = {}, {}, []
    for label, run in runs.items():
        for method, ranks in sorted(run['predictions'].items()):
            if list(ranks) != users:
                raise ValueError(f'{label}/{method}: user list/order differs from protocol')
            scores = {u: starter.ndcg10(ranks[u], truth[u]) for u in users}
            per_user[f'{label}:{method}'] = scores
            mean_all = sum(scores.values()) / len(users)
            mean_ne = (sum(scores[u] for u in nonempty_users) / len(nonempty_users)
                       if nonempty_users else None)
            saved = run['metrics'].get(method, {})
            cells = {}
            for name, mine, theirs in (('ndcg_at_10', mean_all, saved.get('ndcg_at_10')),
                                       ('ndcg_at_10_nonempty', mean_ne, saved.get('ndcg_at_10_nonempty')),
                                       ('users', len(users), saved.get('users')),
                                       ('nonempty_truth_users', len(nonempty_users),
                                        saved.get('nonempty_truth_users'))):
                same = (f4(mine) == f4(theirs)) if isinstance(mine, float) else mine == theirs
                cells[name] = {'recomputed': mine, 'metrics_json': theirs,
                               'status': 'MATCH' if same else 'MISMATCH'}
                if not same:
                    mismatches.append(f'{label}:{method}:{name}')
            recomputed[f'{label}:{method}'] = cells
            print(f"{label:24s} {method:24s} all {f4(mean_all)} vs {f4(saved.get('ndcg_at_10'))} "
                  f"{cells['ndcg_at_10']['status']} | nonempty {f4(mean_ne)} vs "
                  f"{f4(saved.get('ndcg_at_10_nonempty'))} {cells['ndcg_at_10_nonempty']['status']} | "
                  f"users {cells['users']['status']} | nonempty users {len(nonempty_users)} "
                  f"{cells['nonempty_truth_users']['status']}")
    print('MISMATCH cells:', mismatches if mismatches else 'none')

    # ---- 4. protocol / hashes / candidates -----------------------------------------------
    print('\n## 4. Protocol check and hashes')
    first = next(iter(runs))
    protocol_check = {}
    for label, run in runs.items():
        m = run['manifest']
        protocol_check[label] = {
            'cutoff': m['cutoff'] == cutoff, 'end_exclusive': m['end_exclusive'] == end,
            'users_and_order': m['users'] == users,
            'candidate_count': m['candidate_count'] == protocol['candidate_count'],
            'data_sha256': m['data_sha256'] == protocol['source_sha256']}
        print(f'{label:24s}', json.dumps(protocol_check[label]))
    local_data = {n: sha256_file(args.data_dir / n) for n in DATA_FILES}
    print('local DATA sha256 equals protocol source_sha256:', local_data == protocol['source_sha256'])
    hashes = {'protocol.json': sha256_file(args.protocol),
              'protocol_hash_field': protocol['protocol_hash']}
    for label, run in runs.items():
        for name in ('predictions.csv', 'run_manifest.json', 'metrics.json'):
            hashes[f'{label}/{name}'] = sha256_file(run['path'] / name)
    for k, v in hashes.items():
        print(f'  {k:40s} {v}')

    print('\nCandidates (read from the logged prompts in each generations.jsonl, field '
          'prompt -> candidate_assets):')
    cands = {label: prompt_candidates(run['path'] / 'generations.jsonl', users)
             for label, run in runs.items()}
    contexts = {}
    ctx_path = args.protocol.parent / 'contexts.jsonl'
    if ctx_path.exists():
        contexts = {r['user_id']: [c['id'] for c in r['candidate_assets']] for r in jsonl(ctx_path)}
    candidate_check = {}
    for label in runs:
        c = cands[label]
        cof10 = runs[label]['predictions'].get('candidate_order_first10', {})
        row = {'users': len(c), 'sizes': sorted({len(v) for v in c.values()}),
               f'same_order_as_{first}': sum(c[u] == cands[first][u] for u in users),
               f'same_set_as_{first}': sum(set(c[u]) == set(cands[first][u]) for u in users),
               'prompt_first10_equals_candidate_order_first10': sum(c[u][:10] == cof10.get(u) for u in users)}
        if contexts:
            row['same_set_as_local_baseline_contexts'] = sum(set(c[u]) == set(contexts[u]) for u in users)
            row['same_order_as_local_baseline_contexts'] = sum(c[u] == contexts[u] for u in users)
        candidate_check[label] = row
        print(f'  {label:24s}', json.dumps(row))
    base_same = {}
    for label, run in runs.items():
        for method in list(DISPLAY) + ['candidate_order_first10']:
            base_same[f'{label}:{method}'] = sum(
                run['predictions'][method][u] == runs[first]['predictions'][method][u] for u in users)
    print(f'  baseline/candidate_order_first10 rankings identical to {first} (users of 100):',
          json.dumps(base_same))

    # ---- 5. paired comparisons ----------------------------------------------------------
    print(f'\n## 5. Paired comparison over the {len(nonempty_users)} users with future purchases')
    print('   two-sided exact sign test over non-tied users: p = min(1, 2*sum_{i=0..k} C(n,i)/2^n), '
          'n = higher + lower, k = min(higher, lower)')
    pairs = [tuple(p) for p in args.pair] if args.pair else DEFAULT_PAIRS
    paired = []
    for a, b in pairs:
        if a not in per_user or b not in per_user:
            print(f'  skip {a} vs {b}: not available')
            continue
        diff = [(u, per_user[a][u], per_user[b][u]) for u in nonempty_users]
        higher = [d for d in diff if d[1] > d[2]]
        lower = [d for d in diff if d[1] < d[2]]
        equal = len(diff) - len(higher) - len(lower)
        p = sign_test(len(higher), len(lower))
        entry = {'a': a, 'b': b, 'higher': len(higher), 'equal': equal, 'lower': len(lower),
                 'sign_test_p_two_sided': p,
                 'differing_users': [{'user_id': u, 'a': x, 'b': y} for u, x, y in higher + lower]}
        paired.append(entry)
        print(f'  {a} vs {b}: higher {len(higher)}, equal {equal}, lower {len(lower)}, '
              f'p = {"n/a (no non-tied users)" if p is None else f"{p:.4f}"}')
        for u, x, y in higher + lower:
            print(f'     {u}: {x:.4f} vs {y:.4f}')

    # ---- 6. runtime and validity --------------------------------------------------------
    print('\n## 6. Runtime scope and invalid outputs')
    runtime = {}
    for label, run in runs.items():
        gens, rt = run['generations'], run['manifest']['runtime']
        new = [g for g in gens if not g['cache_hit']]
        missing = sum('seconds' not in g['response'] for g in new)
        load_keys = [k for k in rt if any(s in k.lower() for s in ('load', 'prep', 'elapsed', 'wall'))]
        runtime[label] = {
            'generation_seconds_sum_new_calls': sum(g['response'].get('seconds', 0.0) for g in new),
            'new_calls': len(new), 'cache_hits': len(gens) - len(new),
            'new_calls_missing_seconds': missing,
            'manifest_cache_hits': rt.get('cache_hits'), 'manifest_new_calls': rt.get('new_calls'),
            'model_load_or_preparation_time': {k: rt[k] for k in load_keys} or 'not recorded',
            'raw_invalid_count': rt.get('raw_invalid_count'), 'failures_listed': len(run['manifest']['failures']),
            'fallback_rows_in_final_responses': sum(bool(r['fallback']) for r in run['final']),
            'parse_repair_count': rt.get('parse_repair_count'), 'shuffle_seed': rt.get('shuffle_seed'),
            'model': rt.get('model'), 'resolved_revision': rt.get('resolved_revision'),
            'transformers_version': rt.get('transformers_version'), 'torch_version': rt.get('torch_version'),
            'dtype': rt.get('dtype'), 'device': rt.get('device')}
        print(f'  {label:24s}', json.dumps(runtime[label]))

    # ---- 8. table -----------------------------------------------------------------------
    llm_rows = [(label, run['manifest']['method']) for label, run in runs.items()]
    rows = [(first, m) for m in list(DISPLAY) + ['candidate_order_first10']] + llm_rows
    table = []
    print('\n## 8. Table (development results, HW2 teaching setup; not official benchmark scores)\n')
    print('| Method | Users | Users with future purchases | nDCG@10 all | nDCG@10 nonempty | '
          'Generation runtime | Invalid → fallback | Source |')
    print('|---|---:|---:|---:|---:|---:|---:|---|')
    for label, method in rows:
        cells = recomputed[f'{label}:{method}']
        llm = (label, method) in llm_rows
        r = runtime[label]
        name = DISPLAY.get(method, method)
        if llm and r['shuffle_seed'] is not None:
            name += f' (shuffle {r["shuffle_seed"]})'
        gen = f"{r['generation_seconds_sum_new_calls']:.1f} s" if llm else 'n/a (no LLM)'
        inv = f"{r['raw_invalid_count']} → {r['fallback_rows_in_final_responses']}" if llm else 'n/a'
        row = {'method': name, 'run': label, 'users': cells['users']['recomputed'],
               'users_with_future_purchases': cells['nonempty_truth_users']['recomputed'],
               'ndcg_at_10': cells['ndcg_at_10']['recomputed'],
               'ndcg_at_10_nonempty': cells['ndcg_at_10_nonempty']['recomputed'],
               'generation_runtime': gen, 'invalid_to_fallback': inv,
               'source': f'{label}/predictions.csv (recomputed)'}
        table.append(row)
        print(f"| {name} | {row['users']} | {row['users_with_future_purchases']} | "
              f"{f4(row['ndcg_at_10'])} | {f4(row['ndcg_at_10_nonempty'])} | {gen} | {inv} | {row['source']} |")

    out = {'note': 'Read-only re-evaluation of saved runs; development results on the HW2 teaching '
                   'setup, not official benchmark scores.',
           'python_hash_seed': os.environ.get('PYTHONHASHSEED'), 'runs': {k: rel(v['path']) for k, v in runs.items()},
           'truth_check': truth_check, 'nonempty_users': nonempty_users,
           'recomputed_vs_metrics_json': recomputed, 'mismatches': mismatches,
           'protocol_check': protocol_check, 'local_data_sha256_equals_protocol': local_data == protocol['source_sha256'],
           'hashes': hashes, 'candidate_check': candidate_check, 'baseline_rankings_identical': base_same,
           'paired': paired, 'runtime': runtime, 'table': table,
           'per_user_ndcg': per_user}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'\nSaved {args.out}')


if __name__ == '__main__':
    main()
