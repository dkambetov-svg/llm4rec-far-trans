"""HW3: truth inside invalid outputs and repair sensitivity of saved ranker runs (read-only).

Part A  For every invalid response: returned ISINs that are true future purchases, by category.
Part B  Repair within the fixed candidates (comparable with the main table): extract ISINs in
        order, drop non-candidates, drop duplicates (keep first), pad to 10 with the original
        candidate order. Valid responses must come out unchanged (asserted).
Part C  Exploratory, NOT comparable: the same repair but keeping the user's own pre-cutoff
        history ISINs that are not candidates (candidate set expanded by the model's choices).

Writes only outputs/hw3_checks/repair_sensitivity.json (path configurable).

    PYTHONHASHSEED=0 python hw3_checks/hw3_repair_sensitivity.py --data-dir <FAR-Trans dir> [run dirs...]

Run folders are relative to outputs/ (or absolute); the first must be unshuffled (its logged
prompt order is the original CBF candidate order used for padding, as in ranker.py:277).
ISIN extraction: the JSON extraction of ranker.parse_ranking (via hw3_failure_analysis.extract);
if that yields no list, ISIN-shaped tokens are taken from the raw text in order.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hw3_failure_analysis import extract, payload  # noqa: E402
from hw3_main_table import (OUTPUTS, DEFAULT_RUNS, DEFAULT_PAIRS, build_truth, jsonl,  # noqa: E402
                            load_starter, prompt_candidates, read_predictions, sign_test)

ISIN_RE = re.compile(r'\b[A-Z]{2}[A-Z0-9]{9}[0-9]\b')
EXPLORATORY = 'exploratory: candidate set expanded by the model\'s own choices from the user\'s history'


def returned_isins(raw):
    parsed, how = extract(raw or '')
    if isinstance(parsed, list):
        return [x for x in parsed if isinstance(x, str)], how
    return ISIN_RE.findall(raw or ''), f'regex_after_{how}'


def repair(isins, keep, pad_order):
    out = []
    for x in isins:
        if x in keep and x not in out:
            out.append(x)
    for x in pad_order:
        if len(out) >= 10:
            break
        if x not in out:
            out.append(x)
    return out[:10]


def category(isin, cands, hist, all_assets, eligible):
    if isin in cands:
        return 'a_candidate'
    if isin in hist:
        return 'b_history_not_candidate'
    if isin in all_assets:
        return 'c1_dataset_asset_eligible' if isin in eligible else 'c2_dataset_asset_not_eligible'
    return 'd_not_in_dataset'


def means(scores, users, nonempty):
    return (sum(scores[u] for u in users) / len(users),
            sum(scores[u] for u in nonempty) / len(nonempty) if nonempty else None)


def paired(a, b, nonempty):
    hi = [u for u in nonempty if a[u] > b[u]]
    lo = [u for u in nonempty if a[u] < b[u]]
    return {'higher': len(hi), 'equal': len(nonempty) - len(hi) - len(lo), 'lower': len(lo),
            'sign_test_p_two_sided': sign_test(len(hi), len(lo)),
            'differing_users': [{'user_id': u, 'a': a[u], 'b': b[u]} for u in hi + lo]}


def fmt_pair(p):
    pv = 'n/a (no non-tied users)' if p['sign_test_p_two_sided'] is None else f"{p['sign_test_p_two_sided']:.4f}"
    diffs = '; '.join(f"{d['user_id'][:6]} {d['a']:.4f} vs {d['b']:.4f}" for d in p['differing_users'])
    return f"higher {p['higher']}, equal {p['equal']}, lower {p['lower']}, p = {pv}" + (f' [{diffs}]' if diffs else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('runs', nargs='*', default=DEFAULT_RUNS)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=OUTPUTS / 'hw8_baselines' / 'protocol.json')
    parser.add_argument('--pair', nargs=2, action='append', metavar=('A', 'B'),
                        help='run:method vs run:method (replaces the defaults; candidate_order_first10 '
                             'is taken unrepaired)')
    parser.add_argument('--out', type=Path, default=OUTPUTS / 'hw3_checks' / 'repair_sensitivity.json')
    args = parser.parse_args()
    starter = load_starter()
    print(f'PYTHONHASHSEED={os.environ.get("PYTHONHASHSEED", "<unset>")} python {sys.version.split()[0]}')
    print('Development results on the HW2 teaching setup; post-hoc analysis of saved Kaggle runs '
          '(experiment commit e65a8a1), no new inference.')

    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    users, cutoff, end = protocol['users'], protocol['cutoff'], protocol['end_exclusive']
    truth, eligible = build_truth(starter, args.data_dir, cutoff, end, users)
    horizon = (date.fromisoformat(end) - date.fromisoformat(cutoff)).days
    _a, _p, history, _t, _e, _x = starter.load_data(args.data_dir, cutoff, horizon)
    all_assets = {r['ISIN'] for r in starter.rows(args.data_dir / 'asset_information.csv')}
    nonempty = [u for u in users if truth[u]]

    runs = {}
    for spec in args.runs:
        path = Path(spec) if Path(spec).is_absolute() else OUTPUTS / spec
        manifest = json.loads((path / 'run_manifest.json').read_text(encoding='utf-8'))
        final = {r['user_id']: r for r in jsonl(path / 'final_responses.jsonl')}
        if list(final) != users:
            raise ValueError(f'{path}: final_responses user order differs from protocol')
        runs[path.name] = {'method': manifest['method'], 'shuffle': manifest['runtime'].get('shuffle_seed'),
                           'final': final, 'cands': prompt_candidates(path / 'generations.jsonl', users),
                           'pred': read_predictions(path / 'predictions.csv')}
    first = next(iter(runs))
    if runs[first]['shuffle'] is not None:
        raise ValueError('The first run must be unshuffled (original candidate order)')
    original = runs[first]['cands']
    for label, run in runs.items():
        if any(set(run['cands'][u]) != set(original[u]) for u in users):
            raise ValueError(f'{label}: candidate sets differ from {first}')
    cof10 = {u: original[u][:10] for u in users}
    base_scores = {u: starter.ndcg10(cof10[u], truth[u]) for u in users}
    report = {'note': 'Post-hoc analysis of saved runs; development results, not official benchmark scores.',
              'runs': list(runs), 'nonempty_users': nonempty}

    # ---- Part A ---------------------------------------------------------------------------
    print('\n## A. True future purchases inside invalid responses')
    part_a, users_with_truth_in_invalid = {}, set()
    for label, run in runs.items():
        hits, n_invalid = [], 0
        for u in users:
            r = run['final'][u]
            if not r['error']:
                continue
            n_invalid += 1
            isins, how = returned_isins(r['raw_response'])
            for pos, x in enumerate(isins, 1):
                if x in truth[u]:
                    hits.append({'user_id': u, 'isin': x, 'position_in_raw_response': pos, 'extraction': how,
                                 'category': category(x, set(run['cands'][u]), set(history.get(u, {})),
                                                      all_assets, eligible),
                                 'error': r['error'], 'pre_cutoff_buy_count': history.get(u, {}).get(x, 0)})
        by_cat = {}
        for h in hits:
            by_cat[h['category']] = by_cat.get(h['category'], 0) + 1
        hit_users = sorted({h['user_id'] for h in hits})
        users_with_truth_in_invalid |= set(hit_users)
        part_a[label] = {'invalid_responses': n_invalid, 'true_isin_occurrences': len(hits),
                         'by_category': by_cat, 'users': hit_users, 'hits': hits}
        print(f'  {label:22s} invalid {n_invalid}; true-future ISIN occurrences {len(hits)} {by_cat}; '
              f'users {len(hit_users)}')
        for h in hits:
            print(f"     {h['user_id']} {h['isin']} {h['category']} pos {h['position_in_raw_response']} "
                  f"(pre-cutoff buys {h['pre_cutoff_buy_count']}; {h['error']})")
    a_nonempty = sorted(users_with_truth_in_invalid & set(nonempty))
    print(f'  Non-empty users with a true future purchase inside an invalid response (any run): '
          f'{len(a_nonempty)} of {len(nonempty)} {a_nonempty}')
    report['part_a'] = dict(per_run=part_a, nonempty_users_with_truth_in_invalid=a_nonempty)

    # ---- Parts B and C --------------------------------------------------------------------
    scores = {'B': {}, 'C': {}}
    parts = {'B': {}, 'C': {}}
    for part, title in (('B', 'Repair within the fixed 50 candidates (comparable)'),
                        ('C', f'EXPLORATORY, NOT comparable ({EXPLORATORY})')):
        print(f'\n## {part}. {title}')
        for label, run in runs.items():
            method, out, rows = run['method'], {}, {'repaired': [], 'still_candidate_order': [],
                                                    'extraction_by_regex': []}
            for u in users:
                r = run['final'][u]
                cands = set(run['cands'][u])
                keep = cands | (set(history.get(u, {})) if part == 'C' else set())
                isins, how = returned_isins(r['raw_response'])
                ranking = repair(isins, keep, original[u])
                if not r['fallback']:
                    if ranking != run['pred'][method][u]:
                        raise AssertionError(f'{label}/{u}: valid response changed by repair')
                else:
                    usable = [x for x in isins if x in keep]
                    (rows['repaired'] if usable else rows['still_candidate_order']).append(u)
                    if how.startswith('regex'):
                        rows['extraction_by_regex'].append(u)
                out[u] = ranking
            sc = {u: starter.ndcg10(out[u], truth[u]) for u in users}
            orig = {u: starter.ndcg10(run['pred'][method][u], truth[u]) for u in users}
            scores[part][f'{label}:{method}'] = sc
            m_all, m_ne = means(sc, users, nonempty)
            o_all, o_ne = means(orig, users, nonempty)
            changes = [{'user_id': u, 'original': orig[u], 'repaired': sc[u],
                        'status': 'fallback' if run['final'][u]['fallback'] else 'valid',
                        'first_ranks_of_truth': [out[u].index(x) + 1 for x in truth[u] if x in out[u]]}
                       for u in nonempty if sc[u] != orig[u]]
            nonc = sum(x not in set(run['cands'][u]) for u in users for x in out[u])
            parts[part][label] = {'method': method, 'users_repaired': len(rows['repaired']),
                                  'users_still_candidate_order': len(rows['still_candidate_order']),
                                  'repaired_users': rows['repaired'],
                                  'still_candidate_order_users': rows['still_candidate_order'],
                                  'extraction_by_regex_users': rows['extraction_by_regex'],
                                  'valid_responses_unchanged': True,
                                  'non_candidate_isins_in_final_top10': nonc,
                                  'ndcg_at_10': m_all, 'ndcg_at_10_nonempty': m_ne,
                                  'original_ndcg_at_10': o_all, 'original_ndcg_at_10_nonempty': o_ne,
                                  'nonempty_changes_vs_original': changes}
            if part == 'C':
                parts[part][label]['label'] = EXPLORATORY
            print(f'  {label:22s} {method:22s} repaired {len(rows["repaired"])}, still candidate order '
                  f'{len(rows["still_candidate_order"])} (regex extraction {len(rows["extraction_by_regex"])}); '
                  f'valid unchanged: True; non-candidate ISINs in top-10: {nonc}')
            print(f'  {"":22s} nDCG@10 all {m_all:.4f} (original {o_all:.4f}) | nonempty {m_ne:.4f} '
                  f'(original {o_ne:.4f})')
            for c in changes:
                print(f"     {c['user_id']} ({c['status']}): {c['original']:.4f} -> {c['repaired']:.4f}, "
                      f"truth ranks {c['first_ranks_of_truth']}")
        pairs = [tuple(p) for p in args.pair] if args.pair else DEFAULT_PAIRS
        res = []
        for a, b in pairs:
            sa = scores[part].get(a, base_scores if a.endswith(':candidate_order_first10') else None)
            sb = scores[part].get(b, base_scores if b.endswith(':candidate_order_first10') else None)
            if sa is None or sb is None:
                print(f'  skip {a} vs {b}: not available')
                continue
            p = paired(sa, sb, nonempty)
            res.append(dict(a=a, b=b, **p))
            print(f'  paired after repair, {a} vs {b}: {fmt_pair(p)}')
        parts[part]['_paired'] = res
    report['part_b_fixed_candidates'] = parts['B']
    report['part_c_exploratory'] = dict(parts['C'], label=EXPLORATORY)
    report['per_user_ndcg'] = {'B': scores['B'], 'C': scores['C'], 'candidate_order_first10': base_scores}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'\nSaved {args.out}')


if __name__ == '__main__':
    main()
