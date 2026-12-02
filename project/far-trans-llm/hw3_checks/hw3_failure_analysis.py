"""HW3: failure analysis of saved ranker runs (read-only).

Reads saved run folders (run_manifest.json, final_responses.jsonl, generations.jsonl,
predictions.csv) plus the FAR-Trans CSVs, and writes only
outputs/hw3_checks/failure_analysis.json (path configurable). It never writes into a run.

    PYTHONHASHSEED=0 python hw3_checks/hw3_failure_analysis.py --data-dir <FAR-Trans dir>
    PYTHONHASHSEED=0 python hw3_checks/hw3_failure_analysis.py --data-dir <dir> \
        kaggle/hw8_mixed kaggle/hw8_split kaggle/hw8_split_window_v2 \
        kaggle/hw3_split_shuffle1 kaggle/hw3_mixed_shuffle1

Run folders are relative to outputs/ (or absolute). The FIRST run must be unshuffled: its
logged prompt order is used as the original CBF candidate order.

Reused: starter.load_data / rows / ndcg10 (project/far-trans/starter.py) and build_truth,
read_predictions, prompt_candidates, jsonl from hw3_main_table.py. The response JSON
extraction below mirrors ranker.parse_ranking (ranker.py:181-198) without its validation.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hw3_main_table import (OUTPUTS, DEFAULT_RUNS, build_truth, jsonl,  # noqa: E402
                            load_starter, prompt_candidates, read_predictions)

FOCUS_USER = '6B15913A38A56CB253E0'
ISIN_KEYS = ('ISIN',)
BUCKETS = ['0', '1-2', '3-5', '6-10', '11-15', '>15']


def extract(raw):
    """Return (list or None, how) using the same extraction steps as ranker.parse_ranking."""
    text = raw.strip()
    try:
        return json.loads(text), 'native'
    except json.JSONDecodeError:
        pass
    fence = re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```', text, flags=re.IGNORECASE)
    if fence:
        inner, how = fence.group(1).strip(), 'code_fence'
    else:
        start, end = text.find('['), text.rfind(']')
        if start < 0 or end < start:
            return None, 'no_array'
        inner, how = text[start:end + 1], 'array_slice'
    try:
        return json.loads(inner), how
    except json.JSONDecodeError:
        return None, 'malformed'


def payload(prompt):
    return json.loads(prompt.rsplit('\n', 1)[1])


def isins_in(obj, skip=('candidate_assets',)):
    """All ISIN values anywhere in the payload except under the skipped top-level keys."""
    found = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ISIN_KEYS and isinstance(v, str):
                    found.add(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for key, value in obj.items():
        if key not in skip:
            walk(value)
    return found


def short_term_events(p):
    if 'short_term_interest' in p:
        return len(p['short_term_interest']['buy_events_oldest_to_newest'])
    return len(p.get('recent_buy_events_oldest_to_newest', []))


def bucket(n):
    for lo, hi in ((0, 0), (1, 2), (3, 5), (6, 10), (11, 15)):
        if lo <= n <= hi:
            return f'{lo}' if lo == hi else f'{lo}-{hi}'
    return '>15'


def first_hit(ranking, truth):
    return next((i + 1 for i, x in enumerate(ranking) if x in truth), None)


def short(text, n=220):
    return re.sub(r'\s+', ' ', text).strip()[:n] + ('…' if len(text) > n else '')


def pct(a, b):
    return f'{100 * a / b:.1f}%' if b else 'n/a'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('runs', nargs='*', default=DEFAULT_RUNS)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=OUTPUTS / 'hw8_baselines' / 'protocol.json')
    parser.add_argument('--ablation', nargs=2, metavar=('BASE', 'VARIANT'),
                        default=['hw8_split', 'hw8_split_window_v2'])
    parser.add_argument('--focus-user', default=FOCUS_USER)
    parser.add_argument('--out', type=Path, default=OUTPUTS / 'hw3_checks' / 'failure_analysis.json')
    args = parser.parse_args()
    starter = load_starter()
    print(f'PYTHONHASHSEED={os.environ.get("PYTHONHASHSEED", "<unset>")} python {sys.version.split()[0]}')

    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    users, cutoff, end = protocol['users'], protocol['cutoff'], protocol['end_exclusive']
    truth, eligible = build_truth(starter, args.data_dir, cutoff, end, users)
    horizon = (date.fromisoformat(end) - date.fromisoformat(cutoff)).days
    _assets, _prof, history, _t, _e, _x = starter.load_data(args.data_dir, cutoff, horizon)
    all_assets = {r['ISIN'] for r in starter.rows(args.data_dir / 'asset_information.csv')}
    nonempty = [u for u in users if truth[u]]

    runs = {}
    for spec in args.runs:
        path = Path(spec) if Path(spec).is_absolute() else OUTPUTS / spec
        manifest = json.loads((path / 'run_manifest.json').read_text(encoding='utf-8'))
        gens = jsonl(path / 'generations.jsonl')
        final = {r['user_id']: r for r in jsonl(path / 'final_responses.jsonl')}
        if list(final) != users or len(gens) != len(users):
            raise ValueError(f'{path}: response/user alignment')
        runs[path.name] = {
            'manifest': manifest, 'method': manifest['method'],
            'shuffle': manifest['runtime'].get('shuffle_seed'), 'final': final,
            'gen': dict(zip(users, gens)), 'payload': {u: payload(g['prompt']) for u, g in zip(users, gens)},
            'cands': prompt_candidates(path / 'generations.jsonl', users),
            'pred': read_predictions(path / 'predictions.csv')}
    first = next(iter(runs))
    if runs[first]['shuffle'] is not None:
        raise ValueError('The first run must be unshuffled (original candidate order)')
    original = runs[first]['cands']
    cof10 = runs[first]['pred']['candidate_order_first10']
    report = {'note': 'Read-only failure analysis of saved runs; development results on the HW2 '
                      'teaching setup, not official benchmark scores.', 'runs': list(runs),
              'nonempty_users': nonempty}

    # ---- 1. taxonomy ----------------------------------------------------------------------
    print('\n## 1. Invalid-output taxonomy (run_manifest.json failures; final_responses.jsonl)')
    taxonomy, excerpts, repairs = {}, {}, {}
    for label, run in runs.items():
        fails = run['manifest']['failures']
        types = Counter(f['error'] for f in fails)
        invalid_users = {f['user_id'] for f in fails}
        final_invalid = {u for u, r in run['final'].items() if r['error']}
        ten_lengths = []
        for f in fails:
            excerpts.setdefault(f['error'], {'run': label, 'file': f'{label}/run_manifest.json (failures)',
                                             'user_id': f['user_id'], 'excerpt': short(f['raw_response'] or '')})
            if 'exactly ten' in f['error']:
                parsed, how = extract(f['raw_response'] or '')
                ten_lengths.append({'user_id': f['user_id'], 'extraction': how,
                                    'type': type(parsed).__name__,
                                    'length': len(parsed) if isinstance(parsed, list) else None})
        rt = run['manifest']['runtime']
        taxonomy[label] = {
            'error_types': dict(types), 'failures_listed': len(fails),
            'raw_invalid_count': rt['raw_invalid_count'],
            'consistent_with_raw_invalid_count': len(fails) == rt['raw_invalid_count'],
            'failure_users_equal_final_responses_error_users': invalid_users == final_invalid,
            'invalid_users_among_nonempty': sorted(invalid_users & set(nonempty)),
            'expected_ten_details': ten_lengths}
        print(f"  {label:22s} {dict(types)} | listed {len(fails)} = raw_invalid_count {rt['raw_invalid_count']}: "
              f"{taxonomy[label]['consistent_with_raw_invalid_count']} | invalid among the {len(nonempty)} "
              f"non-empty users: {len(invalid_users & set(nonempty))}")
        for d in ten_lengths:
            print(f'     exactly-ten case {d}')
        rep = []
        for u, r in run['final'].items():
            if r['parse_repaired']:
                parsed, how = extract(r['raw_response'])
                text = r['raw_response'].strip()
                rep.append({'user_id': u, 'extraction': how, 'fallback': r['fallback'],
                            'cache_hit': run['gen'][u]['cache_hit'],
                            'chars_before_array': text[:text.find('[')],
                            'chars_after_array': text[text.rfind(']') + 1:],
                            'list_is_alphabetical': parsed == sorted(parsed) if isinstance(parsed, list) else None,
                            'list_equals_prompt_first10': parsed == run['cands'][u][:10]})
        repairs[label] = rep
        if rep:
            print(f'     parse repairs ({len(rep)}):')
            for d in rep:
                print(f"       {d['user_id']}: extraction {d['extraction']}, before {d['chars_before_array']!r}, "
                      f"after {d['chars_after_array']!r}, cache_hit {d['cache_hit']}, alphabetical "
                      f"{d['list_is_alphabetical']}, equals prompt first10 {d['list_equals_prompt_first10']}")
    print('  One shortened raw-response excerpt per error type:')
    for err, e in excerpts.items():
        print(f"    [{err}] user {e['user_id']} ({e['file']}): {e['excerpt']}")
    report.update(taxonomy=taxonomy, parse_repairs=repairs, error_excerpts=excerpts)

    # ---- 2. outside-candidate ISINs --------------------------------------------------------
    print('\n## 2. ISINs in "ISIN outside candidate set" responses')
    outside = {}
    for label, run in runs.items():
        counts, per_resp = Counter(), []
        b_in_prompt = b_total = 0
        for f in run['manifest']['failures']:
            if f['error'] != 'ValueError: ISIN outside candidate set':
                continue
            u = f['user_id']
            parsed, _how = extract(f['raw_response'])
            cand = set(run['cands'][u])
            hist = set(history.get(u, {}))
            prompt_hist = isins_in(run['payload'][u])
            classes = Counter()
            for isin in parsed:
                if isin in cand:
                    c = 'a_candidate'
                elif isin in hist:
                    c = 'b_history_not_candidate'
                    b_total += 1
                    b_in_prompt += isin in prompt_hist
                elif isin in all_assets:
                    c = 'c1_dataset_asset_eligible' if isin in eligible else 'c2_dataset_asset_not_eligible'
                else:
                    c = 'd_not_in_dataset'
                classes[c] += 1
            counts.update(classes)
            per_resp.append({'user_id': u, **classes})
        total = sum(counts.values())
        resp_with_b = sum(1 for r in per_resp if r.get('b_history_not_candidate'))
        resp_only_b = sum(1 for r in per_resp
                          if r.get('b_history_not_candidate') and not any(
                              r.get(k) for k in ('c1_dataset_asset_eligible', 'c2_dataset_asset_not_eligible',
                                                 'd_not_in_dataset')))
        outside[label] = {'responses': len(per_resp), 'returned_isins': total,
                          'counts': dict(counts), 'percent': {k: pct(v, total) for k, v in counts.items()},
                          'responses_with_any_b': resp_with_b, 'responses_whose_non_candidates_are_all_b': resp_only_b,
                          'b_isins_found_in_prompt_history_block': b_in_prompt, 'b_isins_total': b_total,
                          'per_response': per_resp}
        order = ('a_candidate', 'b_history_not_candidate', 'c1_dataset_asset_eligible',
                 'c2_dataset_asset_not_eligible', 'd_not_in_dataset')
        print(f'  {label:22s} responses {len(per_resp)}, returned ISINs {total}: ' +
              ', '.join(f'{k} {counts.get(k, 0)} ({pct(counts.get(k, 0), total)})' for k in order))
        print(f'  {"":22s} responses with >=1 (b): {resp_with_b}/{len(per_resp)}; all non-candidates are (b): '
              f'{resp_only_b}/{len(per_resp)}; (b) ISINs present in the prompt history block: {b_in_prompt}/{b_total}')
    report['outside_candidate'] = outside

    # ---- 3. coverage ---------------------------------------------------------------------
    print(f'\n## 3. Candidate coverage for the {len(nonempty)} users with future purchases '
          f'(original candidate order from {first}/generations.jsonl prompts)')
    cov_rows, oracle = [], {}
    pop, lb = runs[first]['pred']['popularity'], runs[first]['pred']['latest_buy']
    for u in nonempty:
        t = truth[u]
        inside = t & set(original[u])
        repeat = {i for i in t if history.get(u, {}).get(i, 0) > 0}
        oracle_rank = sorted(inside) + [c for c in original[u] if c not in inside]
        oracle[u] = starter.ndcg10(oracle_rank, t)
        cov_rows.append({'user_id': u, 'truth': sorted(t), 'truth_in_candidates': sorted(inside),
                         'candidate_positions': {i: original[u].index(i) + 1 for i in sorted(inside)},
                         'repeat_purchases': sorted(repeat),
                         'latest_buy_hits': sorted(t & set(lb[u])), 'popularity_hits': sorted(t & set(pop[u])),
                         'oracle_ndcg_at_10': oracle[u]})
    pairs = sum(len(truth[u]) for u in nonempty)
    in_c = sum(len(r['truth_in_candidates']) for r in cov_rows)
    rep_pairs = sum(len(r['repeat_purchases']) for r in cov_rows)
    rep_set = {(r['user_id'], i) for r in cov_rows for i in r['repeat_purchases']}
    lb_hits = {(r['user_id'], i) for r in cov_rows for i in r['latest_buy_hits']}
    pop_hits = {(r['user_id'], i) for r in cov_rows for i in r['popularity_hits']}
    cand_pairs = {(r['user_id'], i) for r in cov_rows for i in r['truth_in_candidates']}
    coverage = {
        'truth_pairs': pairs, 'truth_pairs_in_candidates': in_c,
        'users_with_truth_in_candidates': sum(bool(r['truth_in_candidates']) for r in cov_rows),
        'oracle_ndcg_all_users': sum(oracle.values()) / len(users),
        'oracle_ndcg_nonempty': sum(oracle.values()) / len(nonempty),
        'repeat_truth_pairs': rep_pairs,
        'repeat_pairs_in_candidates': len(rep_set & cand_pairs),
        'latest_buy_hit_pairs': len(lb_hits), 'latest_buy_hits_that_are_repeat': len(lb_hits & rep_set),
        'popularity_hit_pairs': len(pop_hits), 'popularity_hits_that_are_repeat': len(pop_hits & rep_set),
        'latest_buy_hit_pairs_outside_candidates': len(lb_hits - cand_pairs),
        'popularity_hit_pairs_outside_candidates': len(pop_hits - cand_pairs),
        'per_user': cov_rows}
    print('  ' + json.dumps({k: v for k, v in coverage.items() if k != 'per_user'}))
    for r in cov_rows:
        print(f"    {r['user_id']}: truth {len(r['truth'])}, in candidates {len(r['truth_in_candidates'])} "
              f"{r['candidate_positions']}, repeat {len(r['repeat_purchases'])}, latest_buy hits "
              f"{len(r['latest_buy_hits'])}, popularity hits {len(r['popularity_hits'])}, "
              f"oracle {r['oracle_ndcg_at_10']:.4f}")
    report['coverage'] = coverage

    # ---- 4. changes nothing ----------------------------------------------------------------
    print('\n## 4. "Changes nothing": valid responses vs candidate_order_first10')
    unchanged, nonempty_detail = {}, {}
    for label, run in runs.items():
        method = run['method']
        valid = [u for u in users if not run['final'][u]['fallback']]
        ov = Counter(len(set(run['pred'][method][u]) & set(cof10[u])) for u in valid)
        same_set = sum(set(run['pred'][method][u]) == set(cof10[u]) for u in valid)
        same_order = sum(run['pred'][method][u] == cof10[u] for u in valid)
        same_prompt10 = sum(run['pred'][method][u] == run['cands'][u][:10] for u in valid)
        alpha = sum(run['pred'][method][u] == sorted(run['pred'][method][u]) for u in valid)
        unchanged[label] = {'valid_responses': len(valid), 'overlap_at_10_distribution': dict(sorted(ov.items())),
                            'mean_overlap_at_10': sum(k * v for k, v in ov.items()) / len(valid) if valid else None,
                            'same_set_as_candidate_order': same_set, 'same_set_same_order': same_order,
                            'equals_first10_of_this_prompt_order': same_prompt10,
                            'top10_in_alphabetical_isin_order': alpha}
        print(f'  {label:22s} ' + json.dumps(unchanged[label]))
        rows = []
        for u in nonempty:
            r = run['final'][u]
            rows.append({'user_id': u, 'status': 'fallback' if r['fallback'] else 'valid',
                         'error': r['error'],
                         'first_hit_rank_llm_top10': first_hit(run['pred'][method][u], truth[u]),
                         'first_hit_position_original_50': first_hit(original[u], truth[u]),
                         'first_hit_position_this_prompt_50': first_hit(run['cands'][u], truth[u])})
        nonempty_detail[label] = rows
    print('  Per non-empty user (status | first-hit rank in LLM top-10 | first-hit position in the original '
          '50-candidate order | in this run\'s prompt order):')
    for u in nonempty:
        cells = []
        for label in runs:
            r = next(x for x in nonempty_detail[label] if x['user_id'] == u)
            cells.append(f"{label}: {r['status']:8s} {str(r['first_hit_rank_llm_top10']):>4s} "
                         f"{str(r['first_hit_position_original_50']):>4s} {str(r['first_hit_position_this_prompt_50']):>4s}")
        print(f'    {u}  ' + ' | '.join(cells))
    report.update(changes_nothing=unchanged, nonempty_per_user=nonempty_detail)

    # ---- 5. ablation -----------------------------------------------------------------------
    base, var = args.ablation
    print(f'\n## 5. Ablation: {var} vs {base} (short-term block), from the logged prompts')
    ablation = None
    if base in runs and var in runs:
        rows = []
        for u in users:
            rb, rv = runs[base], runs[var]
            rows.append({'user_id': u, 'nonempty': u in nonempty,
                         'short_events_base': short_term_events(rb['payload'][u]),
                         'short_events_variant': short_term_events(rv['payload'][u]),
                         'input_tokens_base': rb['gen'][u]['response'].get('input_tokens'),
                         'input_tokens_variant': rv['gen'][u]['response'].get('input_tokens'),
                         'valid_base': not rb['final'][u]['fallback'], 'valid_variant': not rv['final'][u]['fallback']})
        by_len = {}
        for key, valid_key, name in (('short_events_base', 'valid_base', base),
                                     ('short_events_variant', 'valid_variant', var)):
            groups = {}
            for r in rows:
                g = groups.setdefault(bucket(r[key]), [0, 0])
                g[0] += 1
                g[1] += not r[valid_key]
            by_len[name] = {k: {'users': n, 'invalid': i, 'invalid_rate': pct(i, n)}
                            for k, (n, i) in sorted(groups.items(), key=lambda kv: BUCKETS.index(kv[0]))}
        cmp = {}
        for r in rows:
            rel = ('variant_longer' if r['short_events_variant'] > r['short_events_base'] else
                   'variant_shorter' if r['short_events_variant'] < r['short_events_base'] else 'equal')
            key = f"{'valid' if r['valid_base'] else 'invalid'}->{'valid' if r['valid_variant'] else 'invalid'}"
            cmp.setdefault(rel, Counter())[key] += 1
        tok_d = [r['input_tokens_variant'] - r['input_tokens_base'] for r in rows
                 if r['input_tokens_variant'] is not None and r['input_tokens_base'] is not None]
        toks = {name: sorted(r[k] for r in rows if r[k] is not None)
                for name, k in ((base, 'input_tokens_base'), (var, 'input_tokens_variant'))}
        tok_tercile = {}
        for name, k, vk in ((base, 'input_tokens_base', 'valid_base'), (var, 'input_tokens_variant', 'valid_variant')):
            srt = sorted(rows, key=lambda r: (r[k], r['user_id']))
            thirds = [srt[:34], srt[34:67], srt[67:]]
            tok_tercile[name] = [{'tokens_min': t[0][k], 'tokens_max': t[-1][k], 'users': len(t),
                                  'invalid': sum(not r[vk] for r in t)} for t in thirds]
        ablation = {'base': base, 'variant': var, 'per_user': rows, 'invalid_by_short_term_events': by_len,
                    'validity_transitions_by_length_change': {k: dict(v) for k, v in cmp.items()},
                    'input_tokens_variant_minus_base': {'min': min(tok_d), 'max': max(tok_d),
                                                        'median': sorted(tok_d)[len(tok_d) // 2]} if tok_d else 'not logged',
                    'input_tokens_range': {k: [v[0], v[-1]] for k, v in toks.items() if v},
                    'invalid_by_input_token_tercile': tok_tercile}
        for name, groups in by_len.items():
            print(f'  invalid by short-term events, {name}: ' +
                  ', '.join(f"{k}: {g['invalid']}/{g['users']}" for k, g in groups.items()))
        print('  validity base->variant by short-term length change: ' +
              json.dumps(ablation['validity_transitions_by_length_change']))
        print('  input tokens (logged response.input_tokens) range ' + json.dumps(ablation['input_tokens_range']) +
              f"; variant minus base {json.dumps(ablation['input_tokens_variant_minus_base'])}")
        for name, t in tok_tercile.items():
            print(f'  invalid by input-token tercile, {name}: ' +
                  ', '.join(f"[{x['tokens_min']}-{x['tokens_max']}] {x['invalid']}/{x['users']}" for x in t))
        print('  non-empty users: ' + '; '.join(
            f"{r['user_id'][:6]} {r['short_events_base']}->{r['short_events_variant']} ev, "
            f"{r['input_tokens_base']}->{r['input_tokens_variant']} tok, "
            f"{'V' if r['valid_base'] else 'I'}->{'V' if r['valid_variant'] else 'I'}" for r in rows if r['nonempty']))
    else:
        print('  skipped: ablation runs not given')
    report['ablation'] = ablation

    # ---- 6. focus user -------------------------------------------------------------------------
    u = args.focus_user
    print(f'\n## 6. User {u}')
    focus = {'user_id': u, 'truth': sorted(truth[u]),
             'original_candidate_positions': {i: (original[u].index(i) + 1 if i in original[u] else None)
                                              for i in sorted(truth[u])},
             'pre_cutoff_buy_count': {i: history.get(u, {}).get(i, 0) for i in sorted(truth[u])}, 'runs': {}}
    for label, run in runs.items():
        r, ranking = run['final'][u], run['pred'][run['method']][u]
        focus['runs'][label] = {'method': run['method'], 'status': 'fallback' if r['fallback'] else 'valid',
                                'error': r['error'],
                                'truth_rank_in_top10': {i: (ranking.index(i) + 1 if i in ranking else None)
                                                        for i in sorted(truth[u])},
                                'truth_position_in_this_prompt': {i: (run['cands'][u].index(i) + 1
                                                                      if i in run['cands'][u] else None)
                                                                  for i in sorted(truth[u])}}
    print('  ' + json.dumps({k: v for k, v in focus.items() if k != 'runs'}))
    for label, d in focus['runs'].items():
        print(f'  {label:22s} ' + json.dumps(d))
    report['focus_user'] = focus

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'\nSaved {args.out}')


if __name__ == '__main__':
    main()
