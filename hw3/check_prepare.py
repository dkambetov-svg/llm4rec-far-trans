#!/usr/bin/env python3
"""Verify three prepare-only arms without importing a ranker or exposing records.

Exit zero only when all checks pass. Both stdout and --output contain the same
aggregate-only JSON report, including on malformed or missing input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


ARMS = ('mixed', 'split_semantic', 'split_neutral')
EXPECTED_USERS = 100
STAGE = 'prepare_only_no_inference'


class InvalidInput(ValueError):
    """An error whose message is a fixed, privacy-safe code."""


def require(condition, code):
    if not condition:
        raise InvalidInput(code)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate_json_key')
        result[key] = value
    return result


def reject_constant(_value):
    raise InvalidInput('nonfinite_json_number')


def finite_float(value):
    number = float(value)
    require(math.isfinite(number), 'nonfinite_json_number')
    return number


def loads(text):
    return json.loads(text, object_pairs_hook=unique_object,
                      parse_constant=reject_constant, parse_float=finite_float)


def canonical(value):
    # Match starter.py exactly: default separators and ensure_ascii=True.
    return json.dumps(value, sort_keys=True, allow_nan=False)


def equal(left, right):
    # JSON serialization also distinguishes booleans from numeric values.
    return canonical(left) == canonical(right)


def protocol_digest(protocol):
    body = {key: value for key, value in protocol.items() if key != 'protocol_hash'}
    return hashlib.sha256(canonical(body).encode()).hexdigest()


def source_config(protocol):
    """Allowlist configuration; never copy arbitrary protocol fields or IDs."""
    result = {'expected_users': EXPECTED_USERS, 'stage': STAGE}
    for key in ('cutoff', 'end_exclusive'):
        value = protocol.get(key)
        if type(value) is str and re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
            result[key] = value
    for key in ('candidate_count', 'k'):
        value = protocol.get(key)
        if type(value) is int and value > 0:
            result[key] = value
    if protocol.get('cohort_selection') in ('warm', 'all'):
        result['cohort_selection'] = protocol['cohort_selection']
    if type(protocol.get('exclude_seen')) is bool:
        result['exclude_seen'] = protocol['exclude_seen']
    return result


def read_arm(directory):
    protocol = loads((directory / 'protocol.json').read_text(encoding='utf-8'))
    require(type(protocol) is dict, 'invalid_protocol_object')
    digest = protocol.get('protocol_hash')
    require(type(digest) is str and re.fullmatch(r'[0-9a-f]{64}', digest),
            'invalid_protocol_hash')
    users = protocol.get('users')
    require(type(users) is list and all(type(uid) is str and uid for uid in users),
            'invalid_protocol_users')
    require(type(protocol.get('candidate_count')) is int
            and protocol['candidate_count'] >= 10, 'invalid_candidate_count')
    rows, payloads = [], []
    with (directory / 'ranker_prompts.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            require(bool(line.strip()), 'blank_jsonl_record')
            row = loads(line)
            require(type(row) is dict, 'invalid_prompt_record')
            require(type(row.get('user_id')) is str and row['user_id'],
                    'invalid_prompt_user')
            require(row.get('stage') == STAGE, 'not_prepare_only_stage')
            require('protocol_hash' not in row or row['protocol_hash'] == digest,
                    'row_protocol_hash_mismatch')
            prompt = row.get('prompt')
            require(type(prompt) is str and '\n' in prompt, 'invalid_prompt_text')
            instruction, body = prompt.split('\n', 1)
            require(bool(instruction.strip()), 'missing_prompt_instruction')
            payload = loads(body)
            require(type(payload) is dict, 'invalid_prompt_payload')
            candidates = payload.get('candidate_assets')
            require(type(candidates) is list and len(candidates) == protocol['candidate_count'],
                    'invalid_candidate_assets')
            require(all(type(asset) is dict and type(asset.get('ISIN')) is str
                        and asset['ISIN'] for asset in candidates), 'invalid_candidate_record')
            require(len({asset['ISIN'] for asset in candidates}) == len(candidates),
                    'duplicate_candidates')
            rows.append(row)
            payloads.append(payload)
    return protocol, rows, payloads


def restore_neutral(payload):
    require('block_a' in payload and 'block_b' in payload, 'missing_neutral_blocks')
    require('long_term_preferences' not in payload and 'short_term_interest' not in payload,
            'ambiguous_neutral_blocks')
    result = dict(payload)
    result['long_term_preferences'] = result.pop('block_a')
    result['short_term_interest'] = result.pop('block_b')
    return result


def reconstruct_mixed(payload):
    require('long_term_preferences' in payload and 'short_term_interest' in payload,
            'missing_semantic_blocks')
    long_term = payload['long_term_preferences']
    short_term = payload['short_term_interest']
    require(type(long_term) is dict and set(long_term) == {'buy_counts'},
            'invalid_long_term_block')
    require(type(short_term) is dict
            and set(short_term) == {'buy_events_oldest_to_newest', 'most_recent_buy'},
            'invalid_short_term_block')
    require(type(long_term['buy_counts']) is list
            and type(short_term['buy_events_oldest_to_newest']) is list,
            'invalid_history_lists')
    result = {key: value for key, value in payload.items()
              if key not in ('long_term_preferences', 'short_term_interest')}
    require(not set(result).intersection({'buy_history_counts',
                                         'recent_buy_events_oldest_to_newest',
                                         'most_recent_buy'}), 'ambiguous_history_fields')
    result.update(buy_history_counts=long_term['buy_counts'],
                  recent_buy_events_oldest_to_newest=short_term['buy_events_oldest_to_newest'],
                  most_recent_buy=short_term['most_recent_buy'])
    return result


def verify(prepare_dir):
    report = {'passed': False, 'protocol_hash': None, 'checks': {},
              'arms': {}, 'source_config': {}, 'errors': []}
    loaded = {}
    for arm in ARMS:
        try:
            protocol, rows, payloads = read_arm(prepare_dir / arm)
            loaded[arm] = (protocol, rows, payloads)
            ids = [row['user_id'] for row in rows]
            checks = {
                'exactly_100_unique_users': len(ids) == EXPECTED_USERS == len(set(ids)),
                'protocol_users_match_prompt_order': equal(protocol['users'], ids),
                'protocol_hash_recomputed': protocol_digest(protocol) == protocol['protocol_hash'],
                'cutoff_matches_protocol': all(payload.get('cutoff_exclusive') == protocol.get('cutoff')
                                               for payload in payloads),
            }
            report['arms'][arm] = {
                'user_count': len(rows),
                'average_prompt_characters': (sum(len(row['prompt']) for row in rows) / len(rows)
                                              if rows else None),
                'checks': checks,
            }
            report['source_config'][arm] = source_config(protocol)
        except (OSError, UnicodeError, ValueError, TypeError, RecursionError, OverflowError) as exc:
            code = str(exc) if isinstance(exc, InvalidInput) else 'unreadable_or_invalid_input'
            report['errors'].append({'arm': arm, 'code': code})
    if len(loaded) == len(ARMS):
        mixed_protocol, mixed_rows, mixed_payloads = loaded['mixed']
        protocols = [loaded[arm][0] for arm in ARMS]
        hashes_match = len({protocol['protocol_hash'] for protocol in protocols}) == 1
        report['checks']['same_protocol_hash'] = hashes_match
        if hashes_match:
            report['protocol_hash'] = mixed_protocol['protocol_hash']
        report['checks']['same_protocol_contents'] = all(equal(mixed_protocol, protocol)
                                                         for protocol in protocols)
        mixed_ids = [row['user_id'] for row in mixed_rows]
        report['checks']['same_user_ids_and_order'] = all(
            equal(mixed_ids, [row['user_id'] for row in loaded[arm][1]]) for arm in ARMS)
        same_lengths = len({len(loaded[arm][2]) for arm in ARMS}) == 1
        report['checks']['candidate_assets_exact_and_ordered'] = same_lengths and all(
            equal(mixed_payload['candidate_assets'], loaded[arm][2][index]['candidate_assets'])
            for index, mixed_payload in enumerate(mixed_payloads) for arm in ARMS)
        try:
            semantic = loaded['split_semantic'][2]
            restored = [restore_neutral(payload) for payload in loaded['split_neutral'][2]]
            report['checks']['neutral_restores_semantic_payload'] = equal(semantic, restored)
            reconstructed = [reconstruct_mixed(payload) for payload in semantic]
            report['checks']['semantic_reconstructs_mixed_payload'] = equal(mixed_payloads, reconstructed)
        except InvalidInput as exc:
            report['errors'].append({'code': str(exc)})
    report['passed'] = (not report['errors'] and len(loaded) == len(ARMS)
                        and all(report['checks'].values())
                        and all(all(arm['checks'].values()) for arm in report['arms'].values()))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-dir', type=Path, default=Path('outputs/hw3/prepare'))
    parser.add_argument('--output', type=Path, default=Path('hw3/prepare_check.json'))
    args = parser.parse_args(argv)
    report = verify(args.prepare_dir)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    except (OSError, UnicodeError):
        report['passed'] = False
        report['errors'].append({'code': 'report_write_failed'})
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
