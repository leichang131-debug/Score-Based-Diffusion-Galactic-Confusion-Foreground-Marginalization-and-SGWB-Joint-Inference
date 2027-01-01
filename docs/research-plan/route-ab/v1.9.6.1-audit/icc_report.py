"""Check both reports by default. With --write rebuild the two ICC excerpts and receipt.

Only the frozen ledger and closeout are used. Independent count convolution
and sample-size sensitivity are in diagnostics.py. No simulation or training.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

AUDIT = Path(__file__).resolve().parent
ROOT = AUDIT.parents[3]
RESULT = ROOT / 'results/research/route-b/v196-first-parallel'
LEDGER = RESULT / 'tail/cost-review.json'
SUMMARY = RESULT / 'README.md'
DETAIL = LEDGER.parent / 'README.md'
RECEIPT = AUDIT / 'icc-report-check.json'
PIN = 'e5905549e3754c82929733d6dd5084576e7dbe993dd52ae45189d32d33aa2da1'
GRID = ((512, 64), (8457, 64), (2115, 256), (1058, 512), (529, 1024))
ICC = (0, 0.001, 0.01, 0.05)
BEGIN = '<!-- v1961-icc:begin -->'
END = '<!-- v1961-icc:end -->'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def index(rows, key, expected):
    values = {key(row): row for row in rows}
    require(len(rows) == len(values) and set(values) == set(expected),
            f'Missing, duplicate or unexpected keys; expected {expected}')
    return values


def probability(entry):
    # The original 512 x 64 independence case underflows in binary64.
    logp = entry['log10_joint_if_independent_layers']
    if logp < -4:
        exponent = math.floor(logp)
        return f'{10 ** (logp - exponent):.2f}e{exponent}'
    return f"{entry['joint_if_independent_layers']:.8f}"


def render(ledger):
    require(ledger['all_cost_upper_certified'] is False
            and ledger['signed_physical_design'] is None
            and ledger['may_open_development_b'] is False, 'Unexpected release state')
    grid = index(ledger['conditional_13_layer_grid'],
                 lambda row: (row['centers_per_layer'], row['repeats']), GRID)
    table = ['| 每层中心 × 重复 | 合成已测项核时 | 计 1% 回退后余秒/中心 | '
             + ' | '.join(f'ICC = {v}' for v in ICC) + ' |',
             '| --- |' + ' ---: |' * (len(ICC) + 2)]
    for n, r in GRID:
        row = grid[n, r]
        require(row['centers_all_layers'] == 13*n and row['pairs_all_layers'] == 13*n*r,
                'Wrong count denominator')
        counts = index(row['count_conditions'], lambda entry: entry['icc'], ICC)
        for rho, cell in counts.items():
            # A valid probability under the wrong ICC is a reporting error too.
            logp = 13 * math.log10(cell['marginal_both_count_gates'])
            require(math.isclose(cell['effective_pairs'], n*r / (1 + (r-1)*rho), rel_tol=1e-12)
                    and math.isclose(cell['log10_joint_if_independent_layers'], logp, abs_tol=1e-11)
                    and math.isclose(cell['joint_if_independent_layers'], 10 ** logp, rel_tol=1e-11,
                                     abs_tol=math.ulp(0.0)), 'Inconsistent scenario or joint probability')
        costs = index(row['fallback_and_cost'], lambda entry: entry['fallback_assumption'],
                      (0, .001, .005, .01))
        remaining = costs[.01]['additional_cpu_seconds_per_center']
        hours = row['replayed_partial_cpu_hours']
        table.append(f'| {n:,} × {r:,} | {hours:.3f} | {remaining:.4f} | '
                     + ' | '.join(probability(counts[rho]) for rho in ICC) + ' |')
        if (n, r) == (1058, 512):
            pct = {rho: format(c['joint_if_independent_layers'], '.4%')
                   for rho, c in counts.items()}
            summary = ('| [尾部全成本](tail/README.md) | 核对 156 个原墙钟计时，重放全尺寸合成直接投影、'
                       '归档对照、7,566 个区间和旧账本。每层 1,058 × 512 网格以 1% 回退计，'
                       f'额外余量为 {remaining:.2f} CPU 秒/中心。 | v1.9.6.1 勘误。按 G 参考率假定 13 层独立，'
                       f'两项计数条件在各层同时达标的概率为 {pct[.001]}（ICC = 0.001）和 {pct[.01]}（ICC = 0.01）。'
                       '物理功效与 48 CPU 核时全流程上界仍待核验。正式样本量待签，开发 B 保持封存。 |')
    return summary, '\n'.join(table)


def match(actual, expected):
    require(actual == expected, 'The ICC report differs from the keyed ledger')


def regression(ledger, expected):
    # Changes to source order cannot change the reports.
    test = copy.deepcopy(ledger)
    test['conditional_13_layer_grid'].reverse()
    for row in test['conditional_13_layer_grid']:
        row['count_conditions'].reverse()
        row['fallback_and_cost'].reverse()
    match(render(test), expected)

    def corrupt(kind):
        test = copy.deepcopy(ledger)
        row = next(r for r in test['conditional_13_layer_grid'] if r['repeats'] == 512)
        counts = {c['icc']: c for c in row['count_conditions']}
        if kind == 'duplicate_icc':
            counts[.01]['icc'] = .001
        elif kind == 'missing_joint':
            del counts[.01]['joint_if_independent_layers']
        elif kind == 'swapped_ledger_icc':
            counts[.01]['icc'], counts[.001]['icc'] = .001, .01
        elif kind == 'mislabelled_summary':
            match(expected[0].replace('4.2661%', '58.1086%'), expected[0])
        elif kind == 'wrong_table_column':
            match(expected[1].replace('0.04266060', '0.58108637'), expected[1])
        render(test)

    cases = ['duplicate_icc', 'missing_joint', 'swapped_ledger_icc',
             'mislabelled_summary', 'wrong_table_column']
    for case in cases:
        try:
            corrupt(case)
        except (KeyError, ValueError):
            continue
        raise RuntimeError(f'Accepted broken report: {case}')
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true', help='regenerate the two ICC excerpts and receipt')
    args = ap.parse_args()
    raw = LEDGER.read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    require(pin == PIN == json.loads((RESULT / 'closeout.json').read_bytes())['inputs_sha256']['tail'],
            'Unrecognized cost ledger')
    ledger = json.loads(raw)
    expected = render(ledger)
    checks = regression(ledger, expected)
    summary = SUMMARY.read_text(encoding='utf-8')
    detail = DETAIL.read_text(encoding='utf-8')
    old = [s for s in summary.splitlines() if s.startswith('| [尾部全成本](tail/README.md) |')]
    require(len(old) == 1 and detail.count(BEGIN) == detail.count(END) == 1,
            'Missing or duplicate report section')
    before, after = detail.split(BEGIN)
    suffix = after.split(END)[1]
    replacements = {SUMMARY: summary.replace(old[0], expected[0]),
                    DETAIL: before + BEGIN + '\n' + expected[1] + '\n' + END + suffix}
    receipt = dict(scope='Conditional count probability only, 13 independent strata',
                   source_sha256=pin, grid=GRID, icc=ICC, cells=len(ICC)*len(GRID),
                   invariant_to_reordering=True, negative_tests_rejected=checks,
                   reports_sha256={str(path.relative_to(ROOT)): hashlib.sha256(text.encode()).hexdigest()
                                   for path, text in replacements.items()})
    replacements[RECEIPT] = json.dumps(receipt, indent=2) + '\n'
    for path, text in replacements.items():
        if args.write:
            path.write_text(text, encoding='utf-8')
        match(path.read_bytes(), text.encode())
    print(f'ICC OK: {receipt["cells"]} cells, 2 reports, reversed keys, {len(checks)} rejections')


if __name__ == '__main__':
    main()
