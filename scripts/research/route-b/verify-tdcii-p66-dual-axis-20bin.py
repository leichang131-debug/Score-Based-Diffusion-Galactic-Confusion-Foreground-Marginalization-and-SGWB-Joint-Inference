#!/usr/bin/env python3
"""Independent full-chain verification of the additional 20-bin display."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    repo = args.repo.resolve()
    base = repo / 'results/research/route-b/p66-tdcii-truth-grid'
    old, new = base / 'dual-axis', base / 'dual-axis-20bin'
    data80, data20 = read(old/'plot-data.json'), read(new/'plot-data.json')
    manifest80, manifest20 = read(old/'plots-manifest.json'), read(new/'plots-manifest.json')
    receipt80 = read(old/'verification.json')
    require(receipt80['passed'], 'Original independent verification did not pass')
    require(digest(old/'plot-data.json') == receipt80['plot_data_sha256'], 'Old data changed')
    require(digest(old/'plots-manifest.json') == receipt80['manifest_sha256'], 'Old manifest changed')
    for folder, manifest, renderer in ((old, manifest80, 'plot-tdcii-p66-dual-axis.py'),
                                      (new, manifest20, 'plot-tdcii-p66-dual-axis-20bin.py')):
        require(digest(folder/'plot-data.json') == manifest['plot_data_sha256'], 'Data hash changed')
        require(digest(repo/'scripts/research/route-b'/renderer) == manifest['script_sha256'],
                'Renderer hash changed')
        for filename, expected in manifest['artifacts'].items():
            require(digest(folder/filename) == expected, 'Artifact changed: '+filename)
    require(data20['source_80bin'] == {'plot_data_sha256': digest(old/'plot-data.json'),
                                     'manifest_sha256': digest(old/'plots-manifest.json')}, 'Source mismatch')
    for key in ('inputs', 'chains', 'training_seeds', 'parameter_order', 'truth'):
        require(data20[key] == data80[key], 'Changed identity: '+key)
    require(len(data20['panels']) == len(data80['panels']) == 10, 'Expected ten parameters')
    samples = {}
    for cell in ('G', 'P'):
        info = data20['chains'][cell]
        for path, expected in info['files'].items():
            require(digest(repo/path) == expected, 'Changed chain evidence: '+path)
        cp, = [repo/p for p in info['files'] if p.endswith('checkpoint.npz')]
        audit, receipt = read(cp.with_name('audit.json')), read(cp.with_name('verification-receipt.json'))
        require(audit['passed'] and receipt['passed'], 'Unaccepted chain')
        require(digest(cp) == audit['checkpoint_sha256'] == receipt['checkpoint_sha256'], 'Chain hash mismatch')
        with np.load(cp, allow_pickle=False) as archive:
            require(json.loads(archive['identity'].item()) == audit['identity'] == receipt['identity'],
                    'Chain identity mismatch')
            samples[cell] = archive['draws'][:, audit['warmup']:, :].reshape(-1, 10).copy()
        require(len(samples[cell]) == info['retained_states'] == 97280, 'Retention mismatch')
    report, errors = [], []
    for i, (a, b) in enumerate(zip(data80['panels'], data20['panels'])):
        for key in a:
            if key not in ('histogram_edges', 'histograms'):
                require(a[key] == b[key], f'Changed PF/source/coordinate: {i}/{key}')
        edges = np.asarray(b['histogram_edges'])
        np.testing.assert_array_equal(edges, np.asarray(a['histogram_edges'])[::4])
        require(len(edges) == 21 and np.all(np.diff(edges)>0), 'Not exactly twenty bins')
        cell_reports = {}
        for cell in ('G', 'P'):
            h80, h20 = a['histograms'][cell], b['histograms'][cell]
            values = samples[cell][:, i]
            counts, _ = np.histogram(values, bins=edges)
            np.testing.assert_array_equal(counts, h20['counts'])
            np.testing.assert_array_equal(counts, np.asarray(h80['counts']).reshape(20,4).sum(axis=1))
            require(counts.sum() == len(values), 'Lost posterior samples')
            density = counts/(len(values)*np.diff(edges))
            np.testing.assert_array_equal(density, h20['density'])
            integral = float(np.sum(density*np.diff(edges)))
            require(abs(integral-1) < 1e-12, 'Histogram not normalized')
            errors.append(abs(integral-1))
            require(density.max() <= b['ylim_right'][1], 'Histogram clipped by fixed y scale')
            left, right = int(np.sum(values < b['xlim'][0])), int(np.sum(values > b['xlim'][1]))
            require(left/len(values) == h20['omitted_left_fraction'] == h80['omitted_left_fraction'],
                    'Left tail changed')
            require(right/len(values) == h20['omitted_right_fraction'] == h80['omitted_right_fraction'],
                    'Right tail changed')
            cell_reports[cell] = {'integral': integral, 'samples': len(values),
                                  'omitted_left_count': left, 'omitted_right_count': right}
        report.append({'parameter': b['name'], 'bins': 20, 'cells': cell_reports})
    reference_limits = next(iter(manifest80['rendered_limits'].values()))
    require(len(manifest20['rendered_limits']) == 4, 'Expected four figures')
    require(all(x == reference_limits for x in manifest20['rendered_limits'].values()), 'Changed displayed limits')
    output = {'schema': 'p66-20bin-independent-verification-v1', 'passed': True,
              'verifier_sha256': digest(__file__), 'plot_data_sha256': digest(new/'plot-data.json'),
              'manifest_sha256': digest(new/'plots-manifest.json'), 'original_receipt_sha256': digest(old/'verification.json'),
              'max_histogram_integral_error': max(errors), 'panels': report,
              'checks': {'raw_full_chain_counts_recomputed': True, 'twenty_bins_every_panel': True,
                         'four_adjacent_80bin_counts_merged_exactly': True, 'full_sample_normalization': True,
                         'PF_curves_truth_weights_unchanged': True, 'x_and_both_y_axes_unchanged': True,
                         'tail_mass_unchanged': True, 'original_80bin_artifacts_unchanged': True,
                         'all_new_artifact_hashes': True},
              'scope': 'Read-only raw-chain and artifact verification; no sampling, training, or likelihood evaluation.'}
    (new/'verification.json').write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'passed': True, 'max_integral_error': max(errors), 'receipt': str(new/'verification.json')}, indent=2))


if __name__ == '__main__':
    main()
