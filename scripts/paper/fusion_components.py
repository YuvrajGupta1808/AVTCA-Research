#!/usr/bin/env python
"""Members of the fused system taken out one at a time, under both decoders (JAIHC manuscript,
Sections 5.4.1 and 5.4.3; Online Resource 1, Table S13).

For the three seeds of the audio-visual network, with the segment Transformer of the same seed and the
gradient-boosting model, this computes the test top-1 accuracy of

  * AVB-Engage: network + Transformer + gradient boosting at the fixed weights 0.6 / 0.2 / 0.2;
  * the same fusion with the audio tokens of the network set to zero (its video-only condition; logits
    from results/paper_jaihc/sigtest/A_av_s<seed>.npz, written by significance_tests.py collect);
  * the two behavior models without the network, at 0.5 / 0.5;
  * the three models at exact thirds (the reference without any weight choice),

each decoded twice: with expected-level thresholds fitted on validation (fuse_members.fit_thresholds, the
rule of the paper) and with argmax (nothing fitted). It then compares the systems on the same test clips:
the exact McNemar test per seed (Holm-adjusted over the three seeds) and the participant-level bootstrap
of participant_bootstrap.py (26 participants, 20,000 draws, per-clip correctness averaged over the seeds).

Reads stored outputs only (no training, no GPU). Output: results/paper_jaihc/fusion_components.json
Usage: python scripts/paper/fusion_components.py [--draws 20000] [--seed 0]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import springer_analysis as sa  # noqa: E402  (also puts scripts/fullclip on sys.path)
from fuse_members import align_members, load, metrics  # noqa: E402
from participant_bootstrap import bootstrap, participant_of, summarise  # noqa: E402
from significance_tests import holm, mcnemar  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'paper_jaihc', 'fusion_components.json')
SIGTEST = os.path.join(ROOT, 'results', 'paper_jaihc', 'sigtest')
TF_CONFIG = 'T7_d64_L2_lr1e3'
SPLITS = ('validation', 'testing')
# name -> (neural member, weights for network / Transformer / gradient boosting)
SYSTEMS = {
    'avb_engage': ('audio_video', (0.6, 0.2, 0.2)),
    'video_only_network_fusion': ('video_only', (0.6, 0.2, 0.2)),
    'behavior_models_only': (None, (0.0, 0.5, 0.5)),
    'equal_thirds': ('audio_video', (1 / 3, 1 / 3, 1 / 3)),
}
# (first system, its decoder, second system, its decoder): first minus second
COMPARISONS = {
    'audio_in_fusion_thresholds': ('avb_engage', 'thresholds', 'video_only_network_fusion', 'thresholds'),
    'audio_in_fusion_argmax': ('avb_engage', 'argmax', 'video_only_network_fusion', 'argmax'),
    'network_in_fusion_thresholds': ('avb_engage', 'thresholds', 'behavior_models_only', 'thresholds'),
    'network_in_fusion_argmax': ('avb_engage', 'argmax', 'behavior_models_only', 'argmax'),
    'network_equal_thirds_thresholds': ('equal_thirds', 'thresholds', 'behavior_models_only', 'thresholds'),
    'network_equal_thirds_argmax': ('equal_thirds', 'argmax', 'behavior_models_only', 'argmax'),
    'decoding_on_fusion': ('avb_engage', 'thresholds', 'avb_engage', 'argmax'),
}


def softmax(logits):
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def video_only_member(seed, av):
    """The network of one seed with its audio tokens zeroed, in the clip order of the audio-visual member."""
    z = np.load(os.path.join(SIGTEST, f'A_av_s{seed}.npz'))
    out = {}
    for s in SPLITS:
        assert np.array_equal(z[f'{s}_y'], av[f'{s}_y']), f'seed {seed}: sigtest {s} labels differ from the member'
        # the stored audio + video logits must be the member's own: same clips, same order
        assert np.allclose(softmax(z[f'{s}_none']), av[s], atol=1e-5), f'seed {seed}: sigtest {s} order differs'
        out[s] = softmax(z[f'{s}_video_only'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--draws', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()

    gbm = load(os.path.join(sa.FC, 'gbm', 'probs.npz'))
    pred = {name: dict(thresholds=[], argmax=[]) for name in SYSTEMS}
    res = {name: dict(neural_member=str(neural), weights=list(w), thresholds=dict(per_seed=[], fitted=[]),
                      argmax=dict(per_seed=[])) for name, (neural, w) in SYSTEMS.items()}
    keys = y = None
    for s in sa.SEEDS:
        av = load(os.path.join(sa.FC, f'A_av_s{s}', 'context', 'logits.npz'))
        tf = load(os.path.join(sa.FC, 'segtf', f'{TF_CONFIG}_s{s}', 'logits.npz'))
        align_members([av, tf, gbm], [f'A_av_s{s}', f'{TF_CONFIG}_s{s}', 'gbm'])
        neural = dict(audio_video=av, video_only=video_only_member(s, av))
        yv, yt = av['validation_y'], av['testing_y']
        if keys is None:
            keys, y = av['testing_keys'], yt
        assert np.array_equal(keys, av['testing_keys']) and np.array_equal(y, yt)
        for name, (which, w) in SYSTEMS.items():
            n = neural[which] if which else dict(validation=0.0, testing=0.0)
            pv = w[0] * n['validation'] + w[1] * tf['validation'] + w[2] * gbm['validation']
            pt = w[0] * n['testing'] + w[1] * tf['testing'] + w[2] * gbm['testing']
            p_thr, th = sa.fitted_pred(pv, yv, pt)
            p_arg = pt.argmax(1)
            pred[name]['thresholds'].append(p_thr)
            pred[name]['argmax'].append(p_arg)
            res[name]['thresholds']['per_seed'].append(metrics(p_thr, yt))
            res[name]['thresholds']['fitted'].append(th.tolist())
            res[name]['argmax']['per_seed'].append(metrics(p_arg, yt))
    for r in res.values():
        for dec in ('thresholds', 'argmax'):
            for k in ('top1', 'adj', 'mae', 'f1'):
                r[dec][k] = sa.mean_sd([m[k] for m in r[dec]['per_seed']])

    part = np.array([participant_of(k) for k in keys])
    names = list(COMPARISONS)
    correct = {n: (np.mean([p == y for p in pred[a_][da]], axis=0), np.mean([p == y for p in pred[b_][db]], axis=0))
               for n, (a_, da, b_, db) in COMPARISONS.items()}
    units, idx, draws = bootstrap([correct[n] for n in names], part, a.draws, a.seed)
    comp = {}
    for k, n in enumerate(names):
        a_, da, b_, db = COMPARISONS[n]
        per_seed = [mcnemar(pa, pb, y) for pa, pb in zip(pred[a_][da], pred[b_][db])]
        for r, adj in zip(per_seed, holm([r['p'] for r in per_seed])):
            r['p_holm'] = adj
        A, B = correct[n]
        # per participant from integer counts of correct (clip, seed) pairs, so that a tie is exactly zero
        ca = np.sum([p == y for p in pred[a_][da]], axis=0)
        cb = np.sum([p == y for p in pred[b_][db]], axis=0)
        per_part = np.array([100 * (int(ca[idx[u]].sum()) - int(cb[idx[u]].sum())) / (len(sa.SEEDS) * len(idx[u]))
                             for u in units])
        comp[n] = dict(first=f'{a_} ({da})', second=f'{b_} ({db})', per_seed=per_seed,
                       participant_bootstrap=summarise(per_part, draws[k], 100 * (A.mean() - B.mean())))
    out = dict(description='Fusion with one member removed, under both decoders; first minus second, top-1 points.',
               n_test_clips=int(len(y)), n_participants=int(len(units)), draws=a.draws, rng_seed=a.seed,
               systems=res, comparisons=comp)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)

    def seeds_of(d):
        return ' / '.join('%.2f' % m['top1'] for m in d['per_seed'])

    for name, r in res.items():
        t, g = r['thresholds'], r['argmax']
        print(f"{name:28s} thresholds {t['top1'][0]:.2f} +- {t['top1'][1]:.2f} ({seeds_of(t)})"
              f"   argmax {g['top1'][0]:.2f} +- {g['top1'][1]:.2f} ({seeds_of(g)})")
    for n, c in comp.items():
        b = c['participant_bootstrap']
        seeds = '  '.join(f"{r['delta']:+.2f} (p {r['p']:.4f}, Holm {r['p_holm']:.4f})" for r in c['per_seed'])
        print(f"{n:34s} {b['point']:+.2f}  [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]  "
              f"better {b['participants_better']} worse {b['participants_worse']}  |  {seeds}")
    print('wrote', a.out)


if __name__ == '__main__':
    main()
