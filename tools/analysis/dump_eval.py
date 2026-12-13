#!/usr/bin/env python
"""Run the standard FastReID test of a trained model and dump, for every test set in
cfg.DATASETS.TESTS, the features and metadata needed for retrieval visualisation.

Writes <out-dir>/<TEST_SET>.npz with
    qf, gf            query / gallery features (float32, exactly what ReidEvaluator receives;
                      includes flip averaging if TEST.FLIP.ENABLED, but *before* AQE / re-ranking)
    q_pids, g_pids    identity labels
    q_camids, g_camids   camera ids as used by the evaluation protocol (same-ID same-cam removal)
    q_cams, g_cams    physical camera index parsed from the file name (CARGO_AG collapses camids
                      to aerial/ground, so this is the one to use for "same camera" statistics)
    q_views, g_views  'Aerial' / 'Ground'
    q_paths, g_paths  image paths
and <out-dir>/metrics.json with the official metrics printed by the evaluator.

Usage (same command-line conventions as tools/train_net.py):
    FASTREID_DATASETS=datasets python tools/analysis/dump_eval.py \
        --config-file logs/LAGPeR/unified/config.yaml --weights logs/LAGPeR/unified/model_best.pth \
        --out-dir results/dumps/LAGPeR MODEL.DEVICE cuda:0
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import torch

from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer, default_argument_parser, default_setup
from fastreid.evaluation import reid_evaluation as R
from fastreid.utils.checkpoint import Checkpointer

_LAG_CAM = re.compile(r'_c([-\d]+)')


def physical_cam(path):
    name = os.path.basename(path)
    if name.startswith('Cam'):                 # CARGO: CamX_..._pid_....jpg
        return int(name.split('_')[0][3:])
    m = _LAG_CAM.search(name)                  # LAGPeR / Market style: pid_cXX...
    return int(m.group(1)) if m else -1


def main():
    parser = default_argument_parser()
    parser.add_argument('--weights', required=True, help='trained checkpoint (.pth)')
    parser.add_argument('--out-dir', required=True, help='where the .npz dumps are written')
    args = parser.parse_args()
    args.eval_only = True
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    # keep logs / config copies out of the training directory
    cfg.OUTPUT_DIR = os.path.join(args.out_dir, 'log')
    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.freeze()
    default_setup(cfg, args)

    # --- capture paths / views in process(), dump in evaluate() -------------------------
    orig_process, orig_evaluate = R.ReidEvaluator.process, R.ReidEvaluator.evaluate

    def process(self, inputs, outputs):
        orig_process(self, inputs, outputs)
        self._predictions[-1]['paths'] = list(inputs['img_paths'])
        self._predictions[-1]['views'] = list(inputs['viewids'])

    def evaluate(self):
        p = self._predictions
        feats = torch.cat([x['feats'] for x in p]).numpy().astype(np.float32)
        pids = torch.cat([x['pids'] for x in p]).numpy()
        camids = torch.cat([x['camids'] for x in p]).numpy()
        paths = np.array(sum((x['paths'] for x in p), []))
        views = np.array(sum((x['views'] for x in p), []))
        cams = np.array([physical_cam(s) for s in paths])
        nq = self._num_query
        out = os.path.join(args.out_dir, f'{self._dump_name}.npz')
        np.savez_compressed(out, qf=feats[:nq], gf=feats[nq:], q_pids=pids[:nq], g_pids=pids[nq:],
                            q_camids=camids[:nq], g_camids=camids[nq:], q_cams=cams[:nq], g_cams=cams[nq:],
                            q_views=views[:nq], g_views=views[nq:], q_paths=paths[:nq], g_paths=paths[nq:],
                            num_query=nq)
        print(f'[dump_eval] wrote {out}: {nq} queries, {len(feats) - nq} gallery images')
        return orig_evaluate(self)

    R.ReidEvaluator.process, R.ReidEvaluator.evaluate = process, evaluate

    orig_build = DefaultTrainer.build_evaluator.__func__

    def build_evaluator(cls, cfg_, dataset_name, output_dir=None):
        loader, ev = orig_build(cls, cfg_, dataset_name, output_dir)
        ev._dump_name = dataset_name
        return loader, ev

    DefaultTrainer.build_evaluator = classmethod(build_evaluator)
    # -------------------------------------------------------------------------------------

    model = DefaultTrainer.build_model(cfg)
    Checkpointer(model).load(cfg.MODEL.WEIGHTS)
    res = DefaultTrainer.test(cfg, model)
    res = {k: {m: float(v) for m, v in d.items()} for k, d in res.items()}
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
