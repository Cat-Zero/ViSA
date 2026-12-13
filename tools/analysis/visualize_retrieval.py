#!/usr/bin/env python
"""Draw top-k retrieval grids (successes / failures) and failure statistics from dump_eval.py dumps.

For every --dump X.npz writes <out-dir>/<X>/{success.png, failure.png, summary.json}.

Ranking follows the FastReID protocol: cosine distance on the dumped features, and gallery images
with the same identity *and* the same camid as the query are removed. R1 / mAP are recomputed and
stored in summary.json so they can be checked against the official evaluation (metrics.json).

Selection (--select extreme):
    success = correct rank-1, highest average precision (ties: more true matches first)
    failure = wrong rank-1, lowest-ranked first correct match
Each grid shows --rows queries with distinct identities.

summary.json (over *all* failed queries, i.e. wrong rank-1):
    failure_top1_same_view_as_query_pct   wrong top-1 has the query's view (aerial / ground)
    failure_top1_same_camera_pct          wrong top-1 comes from the query's physical camera
    failure_first_true_match_rank_median  median rank (1-based) of the first correct match

Usage:
    python tools/analysis/visualize_retrieval.py \
        --dump results/dumps/CARGO/CARGO_AG.npz results/dumps/LAGPeR/LAGPeR_G2AG.npz \
        --out-dir results/vis --topk 10 --rows 2 --select extreme
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

GREEN, RED, BLUE, WHITE, TEXT = (44, 160, 44), (214, 39, 40), (31, 119, 180), (255, 255, 255), (40, 40, 40)


def load_font(size):
    for f in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
              '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
              '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf']:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def rank_all(d, device):
    """Per query: ranked valid gallery indices, match flags, AP, first-match rank."""
    qf = F.normalize(torch.from_numpy(d['qf']).float().to(device), dim=1)
    gf = F.normalize(torch.from_numpy(d['gf']).float().to(device), dim=1)
    q_pids, g_pids = d['q_pids'], d['g_pids']
    q_cam, g_cam = d['q_camids'], d['g_camids']
    out = []
    for s in range(0, len(qf), 1024):
        dist = 1 - qf[s:s + 1024] @ gf.T
        order = torch.argsort(dist, dim=1).cpu().numpy()
        for j, o in enumerate(order):
            i = s + j
            keep = ~((g_pids[o] == q_pids[i]) & (g_cam[o] == q_cam[i]))
            o = o[keep]
            match = g_pids[o] == q_pids[i]
            if not match.any():           # no valid ground truth: skipped by the protocol too
                out.append(None)
                continue
            hits = np.flatnonzero(match)
            ap = float(np.mean((np.arange(len(hits)) + 1) / (hits + 1)))
            out.append(dict(order=o, match=match, ap=ap, first=int(hits[0]) + 1, ngt=len(hits)))
    return out


def pick(cands, key, pids, rows):
    chosen, seen = [], set()
    for i in sorted(cands, key=key):
        if pids[i] in seen:
            continue
        chosen.append(i)
        seen.add(pids[i])
        if len(chosen) == rows:
            break
    return chosen


def cell(path, w, h, color, border):
    im = Image.open(path).convert('RGB').resize((w, h), Image.BILINEAR)
    c = Image.new('RGB', (w + 2 * border, h + 2 * border), color)
    c.paste(im, (border, border))
    return c


def draw_grid(d, res, queries, topk, path, kind, scale=2):
    w, h, b, pad, gap, head = 64 * scale, 128 * scale, 3 * scale, 2 * scale, 12 * scale, 15 * scale
    cw, ch = w + 2 * b + 2 * pad, h + 2 * b + 2 * pad
    W = cw * (topk + 1) + gap
    H = (ch + head) * len(queries)
    canvas = Image.new('RGB', (W, H), WHITE)
    dr = ImageDraw.Draw(canvas)
    font = load_font(11 * scale)
    for r, qi in enumerate(queries):
        y = r * (ch + head)
        q = res[qi]
        dr.text((pad, y + 1), f'query ({d["q_views"][qi]})', fill=TEXT, font=font)
        info = (f'AP {q["ap"]:.2f}' if kind == 'success' else f'first correct match: rank {q["first"]}')
        dr.text((cw + gap + pad, y + 1), info, fill=TEXT, font=font)
        canvas.paste(cell(d['q_paths'][qi], w, h, BLUE, b), (pad, y + head + pad))
        for k in range(min(topk, len(q['order']))):
            gi = q['order'][k]
            col = GREEN if q['match'][k] else RED
            canvas.paste(cell(d['g_paths'][gi], w, h, col, b), (cw * (k + 1) + gap + pad, y + head + pad))
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dump', nargs='+', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--topk', type=int, default=10)
    ap.add_argument('--rows', type=int, default=2)
    ap.add_argument('--select', choices=['extreme'], default='extreme')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    for dump in args.dump:
        name = os.path.splitext(os.path.basename(dump))[0]
        d = dict(np.load(dump, allow_pickle=False))
        res = rank_all(d, args.device)
        valid = [i for i, r in enumerate(res) if r is not None]
        succ = [i for i in valid if res[i]['match'][0]]
        fail = [i for i in valid if not res[i]['match'][0]]

        out = os.path.join(args.out_dir, name)
        os.makedirs(out, exist_ok=True)
        s_sel = pick(succ, lambda i: (-res[i]['ap'], -res[i]['ngt'], i), d['q_pids'], args.rows)
        f_sel = pick(fail, lambda i: (-res[i]['first'], i), d['q_pids'], args.rows)
        draw_grid(d, res, s_sel, args.topk, os.path.join(out, 'success.png'), 'success')
        draw_grid(d, res, f_sel, args.topk, os.path.join(out, 'failure.png'), 'failure')

        top1 = {i: res[i]['order'][0] for i in fail}
        same_view = [d['g_views'][g] == d['q_views'][i] for i, g in top1.items()]
        same_cam = [d['g_cams'][g] == d['q_cams'][i] for i, g in top1.items()]
        summary = dict(
            dump=dump, n_queries=len(res), n_valid_queries=len(valid), n_failures=len(fail),
            rank1=100 * len(succ) / len(valid), mAP=100 * float(np.mean([res[i]['ap'] for i in valid])),
            failure_top1_same_view_as_query_pct=100 * float(np.mean(same_view)) if fail else None,
            failure_top1_same_camera_pct=100 * float(np.mean(same_cam)) if fail else None,
            failure_first_true_match_rank_median=float(np.median([res[i]['first'] for i in fail])) if fail else None,
            success_queries=[dict(path=str(d['q_paths'][i]), ap=res[i]['ap']) for i in s_sel],
            failure_queries=[dict(path=str(d['q_paths'][i]), first_true_match_rank=res[i]['first']) for i in f_sel],
        )
        with open(os.path.join(out, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(f'{name}: R1 {summary["rank1"]:.2f}  mAP {summary["mAP"]:.2f}  failures {len(fail)}  '
              f'same-view {summary["failure_top1_same_view_as_query_pct"]:.1f}%  '
              f'same-cam {summary["failure_top1_same_camera_pct"]:.1f}%  '
              f'median first match {summary["failure_first_true_match_rank_median"]}  -> {out}')


if __name__ == '__main__':
    main()
