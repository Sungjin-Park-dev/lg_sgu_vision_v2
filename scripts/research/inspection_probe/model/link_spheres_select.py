#!/usr/bin/env python3
"""Choose a looseness tau per link from the link_spheres.py fits, compare sphere sets on the 1,600 viewpoint IK
nodes, and write the chosen set as a cuRobo yml (the repo yml with only the sphere block replaced).

  link_spheres_select.py --combo 'A:default=15' --combo 'B:camera_link=10,default=15' [--write B]
"""
import os, sys, json, argparse
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _setup                                                # noqa: E402  (sys.path: subfolders, scripts/)
import link_spheres as LS                                    # noqa: E402
import link_spheres_eval as LE                               # noqa: E402

ROOT = _setup.ROOT


def parse(spec):
    name, rest = spec.split(':', 1)
    d = dict(kv.split('=') for kv in rest.split(','))
    return name, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(ROOT/'output/inspection_probe/link_spheres_20261211'))
    ap.add_argument('--combo', action='append', default=[])
    ap.add_argument('--write', default='')
    a = ap.parse_args()
    D = Path(a.dir)
    RB = LE.RB
    links = RB.collision_links
    T = {k: json.load(open(D/f'table_{k}.json')) for k in links}
    F = {k: np.load(D/f'fit_{k}.npz') for k in links}
    logf = open(D/'select.log', 'a')

    def log(*x):
        s = ' '.join(str(v) for v in x); print(s, flush=True); logf.write(s+'\n'); logf.flush()

    taus = sorted({t for k in links for t in T[k]['table']}, key=float)
    log('spheres per link (looseness bound tau, mm) | current set: spheres, surface outside, sticks out (measured max)')
    log(f'{"link":18s} ' + ' '.join(f'{t:>5s}' for t in taus) + ' | current')
    for k in links:
        c = T[k]['check']['current']
        log(f'{k:18s} ' + ' '.join(f'{T[k]["table"][t]["n"] if t in T[k]["table"] else "-":>5}' for t in taus) +
            f' | {c["n"]:3d}, {100*c["surface_outside_frac"]:4.1f}% outside (max {c["protrusion_max_mm"]:.1f} mm), '
            f'sticks out {c["loose_measured_max_mm"]:.1f} mm')
    log(f'{"total":18s} ' + ' '.join(f'{sum(T[k]["table"][t]["n"] for k in links if t in T[k]["table"]):>5d}' for t in taus)
        + f' | {sum(T[k]["check"]["current"]["n"] for k in links)}')

    combos = dict(parse(c) for c in a.combo)
    sets = {'current': None}
    for name, d in combos.items():
        sets[name] = {k: F[k][d.get(k, d.get('default'))] for k in links}
    res, nodes = LE.evaluate(sets)
    for name, r in res.items():
        n = sum(len(RB.spheres[k]) for k in links) if sets[name] is None else sum(len(v) for v in sets[name].values())
        log(f'{name:8s} {combos.get(name, "yml")} | spheres {n} | feasible nodes {r["feasible"]} (front '
            f'{r["front_feasible"]}) | views with a node {r["views_with_node"]}, with a front node '
            f'{r["views_with_front"]}, min front per view {r["front_per_view_min"]} | blocked by (IK ok, in limits): '
            f'{r["hits"]}')
    if a.write:
        d = combos[a.write]
        S = {k: F[k][d.get(k, d.get('default'))] for k in links}
        note = (f'link-enclosing spheres (link_spheres.py, 12/11), looseness tau per link (mm): '
                f'{ {k: d.get(k, d.get("default")) for k in links} }')
        Sr = LS.write_yml(S, D/f'ur20_with_camera_enclosing_{a.write}.yml', note)
        np.savez(D/f'spheres_{a.write}.npz', **Sr)
        log(f'wrote {D}/ur20_with_camera_enclosing_{a.write}.yml ({sum(len(v) for v in Sr.values())} spheres)')


if __name__ == '__main__':
    main()
