#!/usr/bin/env python3
"""Merge the parts of a run_exp3.py run into ONE table with the columns session, core (from the tag / meta.json), tag; failed items are listed. 
  routes: <out>/table_exp3_routes.csv   (every row keeps its ms and the spread columns; rows of different sessions are REPEATS of the same (case, route, want))
  e2e:    <out>/e2e_<arm>.csv           (one file per arm, with session, rep, case)
usage: merge_exp3.py <out_dir>"""
import glob, json, os, re, sys
import pandas as pd

def main(out):
    meta = json.load(open(os.path.join(out, 'meta.json'))); mode = meta.get('mode'); smap = {int(k): v for k, v in meta.get('session_core', {}).items()}
    parts = sorted(glob.glob(os.path.join(out, 'parts', '*.csv'))); fr = {}
    for p in parts:
        tag = os.path.basename(p)[:-4]; m = re.match(r's(\d+)_(.*)', tag)
        if not m: continue
        s = int(m.group(1)); rest = m.group(2)
        try: d = pd.read_csv(p, low_memory=False)
        except Exception as e: print('unreadable', p, e); continue
        d['session'] = s; d['core'] = smap.get(s, -1); d['tag'] = tag
        if mode == 'e2e':
            mm = re.match(r'(.*)_r(\d+)_(\w+)$', rest); d['case_id'] = mm.group(1); d['rep'] = int(mm.group(2)); arm = mm.group(3)
        else: arm = 'routes'
        fr.setdefault(arm, []).append(d)
    for arm, L in fr.items():
        D = pd.concat(L, ignore_index=True); path = os.path.join(out, 'table_exp3_routes.csv' if arm == 'routes' else f'e2e_{arm}.csv'); D.to_csv(path, index=False)
        print(f'{arm}: {len(L)} parts, {len(D)} rows -> {path}' + (f'; sessions {sorted(D.session.unique())}; status {D.status.value_counts().to_dict()}' if 'status' in D else ''))
    done = {os.path.basename(x) for x in glob.glob(os.path.join(out, 'done', '*'))}; allp = {os.path.basename(p)[:-4] for p in parts}
    print('items with a part but no done marker:', sorted(allp - done)[:10])

if __name__ == '__main__': main(sys.argv[1])
