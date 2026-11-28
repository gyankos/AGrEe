#!/usr/bin/env python3
"""Merge the parts of a run_experiment3.py run into ONE table with the columns session, core (from the tag / meta.json), tag; failed items are listed. 
  routes: <out>/table_exp3_routes.csv   (every row keeps its ms and the spread columns; rows of different sessions are REPEATS of the same (case, route, want))
  e2e:    <out>/e2e_<arm>.csv           (one file per arm, with session, rep, case)
  table:  <out>/table_reps.csv.gz   one slim row per REPETITION (case, route, want, thr, status, ms, rep_idx, session, core): the repeated rows the model derives the spread / jitter from
          <out>/table_cells.csv.gz  one row per (case, route, want, thr) with every feature column (once) and ms = the median of all repetitions of all sessions (the historical table format: ablation.py / tune_routes read it)
usage: merge_exp3.py <out_dir>"""
import glob, json, os, re, sys
import pandas as pd

def merge_table(out, smap):
    """streams the parts one at a time (a full table is ~1 GB of repetition rows with all feature columns): the slim repetition rows of all parts, and the feature columns once per cell"""
    parts = sorted(glob.glob(os.path.join(out, 'parts', '*.csv'))); slim = []; static = {}; seen = set(); KEY = ['case', 'route', 'want', 'thr']
    for p in parts:
        m = re.match(r's(\d+)_', os.path.basename(p))
        if not m: continue
        s = int(m.group(1))
        try: d = pd.read_csv(p, low_memory=False)
        except Exception as e: print('unreadable', p, e); continue
        if 'thr' not in d: d['thr'] = 1
        d['thr'] = d['thr'].fillna(1); d['session'] = s; d['core'] = smap.get(s, -1)
        if 'rep_idx' not in d: d['rep_idx'] = 0
        slim.append(d[KEY + ['status', 'ms', 'rep_idx', 'session', 'core']])
        f = d[d.rep_idx == 0]; f = f[[tuple(k) not in seen for k in f[KEY].itertuples(index=False)]]   # the feature columns of a cell once (they do not depend on the session)
        seen.update(tuple(k) for k in f[KEY].itertuples(index=False)); static[p] = f.drop(columns=['rep_idx', 'session', 'core'], errors='ignore')
    R = pd.concat(slim, ignore_index=True); R.to_csv(os.path.join(out, 'table_reps.csv.gz'), index=False)
    ok = R[R.status == 'ok']; med = ok.groupby(KEY, sort=False).ms.agg(['median', 'count', 'std']).reset_index().rename(columns={'median': 'ms_median', 'count': 'n_reps', 'std': 'ms_sd'})
    C = pd.concat(list(static.values()), ignore_index=True).drop_duplicates(KEY).merge(med, how='left', on=KEY)
    C['ms'] = C['ms_median'].where(C['ms_median'].notna(), C['ms']); C = C.drop(columns=['ms_median'])   # a cell without an ok repetition keeps its first row's ms (-1 for a failure)
    C.to_csv(os.path.join(out, 'table_cells.csv.gz'), index=False)
    print(f'table: {len(parts)} parts, {len(R)} repetition rows over sessions {sorted(R.session.unique())} -> table_reps.csv.gz; {len(C)} cells -> table_cells.csv.gz; status {R.status.value_counts().to_dict()}')
    print('repetitions per ok cell:', ok.groupby(KEY).size().value_counts().sort_index().head(8).to_dict())

def main(out):
    meta = json.load(open(os.path.join(out, 'meta.json'))); mode = meta.get('mode'); smap = {int(k): v for k, v in meta.get('session_core', {}).items()}
    if mode == 'table': merge_table(out, smap); return
    parts = sorted(glob.glob(os.path.join(out, 'parts', '*.csv'))); fr = {}
    for p in parts:
        tag = os.path.basename(p)[:-4]; m = re.match(r's(\d+)_(.*)', tag)
        if not m: continue
        s = int(m.group(1)); rest = m.group(2)
        try: d = pd.read_csv(p, low_memory=False)
        except Exception as e: print('unreadable', p, e); continue
        d = d.assign(session=s, core=smap.get(s, -1), tag=tag)
        if mode == 'e2e':
            mm = re.match(r'(.*)_r(\d+)_(\w+)$', rest); d = d.assign(case_id=mm.group(1), rep=int(mm.group(2))); arm = mm.group(3)
        else: arm = 'routes'
        fr.setdefault(arm, []).append(d)
    if mode == 'e2e' and os.path.exists(os.path.join(out, 'runlog.csv')):     # items that did not deliver: failed / timed out / killed by the memory limit -> e2e_missing.csv (tag, arm, case, rc, reason); the figures draw them as missing points
        miss = []; rl = pd.read_csv(os.path.join(out, 'runlog.csv')).drop_duplicates('tag', keep='last')      # the LAST attempt of a tag decides; a tag that delivered a part (a later retry succeeded) is not missing
        for r in rl.itertuples():
            mm = re.match(r's(\d+)_(.*)_r(\d+)_(\w+)$', str(r.tag))
            if mm and int(r.rc) != 0 and not os.path.exists(os.path.join(out, 'parts', str(r.tag) + '.csv')): miss.append(dict(tag=r.tag, arm=mm.group(4), case_id=mm.group(2), rep=int(mm.group(3)), rc=int(r.rc), reason='timeout' if int(r.rc) == 124 else ('killed (memory limit / OOM)' if int(r.rc) in (-9, 137, -6, 134) else f'failed rc={int(r.rc)}')))
        pd.DataFrame(miss, columns=['tag', 'arm', 'case_id', 'rep', 'rc', 'reason']).to_csv(os.path.join(out, 'e2e_missing.csv'), index=False); print(f'{len(miss)} items did not deliver -> e2e_missing.csv')
    for arm, L in fr.items():
        D = pd.concat(L, ignore_index=True); path = os.path.join(out, 'table_exp3_routes.csv' if arm == 'routes' else f'e2e_{arm}.csv'); D.to_csv(path, index=False)
        print(f'{arm}: {len(L)} parts, {len(D)} rows -> {path}' + (f'; sessions {sorted(D.session.unique())}; status {D.status.value_counts().to_dict()}' if 'status' in D else ''))
    done = {os.path.basename(x) for x in glob.glob(os.path.join(out, 'done', '*'))}; allp = {os.path.basename(p)[:-4] for p in parts}
    print('items with a part but no done marker:', sorted(allp - done)[:10])

if __name__ == '__main__': main(sys.argv[1])
