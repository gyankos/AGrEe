#!/usr/bin/env python3
"""merge_table_rows.py OLD.csv NEW_ROWS.csv OUT.csv - table_thin_v4 = table_thin_v3 + the rows of a re-measurement restricted to a route subset
(here: tune_routes measure --only outer2 --routes outer.dense --wants dense --stream 0). Only status == ok rows are added; columns are those of OLD.
The other routes of the family are NOT re-measured: a drift sample of 14 cases covering the five families showed no change of their kernels."""
import sys, pandas as pd
o = pd.read_csv(sys.argv[1], low_memory=False); n = pd.read_csv(sys.argv[2], low_memory=False); n = n[n.status == 'ok']
pd.concat([o, n[[c for c in n.columns if c in o.columns]]], ignore_index=True).to_csv(sys.argv[3], index=False)
