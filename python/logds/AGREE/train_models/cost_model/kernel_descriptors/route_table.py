"""The route -> kernel table of the audit scripts. It is generated from a run of the C++ program (probegen/record.py), never written by hand:
  mise run hw routes            writes hw_results/<run>/routes/route_kernels.json
load() takes $LOGDS_ROUTE_KERNELS when set, else the newest generated table under $HW_OUT (default: the project's hw_results)."""
import glob, json, os


def path():
    if os.environ.get('LOGDS_ROUTE_KERNELS'): return os.environ['LOGDS_ROUTE_KERNELS']
    root = os.path.dirname(os.path.abspath(__file__))
    while root != os.path.dirname(root) and not os.path.isdir(os.path.join(root, 'src', 'computation_graph')): root = os.path.dirname(root)
    found = glob.glob(os.path.join(os.environ.get('HW_OUT') or os.path.join(root, 'hw_results'), '*', 'routes', 'route_kernels.json'))
    if not found: raise SystemExit('no generated route table: run `mise run hw routes` first, or set LOGDS_ROUTE_KERNELS to one')
    return max(found, key=os.path.getmtime)


def load():
    with open(path()) as f: return json.load(f)
