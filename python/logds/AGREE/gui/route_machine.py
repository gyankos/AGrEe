"""route_machine.py - the constants of the simulated machine (machine_constants.json: probed, then refined in the Hardware tab) as the machine file of the C++ route decision (config/machine.conf, read through
$LOGDS_MACHINE by hw/machine.hpp).

The two were measured separately and stay two files. This makes a COPY of the decision's file in which the values both know come from the constants; everything the simulator has no constant for (page-touch costs, size
tier, latency and bandwidth curves) keeps its value. config/machine.conf itself is never written: a run uses the copy when it is told to.

    python route_machine.py machine_constants.json [--base config/machine.conf] [--out refined.conf]          without --out: only the comparison
"""
import argparse, json, os, pathlib, re

REPO = pathlib.Path(__file__).resolve().parents[4]
# constant -> [(parameter of machine.conf, factor, what the decision does with it; "" = stored there, not read when a route is chosen)]
MAP = {
    "llc_size_bytes": [("llc_cells", 1 / 4, "an output with more cells than this is priced as written to DRAM: planner, and an input of the route cost models"),
                       ("plan.l3_bytes", 1, "an intermediate larger than this is priced as written to DRAM: plan search"), ("l3_bytes", 1, ""), ("llc_eff_cells", 1 / 4, "")],
    "l1_size_bytes": [("l1_bytes", 1, "")], "l2_size_bytes": [("l2_bytes", 1, "")], "l1_ns": [("l1_ns", 1, "")], "dram_ns": [("dram_ns", 1, "")],
    "vector_bytes": [("simd_f32_lanes", 1 / 4, ""), ("simd_f64_lanes", 1 / 8, "")], "mshr_entries": [("mlp_chains", 1, "")], "rob_entries": [("rob_uops", 1, "")],
    "fma_tp_ns": [("op_VFmaTp", 1, "")], "fma_lat_ns": [("op_VFmaLat", 1, "")],
}
DEFAULTS = {"plan.l3_bytes": 16.0 * 1024 * 1024, "llc_cells": 8e6}       # the compiled-in values a missing line stands for


def base_file(): return pathlib.Path(os.environ.get("LOGDS_MACHINE") or REPO / "config/machine.conf")


def read(path):
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.match(r"\s*param\s+(\S+)\s+(\S+)", line.split("#")[0])
            if m: out[m[1]] = float(m[2])
    return out


def compare(constants, base=None):
    """[{param, constant, old, new, refined, use, chosen}]: what the copy would change. `use`: what the route decision reads it for. `chosen`: proposed by default. The two values the decision reads are proposed only when the
    constant was refined by hand: the shipped models were fitted with the size of the whole cache as the system reports it, not with a probe's."""
    now, rows = read(pathlib.Path(base or base_file())), []
    for name, targets in MAP.items():
        c = constants.get(name)
        if not c or not isinstance(c.get("value"), (int, float)): continue
        refined = c.get("prov") == "refined" or bool(c.get("refined"))
        for param, k, use in targets:
            old, new = now.get(param, DEFAULTS.get(param)), c["value"] * k
            if old is None or abs(new - old) > 1e-9 * abs(old): rows.append({"param": param, "constant": name, "old": old, "new": new, "refined": refined, "use": use, "chosen": refined or not use})
    return sorted(rows, key=lambda r: (not r["use"], r["param"]))


def write(constants, path, params=None, base=None):
    """The copy: `params` = the parameters taken from the constants (None: those `compare` proposes)."""
    base = pathlib.Path(base or base_file()); rows = [r for r in compare(constants, base) if (r["chosen"] if params is None else r["param"] in params)]; new = {r["param"]: r for r in rows}; out = []
    for line in base.read_text().splitlines() if base.exists() else []:
        m = re.match(r"\s*param\s+(\S+)\s", line); out.append(f"param {m[1]} {new.pop(m[1])['new']:.9g}" if m and m[1] in new else line)
    out = [f"# copy of {base} with values of the simulated machine (gui/route_machine.py): " + ", ".join(f"{r['param']} from {r['constant']}" for r in rows)] + out + [f"param {p} {r['new']:.9g}" for p, r in new.items()]
    tmp = pathlib.Path(str(path) + ".part"); tmp.write_text("\n".join(out) + "\n"); tmp.replace(path); return rows


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("constants"); a.add_argument("--base"); a.add_argument("--out"); a.add_argument("--params", help="comma list: these instead of the proposed ones")
    a = a.parse_args(); c = json.load(open(a.constants))["constants"]; rows = compare(c, a.base); written = write(c, a.out, a.params and a.params.split(","), a.base) if a.out else []
    for r in rows: print(f"{r['param']:16s} {r['old'] if r['old'] is not None else 'absent':>14} -> {r['new']:<14.9g} {r['constant']}{' (refined)' if r['refined'] else ''}{'   ' + r['use'] if r['use'] else ''}{'   written' if any(w['param'] == r['param'] for w in written) else ''}")
