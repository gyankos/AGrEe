"""machine_service.py - the simulated machine behind the editor's Hardware tab: one JSON request per line on stdin, one answer per line on stdout. Standard library only.

It drives the simulator itself (machine_sim/hw.py) built from the probed constants, not a copy of it: every number shown is an attribute of that object and every step is one access_gather.
  {"cmd":"load","constants":PATH}      the machine of a machine_constants.json (none: hw.py's generic defaults): export_machine.graph + one frame per constant, in the order the probes stored them
  {"cmd":"step","workload":W,"n":N}    N accesses of a pattern: seq | stride | alias | random | nt
  {"cmd":"flush"}                      cold caches and TLBs
  {"cmd":"begin"}, {"cmd":"event","event":{...}}    a calibration that is running: every stored constant (calibrate_machine.py --events) -> the hw.py parameters it changed
  {"cmd":"edit","name":N,"value":V}    refine: gives a constant another value (provenance "refined", the probe's value kept in its method text); value null: back to the probe's value
  {"cmd":"write","path":PATH}          the constants as they are now, as a machine_constants.json that build_machine.py, validate_machine.py and this tab read
  {"cmd":"route_machine"}, {"cmd":"write_route_machine","path":PATH,"params":[...]?}    these constants as the machine file of the C++ route decision (route_machine.py): what would change / the copy
  {"cmd":"decision","student":PATH?,"gateway":PATH?,"experts":PATH?}    export_decision.graph
"""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_machine as em
import export_decision as ed
import route_machine as rm
from logds.AGREE.train_models.cost_model.kernel_descriptors.machine_sim.hw import AccessKind, GatherDescriptor

EXAMPLE = os.path.join(em.PORTABLE, "example_output", "dev_vm_machine_constants.json")
PARITY = os.path.join(em.PKG, "logds/AGREE/parities/student_parity.txt")          # the versioned fixture: the trained models live outside the repository
BASE = 1 << 28


class Machine:
    def __init__(self):
        self.constants = {}; self.file = {}; self.probed = {}; self.path = None; self.hw = None; self.live = {}; self.last = {}; self.flush()

    def flush(self):
        P, _ = em.bm.parameters({"constants": self.constants}); self.hw = em.generic_platform(**P); self.i = 0; self.rng = random.Random(1); self.recent = []
        return {"ok": True}

    def load(self, path):
        meta = {}; self.constants = {}; self.file = {}; self.probed = {}; self.path = path
        if path:
            with open(path) as f:
                j = json.load(f)
            if "constants" not in j:
                raise ValueError(f"{path}: not a machine_constants.json (no \"constants\")")
            self.constants, meta, self.file = j["constants"], j.get("meta", {}), j; self.probed = dict(j.get("probed", {}))
        return self.shown(meta)

    def shown(self, meta=None):
        meta = meta if meta is not None else self.file.get("meta", {}); path = self.path; self.flush(); events = [dict(seq=i + 1, name=k, value=v["value"], prov=v["prov"], method=v["method"]) for i, (k, v) in enumerate(self.constants.items())]
        return {"ok": True, "graph": em.graph(self.constants), "frames": em.frames(events), "path": path, "example": bool(path) and os.path.samefile(path, EXAMPLE), "cpu": (meta.get("environment") or {}).get("cpu_model") or meta.get("cpu"),
                "constants": {k: {**v, "probed": (self.probed.get(k) or {}).get("value"), "refined": k in self.probed} for k, v in self.constants.items()}, "addable": self.addable()}

    # parameters of the simulator that no probe of this file sets but a constant of the same name would
    def addable(self):
        out = []
        for k, v in (("scheduler_entries", 97), ("pwc_walkers", 4), ("pwc_starts_at", "L2"), ("dtlb_l2_assoc", 8), ("rob_entries", 256), ("mshr_entries", 16), ("dtlb_l1_entries", 64), ("store_buffer_entries", 0), ("l2_serve_bytes_per_cycle", 0.0), ("llc_serve_bytes_per_cycle", 0.0)):
            if k not in self.constants and k in em.bm.parameters({"constants": {k: {"value": v, "prov": "refined", "method": ""}}})[0]: out.append({"name": k, "default": v})
        return out

    def edit(self, name, value):
        old = self.constants.get(name)
        if value is None:
            if name in self.probed:
                p = self.probed.pop(name)
                if p is None: self.constants.pop(name, None)
                else: self.constants[name] = p
        else:
            if old and old["value"] is not None and not isinstance(old["value"], (str, list)):
                value = type(old["value"])(value)
            self.probed.setdefault(name, old); first = self.probed[name]
            self.constants[name] = {"value": value, "prov": "refined", "method": f"refined by hand ({'the probe gave ' + str(first['value']) if first else 'no probe sets it'})"}
        try:
            return self.shown()
        except Exception:                                 # a value the simulator cannot be built with: the previous one stays
            if old is None: self.constants.pop(name, None)
            else: self.constants[name] = old
            self.flush(); raise

    def write(self, path):
        with open(path, "w") as f:
            json.dump({"meta": {}, "tables": {}, **self.file, "constants": self.constants, **({"probed": self.probed} if self.probed else {})}, f, indent=1)
        return {"ok": True}

    def address(self, w):
        i, page = self.i, self.hw.mem.mmu.page_size; self.i += 1
        if w == "stride": return BASE + 512 * i, AccessKind.LOAD
        if w == "alias": return BASE + page * i, AccessKind.STORE if i % 2 == 0 else AccessKind.LOAD       # a load at the page offset of a recent store
        if w == "random": return BASE + page * self.rng.randrange(1 << 16) + 64 * self.rng.randrange(page // 64), AccessKind.LOAD
        return BASE + 64 * i, AccessKind.NT_STORE if w == "nt" else AccessKind.LOAD

    def step(self, w, n):
        mem, out = self.hw.mem, []; names = ["L1", "L2", "LLC"][: len(mem.levels)] + ["DRAM"]
        for _ in range(max(1, min(int(n), 5000))):
            va, kind = self.address(w); before = mem.prefetcher.issued
            for r in mem.access_gather(GatherDescriptor(va, [1], [0], 8, kind=kind)):
                miss = r.level > 0; self.recent = (self.recent + [miss])[-max(1, mem.mshrs.max_entries):]
                data = r.data_cycles
                if r.level >= len(mem.levels) and data == 0: data = mem.dram.transfer_cycles(self.hw.core.clock_ghz)          # a streaming store: one line on the bus
                out.append({"va": r.vaddr, "pa": r.paddr, "level": names[min(r.level, len(names) - 1)], "nt": r.kind is AccessKind.NT_STORE, "store": kind is AccessKind.STORE, "tlb": r.tlb_cycles, "walk": r.walk_cycles,
                            "data": data, "cycles": r.tlb_cycles + r.walk_cycles + data, "prefetched": mem.prefetcher.issued - before})
        used = [sum(len(s) for s in L.store.sets) / max(1, L.store.num_sets * L.store.ways) for L in mem.levels]
        return {"ok": True, "records": out, "occupancy": used, "misses": sum(self.recent), "prefetched": mem.prefetcher.issued}

    def begin(self):
        self.live = {}; self.last, _, _ = em.platform({}); return {"ok": True, "graph": em.graph({})}

    def event(self, e):
        self.live[e["name"]] = {"value": e["value"], "prov": e["prov"], "method": e["method"]}
        f = {"ok": True, "seq": e.get("seq"), "constant": e["name"], "value": e["value"], "provenance": e["prov"], "probe": em.probe_of(e["method"]), "method": e["method"], "changed": []}
        try:
            now, _, _ = em.platform(self.live)
        except Exception as x:                              # a constant that needs another one that is not measured yet: applied with the next one
            return {**f, "waiting": repr(x)}
        f["changed"] = [{"key": k, "old": self.last.get(k), "new": v, "component": em.box(k)[1]} for k, v in now.items() if self.last.get(k) != v]; self.last = now
        return f


def main():
    m = Machine()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            r = json.loads(line); c = r.get("cmd")
            if c == "load": a = m.load(EXAMPLE if r.get("constants") == "example" else r.get("constants"))
            elif c == "step": a = m.step(r.get("workload", "seq"), r.get("n", 1))
            elif c == "flush": a = m.flush()
            elif c == "edit": a = m.edit(r["name"], r.get("value"))
            elif c == "write": a = m.write(r["path"])
            elif c == "route_machine": a = {"ok": True, "rows": rm.compare(m.constants), "base": str(rm.base_file())}
            elif c == "write_route_machine": a = {"ok": True, "rows": rm.write(m.constants, r["path"], r.get("params")), "path": r["path"]}
            elif c == "begin": a = m.begin()
            elif c == "event": a = m.event(r["event"])
            elif c == "decision": a = {"ok": True, "graph": ed.graph(r.get("student") or PARITY, r.get("gateway") or None, ed.experts_summary(r["experts"]) if r.get("experts") else None), "fixture": not r.get("student")}
            else: a = {"ok": False, "error": f"unknown request {c!r}"}
        except Exception as x:
            a = {"ok": False, "error": f"{type(x).__name__}: {x}"}
        sys.stdout.write(json.dumps(a) + "\n"); sys.stdout.flush()


if __name__ == "__main__":
    main()
