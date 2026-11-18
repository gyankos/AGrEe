#!/usr/bin/env python3
"""Configure-time check of the route registration (replaces the generated algorithms/wiring.hpp).

Every algorithm header in routes/algorithms/ declares kernels (`struct XAlg : XTraits...`); its registration lives in the .cpp of the same name under src/
(`AutoRegisterAlgorithm<XAlg, PRIORITY>`), compiled into the object library logds_routes. This script stops the CMake configuration when
  * a kernel is declared in a header but registered by no line of the paired .cpp (an algorithm cannot be forgotten), or
  * a header still registers an algorithm itself, or a .cpp registers one that no header declares, or
  (a priority shared by two registrations is only reported: the registry breaks the tie itself, as before this check existed).
The ids (alg_id of the name) are checked again when a route is registered, and by the route-registry test.
usage: check_algorithm_registration.py <include algorithms folder> <src algorithms folder>"""
import re, sys
from pathlib import Path

def main():
    hdr, src = Path(sys.argv[1]), Path(sys.argv[2]); bad = []; prios = {}
    for p in sorted(hdr.glob("*.hpp")):
        if p.name == "support.hpp": continue
        txt = p.read_text(); cpp = src / (p.stem + ".cpp")
        kernels = set(re.findall(r"struct\s+([A-Za-z0-9_]+)\s*:\s*[A-Za-z0-9_]+Traits\b", txt))
        if "AutoRegisterAlgorithm<" in txt: bad.append(f"{p.name}: registers an algorithm; the registration belongs in {cpp.name}")
        if not kernels: continue
        if not cpp.exists(): bad.append(f"{p.name}: declares {sorted(kernels)} but {cpp} does not exist"); continue
        ctxt = cpp.read_text(); regs = set(re.findall(r"AutoRegisterAlgorithm<\s*([A-Za-z0-9_]+)", ctxt))
        for k in sorted(kernels - regs): bad.append(f"{p.name}: kernel {k} is not registered in {cpp.name} (add: [[maybe_unused]] const AutoRegisterAlgorithm<{k}, PRIORITY> auto_register_x{{}};)")
        for k in sorted(regs - kernels): bad.append(f"{cpp.name}: registers {k}, which {p.name} does not declare")
        for m in re.finditer(r"AutoRegisterAlgorithm<(.*)>\s+(\w+)\{\};", ctxt):
            pr = m.group(1).rsplit(",", 1)[1].strip()
            if pr in prios: print(f"note: {cpp.name}: priority {pr} of {m.group(2)} is also used by {prios[pr]}", file=sys.stderr)
            prios[pr] = f"{cpp.name}:{m.group(2)}"
    for c in sorted(src.glob("*.cpp")):
        if not (hdr / (c.stem + ".hpp")).exists(): bad.append(f"{c.name}: no header {c.stem}.hpp in {hdr}")
    if bad: print("\n".join(bad), file=sys.stderr); sys.exit(1)

if __name__ == "__main__": main()
