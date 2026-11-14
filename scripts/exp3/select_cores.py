#!/usr/bin/env python3
import subprocess
import sys

def parse_cpu_list(cpu_str: str) -> set[int]:
    cpus = set()
    if not cpu_str.strip():
        return cpus
    for part in cpu_str.strip().split(","):
        if "-" in part:
            start, end = map(int, part.split("-"))
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(part))
    return cpus

def get_pre_isolated_cpus() -> set[int]:
    # 1. Check kernel boot isolation
    try:
        with open("/sys/devices/system/cpu/isolated", "r") as f:
            boot_iso = parse_cpu_list(f.read())
            if boot_iso:
                return boot_iso
    except OSError:
        pass

    # 2. Check if PID 1 (systemd) is restricted from specific online CPUs
    try:
        with open("/sys/devices/system/cpu/online", "r") as f:
            online = parse_cpu_list(f.read())
        res = subprocess.run(["taskset", "-cp", "1"], capture_output=True, text=True, check=True)
        # Output format: "pid 1's current affinity list: 0-1,4-7"
        pid1_list = res.stdout.split(":")[-1]
        pid1_cpus = parse_cpu_list(pid1_list)
        diff = online - pid1_cpus
        if diff:
            return diff
    except Exception:
        pass

    return set()

def get_physical_benchmark_cores(num_cores: int = 1, avoid_cpu0: bool = True) -> tuple[list[int], list[int]]:
    pre_isolated = get_pre_isolated_cpus()

    cmd = ["lscpu", "-p=CPU,NODE,SOCKET,CORE,ONLINE,MAXMHZ"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)

    physical_cores = {}
    for line in result.stdout.splitlines():
        if not line or line.startswith("#"):
            continue

        parts = line.split(",")
        cpu_id = int(parts[0])
        node = int(parts[1]) if parts[1] else 0
        socket = int(parts[2]) if parts[2] else 0
        core = int(parts[3]) if parts[3] else cpu_id
        online = parts[4].strip().upper() if len(parts) > 4 else "Y"
        max_mhz = float(parts[5]) if len(parts) > 5 and parts[5] else 0.0

        if online != "Y":
            continue

        key = (node, socket, core)
        if key not in physical_cores:
            physical_cores[key] = {
                "cpus": [],
                "node": node,
                "socket": socket,
                "core": core,
                "max_mhz": max_mhz,
                "is_isolated": False,
            }
        physical_cores[key]["cpus"].append(cpu_id)
        if cpu_id in pre_isolated:
            physical_cores[key]["is_isolated"] = True

    # Sort logical CPUs per physical core so index 0 is the primary thread
    for info in physical_cores.values():
        info["cpus"].sort()

    candidates = list(physical_cores.values())

    # Prefer physical cores that are already isolated if enough exist
    isolated_candidates = [c for c in candidates if c["is_isolated"]]
    if len(isolated_candidates) >= num_cores:
        candidates = isolated_candidates
    elif avoid_cpu0 and len(candidates) > num_cores:
        non_zero = [c for c in candidates if c["core"] != 0 and 0 not in c["cpus"]]
        if len(non_zero) >= num_cores:
            candidates = non_zero

    # Group by NUMA node for local memory access
    nodes = {}
    for c in candidates:
        nodes.setdefault(c["node"], []).append(c)

    best_node = max(
        nodes.keys(),
        key=lambda n: (len(nodes[n]) >= num_cores, max(c["max_mhz"] for c in nodes[n]), -n)
    )
    node_cores = nodes[best_node]
    node_cores.sort(key=lambda c: (-c["max_mhz"], -c["cpus"][0]))

    chosen = node_cores[:num_cores]
    primary_cpus = sorted(c["cpus"][0] for c in chosen)
    # Collect all logical CPUs (primary + SMT siblings) belonging to those physical cores
    all_siblings = sorted(cpu for c in chosen for cpu in c["cpus"])

    return primary_cpus, all_siblings

if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    primary, all_siblings = get_physical_benchmark_cores(num_cores=count)
    # Prints: <primary_physical_cores> <all_logical_cpus_including_smt_siblings>
    print(f"{','.join(map(str, primary))} {','.join(map(str, all_siblings))}")
