#pragma once
// Hardware identity of the machine a profile (config/machine.conf and everything calibrated from it) was measured on.
// A profile describes ONE machine in ONE state: a different VM instance (another host, another CPU model, another cache / page geometry), or the same VM
// moved to a visibly different speed state, makes every measured constant suspect. The fingerprint is written next to the profile (config/machine.fingerprint)
// when the profile is made and checked before it is trusted:
//   hard keys  the CPU (vendor / family / model / stepping / feature flags), cache sizes, page size, cache-line size, logical CPUs, THP mode: any difference = another machine
//   soft keys  the core's speed state (ns per vector FMA) and one DRAM pointer-chase hop, each with the RANGE seen while the profile was made (a VM alternates between
//              speed states within seconds); a reading outside that range widened by a tolerance = the conditions drifted
// Nothing here is read on a decision path: it runs at initialisation (ensure_machine, the timing harnesses) only.
#include <cstdint>
#include <string>

namespace logds::AGREE::coo::machine {

struct Fingerprint {
    std::uint64_t hard = 0;        // 52-bit FNV-1a of the hard components (exact in a double, so it can live in any numeric file)
    std::uint64_t cpu_hash = 0;    // vendor / family / model / stepping / feature-flag text
    long page = 0, line = 0, l1d = 0, l2 = 0, l3 = 0, ncpu = 0;
    int thp = -1;                  // transparent huge pages: 0 never, 1 madvise, 2 always, -1 unknown
    std::string cpu_desc;          // human-readable CPU name (not part of the hash)
};

struct SoftState { double clock_ns = 0.0; double dram_ns = 0.0; };                 // median of a few spaced samples
struct SoftRange { double clock_lo = 0, clock_hi = 0, dram_lo = 0, dram_hi = 0; };   // min / max over many spaced samples

enum class MachineStatus { Match, NoFingerprint, HardMismatch, SoftDrift, Incomplete };   // Incomplete: the machine matches but profile stages (scripts) are still pending

Fingerprint hardware_fingerprint();                                  // reads sysconf / sysfs / cpuinfo; no timing
SoftState sample_soft_state(int samples = 5);                        // ns per vector FMA (the profile's op_VFmaTp unit) and ns per dependent DRAM hop over 64 MiB; pin the core first
SoftRange sample_soft_range(int samples = 24);                       // the spread of the above over ~1 s: what "normal" is on this VM

std::string fingerprint_path(const std::string& conf_path);          // <conf dir>/machine.fingerprint
// `pending`: space-separated names of the profile stages that still have to run after the built-in calibration (written by ensure_machine; the re-profile script clears it)
bool write_fingerprint(const std::string& path, const Fingerprint& fp, const SoftRange& r, const std::string& pending = "");
std::string pending_stages(const std::string& path);
// Compares this machine with the stored fingerprint. `why` receives the differing components / the out-of-range reading. A missing or unreadable file = NoFingerprint.
MachineStatus check_fingerprint(const std::string& path, std::string* why = nullptr, double clock_tol = 1.25, double dram_tol = 1.4);

}  // namespace logds::AGREE::coo::machine
