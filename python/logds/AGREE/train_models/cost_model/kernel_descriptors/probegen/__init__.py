"""Probe generation from the C++ sources: call sites -> caller/callee graph -> forward pass (the data distribution each caller feeds each callee) -> reverse-topological calibration.
Identity is a number (FNV-1a, 52 bits, same hash family as routes.hpp alg_id): `fid(file::function)`; text is produced only when dumping."""
