# Pipeline scripts
* `agree_pipeline.py` - checkpointed stages a (constants) b (complexity fit) c (data for experiments 1a / 1bc / 1d in separate folders + measured table with repetitions + estimates) d (experts CART|dualhead, students, gateways, gate). `--dry-run` shows the commands.
* `evaluate_real.py` - input features, model estimate, training-table runtime, experiment outcome, best route and best Python variant per case (reads files only).
* `make_raw_archive.py` - raw data package with manifest and checksums.
* tests: `python -m pytest python/logds/AGREE/tests/test_pipeline.py -q`
Not yet run end to end on the real machine (that needs timed measurements): only the checkpoint logic, the command plan (dry run) and the evaluation on mock CSVs are tested.
