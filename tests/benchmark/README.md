# Benchmark test plan

- Test deterministic row serialization under shuffled column order.
- Test no overlap of table IDs in leave-one-table-out train/test partitions.
- Test all fitted preprocessing is scoped to training partitions.
- Test binary detection labels are derived only from labeled competition train rows.
- Test G1-G9 attribution outputs remain independent scores (no softmax).
- Test absent generator classes are reported as undefined, not assigned fabricated labels.
- Test no test-table labels are read by the training runner.

The executable benchmark and model implementations are not yet present. Training remains disabled until the competition archive audit is complete.
