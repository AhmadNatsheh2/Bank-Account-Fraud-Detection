# Recorded results

- **drive_report/**: CSV files retrieved from the original Google Drive experiment report, including full per-configuration metrics, validation and test scores, confusion counts, timing, grid search, preprocessing quality and diagnostics. These are aggregate research outputs, not per-account data. Some experiment/runtime fields record machine conditions or fit/session identifiers needed for timing analysis.
- **notebook_display/**: tables extracted directly from saved notebook display outputs. These preserve displayed rounding and may contain ellipses where pandas truncated the output; use the full Drive CSVs for analysis whenever available. Filenames with cell/output indices provide traceability.
- **preprocessing_and_leakage_audit.json**: exact recorded preprocessing and hash-overlap audit statistics extracted from executed notebook output.

The optimized and matched CSVs each include 24 model/engine/strategy rows (36 unique evaluations across both reports because Spark and verified comparisons are reused). They are two distinct experimental comparisons, not independent repeated seeds. No training data, individual predictions, model weights, or checkpoints are included. 
