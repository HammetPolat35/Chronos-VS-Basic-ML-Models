# Chronos-3 context-length ablation

This is an optional extension of the existing 8,192-hour benchmark. It changes only
the requested input-history length of Chronos-3 Small in the additional run.
The original experiment remains reproducible with the original commands.

## Install

Extract this ZIP into the repository root, replacing the two files in src/.
No changes to the training datasets, model artifacts, requirements or run.sh
are needed. Keep the existing 8,192-hour forecasts and their JSON metadata.

## Run the additional experiment

Activate the project's existing virtual environment and run:

```bash
python -m src.chronos_predict --variant chronos3 --chronos3-size small \
    --device cuda --context-length 32768 \
    --output-dir results/chronos_32768 --max-days 1
```

If the first daily forecast succeeds, resume the complete test period by removing
the `--max-days` option:

```bash
python -m src.chronos_predict --variant chronos3 --chronos3-size small \
    --device cuda --context-length 32768 \
    --output-dir results/chronos_32768
```

The original results/chronos directory is not modified. Matching completed
forecast days are resumed instead of recomputed. The extended context is capped
at 32,768 hours and checked against the loaded checkpoint's stated capacity.

If GPU memory is insufficient, use a fresh directory with `--device cpu` or move
the experiment to a larger GPU. Do not mix CPU and CUDA checkpoints; their
metadata will reject resumption across devices.

## Compare with the original benchmark

```bash
python -m src.final_report \
    --chronos-dir results/chronos \
    --chronos3-long-dir results/chronos_32768 \
    --output-dir results/final_context_comparison
```

The report compares the original seven methods plus Chronos-3 (32,768 h). It
checks timestamp alignment, complete forecasts, and both Chronos-3 run metadata
(model ID, data hash, version, covariates and quantile), and warns about device
differences. It preserves the original final report. It generates eight
quarterly figures, an Eid-window figure, a PDF, overall metrics and a focused
chronos3_context_comparison.csv with all groups and years.

## Interpretation

At each forecast origin only previously observed consumption and pre-known
calendar features are used. The longer context spans approximately 3.74 years
and may include the same religious holidays from several prior years.
The point forecast remains the 0.5 quantile with a 24-hour prediction horizon.

This is an additional retrospective context-length ablation, not a new
hyperparameter tuning stage. Retain and report both lengths whether or not the
longer window improves accuracy. The test period has already been inspected,
so any subsequent claim about a selected context length's out-of-sample
performance requires independent future evaluation.

Test coverage: syntax, mocked inference window, resume handling, and report
generation using synthetic fixture forecasts. The real 32,768-hour checkpoint
inference and memory requirements must be tested in the actual CUDA runtime.
