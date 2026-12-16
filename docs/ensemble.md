# The ensemble: the mean of three seeds

The released model is either a single seed or the average of the three seeds of the best
setting (all layers, fixed learning rate), whichever has the lower validation cross-entropy. This
command builds the average and makes that comparison.

## What it is

For each exam, the ensemble's probabilities are the mean of the three seeds' probabilities (after
the softmax). Its score is therefore the mean of the seeds' scores. Its predicted category is the
one with the highest mean probability, so its predictions and kappa can differ from any single
seed's.

## `validate`: should the ensemble be the released model?

```bash
python -m density_finetune.ensemble validate \
    --manifest MANIFEST.csv --image-root IMAGES \
    --input-setting configs/input/registry-8bit-flip-right.toml \
    --run runs/all-seed1 --run runs/all-fixed-cap200-seed2 --run runs/all-fixed-cap200-seed3 \
    --output-dir runs/ensemble-validation --device cuda:0 --workers 8
```

It scores the validation exams with each seed's `best.pt` and recomputes each seed's validation
cross-entropy. If any seed's value differs from its run record by more than 0.001, it stops
without writing anything. It then computes the ensemble's validation cross-entropy and compares
it with the best single seed's, both computed in the same run. The ensemble is released only if
its value is strictly lower. The last line of output is the answer, such as `released: the mean
of three seeds` or `released: seed 3`, and the record is
`export/ensemble_validation_record.json`.

A reference category with probability 0 stops the comparison rather than being clipped.

Both subcommands accept only the three seeds of the `all` setting, identified by their weights'
checksums (`5866102f834fb876`, `80def8c4c7217f7a`, `fe47f6b516b210e1`), and stop on any other
weights.

## `combine`: the ensemble's outputs

```bash
python -m density_finetune.ensemble combine \
    --run runs/infer-all-seed1 --run runs/infer-all-fixed-cap200-seed2 \
    --run runs/infer-all-fixed-cap200-seed3 --output-dir runs/infer-all-ensemble
```

This takes the three seeds' inference runs and writes one folder in the same form as an inference
run, holding the mean probabilities for each exam. It stops if the runs differ in manifest, input
setting, or the exams they scored. It needs no GPU and opens no image.

## Using it in the other stages

The combined run's record carries one checksum in place of a weights checksum: the SHA-256 of the
three seeds' checksums (`config.combined_sha256`), with the three listed beside it. So:

- the one-category check reads it like any model:
  `yardstick --run runs/infer-all-ensemble --model-name all-ensemble:1+2+3`;
- the decision record gets one `[[fine_tuned.runs]]` block for it, with the combined checksum and
  the three seeds' checksums, which the reading stage checks;
- the reading stage takes it as one more model:
  `--model all-ensemble:1+2+3 runs/infer-all-ensemble`. It is a single model, so its results have
  no lowest and highest across seeds.
