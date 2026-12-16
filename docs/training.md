# Fine-tuning

One run fine-tunes one variant with one seed:

```bash
python -m density_finetune.train --manifest PATH --input-setting FILE \
    --training-setting FILE --seed N --output-dir DIR [--image-root DIR] \
    [--device cuda:N] [--exams-per-forward N] [--workers N] [--min-cell N] \
    [--resume] [--no-split-check]
```

## What a run uses

- It trains on the exams of women in the `train` set and chooses its checkpoint on the
  `validation` set. It never opens an image of any other woman.
- An exam is used if it has all four views, a reference density, and (when the setting says
  `exams_used = "implant exams"`) an implant. Every other exam in those two sets is listed with
  its reason in `not_used.csv`.
- Images are prepared with the same input setting as inference. Only during training is the crop
  shifted at random and noise added.

## What stops a run before it starts

- A woman with both implant and no-implant exams in `train` or `validation`. Such women belong in
  the test set. `--no-split-check` turns this off, and the run record notes that it was off.
- An exam that lists a view more than once.
- A seed that the training setting does not list.
- No usable training exam, or no usable validation exam.

## The training setting

A TOML file in `configs/training/`. Every entry must be present; a missing or unknown entry stops
the run.

| Entry | Meaning |
|---|---|
| `name` | The setting's name, recorded with every run |
| `variant` | `fc`: the two fully connected layers. `conv5-and-fc`: convolutional block 5 and the fully connected layers. `all`: every layer. Other layers keep their pretrained weights |
| `seeds` | The seeds this setting may be run with; `--seed` must be one of them |
| `optimizer`, `learning_rate` | `adam` (PyTorch defaults, no weight decay) and its starting rate |
| `batch_size` | Exams per optimizer step |
| `epochs` | The most passes over the training exams |
| `input_noise_sd` | Standard deviation of the noise added to the standardized input, in training only |
| `dropout` | Dropout after the first fully connected layer, in training only |
| `crop_shift_max` | Largest random shift of the crop in pixels, in training only |
| `loss` | `cross-entropy` on the logits |
| `class_weighting` | `none`, or `inverse frequency` (weight N / (K n) for a category with n of N training exams and K categories present) |
| `exams_used` | `implant exams` or `all exams`, for training and validation alike |
| `validation_criterion` | `quadratic-weighted kappa` (higher is better) or `cross-entropy` (lower is better) |
| `stop_after_epochs_without_improvement` | Early-stopping patience; 0 means never stop early |
| `lr_schedule`, `lr_factor`, `lr_patience`, `lr_min` | Optional. Without them the learning rate is fixed. With `reduce-on-plateau`, see below |

### The settings files

- `fc.toml`, `conv5-and-fc.toml`, `all.toml` use the hyperparameters published by Geras et al.
  (2017). The checkpoint is chosen by validation cross-entropy, and a run stops after 10 epochs
  without improvement. The papers do not name the loss, so cross-entropy is used.
- `<variant>-lr1e-6.toml` and `<variant>-lr1e-7.toml` are the same files with a lower learning
  rate, for the comparison of 10^-5, 10^-6, and 10^-7.
- Training ran in two rounds. The first round used the nine files above. The second allowed up
  to 200 epochs and tried a falling learning rate: `all-plateau.toml` and
  `conv5-and-fc-plateau.toml`. `all-fixed-cap200.toml` is the fixed-rate counterpart for seeds
  2 and 3.

Tests check that each derived file differs from its original only where intended.

## The falling learning rate

`lr_schedule = "reduce-on-plateau"` uses PyTorch's `ReduceLROnPlateau` with `threshold = 0` and
no cooldown. After each epoch the validation cross-entropy is compared with the best so far. After
`lr_patience` + 1 epochs in a row without a strictly lower value, the rate is multiplied by
`lr_factor`, down to `lr_min`. Checkpoint selection and early stopping work as before. The
schedule's state is saved in `last.pt`, so `--resume` continues it, and the record lists the rate
used in each epoch.

## Choosing the checkpoint

After each epoch the validation exams are scored with no noise, no dropout, and no shift. The
epoch with the best value of the criterion is saved as `best.pt`; on a tie the earlier epoch
wins. Epoch 0 (before training) is recorded but never chosen. Both cross-entropy and kappa are
recorded for every epoch.

## Memory

The optimizer steps once every `batch_size` exams. `--exams-per-forward` sets how many exams go
through the model at once; gradients accumulate until the batch is full, and a test shows the
result does not depend on it. To see what a GPU can hold, using made-up input:

```bash
python -m density_finetune.capacity --device cuda:0
```

## Seeds and resuming

The exam order, crop shifts, noise, and dropout of each epoch depend only on the seed and the
epoch number. A stopped run can be continued with `--resume` and the same arguments; it restarts
after its last complete epoch. On the CPU a resumed run ends with exactly the same weights as an
uninterrupted one (a test shows this); on a GPU the last digits can differ.

## What a run writes

```
stays_on_data_machine/
    best.pt         weights of the chosen epoch; pass to inference with --weights
    last.pt         what --resume continues from
    not_used.csv    training and validation exams left out, with reasons
export/
    run_record.json settings, seed, code commit, environment, counts, and the loss and
                    validation measures for every epoch
```

Model measures and counts of exams are exact. Counts of women are printed as "fewer than 5" when
they are between 1 and 4.

Not implemented: mixed precision, multi-GPU runs, weight decay, and schedules other than
reduce-on-plateau.

## Checks on finished runs

```bash
python -m density_finetune.after_training --manifest PATH --image-root DIR \
    --input-setting configs/input/SETTING.toml \
    --run runs/fc-seed1 [--run runs/... ...] --output-dir runs/after-training-1 \
    --device cuda:0 --workers 8
```

This reads finished runs without changing them and reports what their own records do not:

- for the training and validation sets: women, exams, exams by reference category, exams left
  out by reason, and exams with an unclear grey scale;
- for each run, the confusion matrix of the validation exams at the chosen epoch;
- for each run, the validation cross-entropy recomputed from `best.pt`, beside the recorded
  value, to confirm the saved weights are the chosen epoch's.

It stops on an unfinished run, a run made with a different manifest or input setting, a `best.pt`
whose checksum does not match its record, or the same run given twice.

To check that a fine-tuned model does not put almost every exam in one category, run the
`yardstick` command on its inference outputs with `--model-name VARIANT:SEED`.
