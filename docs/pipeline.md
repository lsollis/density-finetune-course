# The pipeline, stage by stage

The stages below follow the boxes of Figure 1 in the report, with the modules that do the work
in each. All modules are in `src/density_finetune/`; each stage
that is a command runs as `python -m density_finetune.<module> --help`.

Two things hold for every stage:

- **Checksums.** Every run record stores the SHA-256 of the files it read (the manifest, the
  input setting, the training setting, the weights). Later stages refuse inputs whose checksums
  differ from those recorded. A table in the report can therefore be traced to the exact files
  and code commit that made it.
- **Two output folders.** `stays_on_data_machine/` holds per-exam outputs, weights, and anything
  with an identifier or a path. `export/` holds a JSON record of aggregates only (see
  `docs/glossary.md`).

## 1. Dataset manifest

| Module | What it does |
|---|---|
| `manifest.py` | Reads the manifest, one row per image (`docs/manifest.md`), and checks it: a woman in two sets, an exam listed under two women, or a value outside the allowed ones stops the run. An exam that cannot be scored is kept, marked with its reason, and counted, never dropped silently |
| `counts.py` | Counts from the manifest alone: exams by implant status and by whether they can be scored |
| `config.py` | Reads the input settings and training settings (TOML) and computes their checksums |

## 2. Image QC

| Module | What it does |
|---|---|
| `describe.py` | Describes the images with no model: image modes, sizes, which side the breast is on, which way the grey scale runs, and how much of each image a given crop removes, by view and implant status |
| `preprocess.py` | Turns a stored image into the model's input under a named input setting, with no defaults: flip the right views so the breast is on the left, crop 2,600 by 2,000 pixels from the left edge centered vertically, refuse an image smaller than the crop, and standardize after the crop. Also the random crop shift used in training |
| `images.py` | Reads one view as stored and standardizes it as the NYU loader did; stacks four views into the model's input |

## 3. Baseline inference

| Module | What it does |
|---|---|
| `upstream.py` | Finds the NYU code and weights under `third_party/` and imports the model without copying or editing it |
| `model.py` | Builds the model with given weights; scores one exam; `forward_logits` (the hook on `fc2`); `select_trainable`; names the three variants |
| `infer.py` | Scores every exam of a manifest, one exam at a time, with the pretrained weights or any fine-tuned weights. Per-exam probabilities stay on the data machine; the record exported holds counts and checksums |
| `outputs.py` | Reads inference outputs back and checks them: finished runs only, the same weights and input setting throughout, each output's woman as in the manifest |

## 4. Pair selection

| Module | What it does |
|---|---|
| `pairing.py` | Decides which two exams of a paired woman are compared: runs of the same status, the primary pair, moving a pair on two scales to the same scale, and the check that no woman with both statuses is in training or validation |
| `pairs.py` | Writes the pairs file once, under the fixed input setting and before any model output is seen, with its checksum. Later stages read the pairs from this file only |

## 5. Longitudinal variability

| Module | What it does |
|---|---|
| `yardstick.py` | How far the pretrained model's score moves between two adjacent exams of one woman with no change in implant status, from women outside the test set. It states the precision the design can reach before the test women are scored, and runs the one-category check, which stops the pipeline if one predicted category holds 90% or more of the exams |

## 6. Configuration and provenance verification

| Module | What it does |
|---|---|
| `runrecord.py` | What every run writes about itself: the code commit, whether files differ from it, the Python and library versions, the device, and the time. No machine name, user name, or path |
| `decision.py` | Reads the decision record. The reading stage will not run until every entry is filled and every checksum in it matches the files the stage reads |
| `config.py` | The checksums of settings and weights, including one combined checksum for an ensemble's weights |

## 7. Statistical analysis

| Module | What it does |
|---|---|
| `estimates.py` | Estimates and their intervals: a bootstrap that draws women (10,000 draws, percentile limits); several seeds of one variant handled together |
| `measures.py` | The quadratic-weighted kappa and the confusion matrix |
| `reading.py` | The paired comparison: the shift in score, implant exam minus no-implant exam, and against the radiologist, on every line of the comparison; the two-model shift (a fine-tuned model on the implant exam, the pretrained model on the no-implant exam); agreement with the radiologist on implant and no-implant exams, with the verdict words (improved, lower, not determined) |
| `comparison.py` | Measures added for comparison with other studies: accuracy, top-2 and top-3 accuracy, dense against not dense, AUCs, and three weightings of kappa |

## 8. Fine-tuning and validation-based selection

None of this exists in the NYU code.

| Module | What it does |
|---|---|
| `train.py` | One run is one variant with one seed. Adam; cross-entropy; batches of 4 exams (gradients accumulated over smaller forward passes when memory requires); input noise, dropout, and the crop shift in training only; the epoch chosen by validation cross-entropy; early stopping after 10 epochs without improvement; an optional reduce-on-plateau learning rate; resume from `last.pt`; a full run record |
| `data.py` | Exams in batches for training; an exam that cannot be prepared comes back with its reason |
| `capacity.py` | Measures the memory and time of one training step on made-up input, to choose the batch split |
| `after_training.py` | Checks on finished runs: counts by set, the predicted categories at the chosen epoch, and the validation loss recomputed from `best.pt` against the value in the record |
| `ensemble.py` | The mean of several seeds' probabilities as one model: its validation comparison against the single seeds, and its outputs written as one inference run with a combined checksum |

## Outside the figure

| Module | What it does |
|---|---|
| `examples.py` | Draws candidate example cases of four fixed kinds, in a random order from a recorded seed. It opens no image |
| `synthetic.py` | Made-up images, manifests, and model outputs for the tests |

## Tests

`tests/` holds about 170 tests. Apart from the NYU regression test, all run on made-up data,
including an end-to-end test that goes from a manifest of made-up images through training,
scoring, the pairs, the yardstick, and the reading.
