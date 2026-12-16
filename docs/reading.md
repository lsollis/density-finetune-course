# Reading the outputs

Three steps, in this order. None of them prints an identifier, a path, or the output for a single
exam.

| Step | How | Reads model outputs of |
|---|---|---|
| The yardstick | `python -m density_finetune.yardstick` | women outside the test set only |
| The decision record | a text file filled in before the next step | nothing |
| The paired comparison | `python -m density_finetune.reading` | the test women and the development women |

## Why the code enforces the order

Before any model output on a paired woman is looked at, three things are fixed: the pairs (in
their own file), the precision the design can reach (from the yardstick), and the choices for the
analysis (in the decision record). The reading stage checks all three before it opens a single
output, and stops if any is missing.

## The yardstick

    python -m density_finetune.yardstick --manifest PATH --run DIR --output-dir DIR
                                         [--set NAME ...] [--group-column COLUMN [--group VALUE ...]]

The yardstick measures how much the model's score moves between two consecutive exams of the same
woman when her implant status does not change. It gives a sense of normal exam-to-exam variation,
to read beside the implant effect; it is never subtracted from it.

- By default it reads the `development` set. It refuses the `test` set and any woman with both
  implant and no-implant exams.
- For each group, implant status, and unit (all pairs, same unit model, different unit models) it
  reports the number of women and pairs, and the median, quartiles, mean, and standard deviation
  of the change in score and of its size (one value per woman), plus the change per year.
- **The precision floor** is written at the top: the standard deviation of each woman's earliest
  change, pooled across groups. The interval of the implant effect cannot be narrower than about
  0.2 times this number, so it says what size of effect the design could detect.
- **The one-category check** is in the same record. Over the no-implant exams read, it counts the
  exams in each predicted category and reports the largest share and the agreement with the
  radiologist. If one category holds 90% or more of the exams, the model is not usable on these
  images: the command stops without writing a record, the reading stage cannot run, and the
  outputs on the paired women are deleted without being looked at. This stop applies to the
  pretrained model; for a fine-tuned model (`--model-name VARIANT:SEED`) the result is recorded
  but does not stop anything.
- Groups and implant status describe the women, so the table is only split by them when every
  part holds at least `--min-cell` women (default 5).

## The decision record

A copy of `configs/decision/decision-record.template.toml`, filled in mostly by pasting from the
records the other stages print. Every entry must be filled. The reading stage stops unless the
checksums in it match the pairs file, the input setting, and the yardstick record, and unless the
code commit in it is the one running. The bootstrap seed comes from it, and so does the headline:
which line is the main result, with the sentence that goes with it.

## The reading stage

    python -m density_finetune.reading --manifest PATH --pairs DIR --yardstick DIR
                                       --decision-record FILE --output-dir DIR
                                       --model pretrained RUN [RUN ...]
                                       [--model VARIANT:SEED RUN [RUN ...]] ...

Each model is named and given the inference run folders that hold its outputs: `pretrained`, or a
fine-tuned model by variant and seed (`fc:1`). The seeds of a variant are reported together: each
measure is computed per seed, and the mean is reported with the lowest and highest beside it.
Probabilities are never averaged across seeds here (that is what `ensemble` does).

**Definitions.** The *score* of an exam is the mean category under its four probabilities (1 × the
first + 2 × the second + 3 × the third + 4 × the fourth), so it runs from 1 to 4. The *predicted
category* is the most probable one. The *shift* is always the implant exam minus the no-implant
exam of the same woman.

**Pairs** come only from the pairs file. If a woman's pair includes an exam that a model did not
score, she drops out of the reading and is counted; no other exam replaces it. If five or more
women drop out this way, the stage stops.

**Lines.** Every result is given on these lines:

1. `all women`: every paired woman's original pair. This is the headline.
2. `without the pairs on two scales`: pairs whose two exams are on different scales are moved to
   two exams on the same scale where possible, and dropped otherwise.
3. `same model of unit`
4. `different models of unit`
5. `without the pairs with a change in the prior breast cancer flag`
6. `without the women with a date disagreement`, if the pairs file carries that mark
7. `without the women with more than two runs`
8. `all exams`: each woman's mean score over all her implant exams minus her mean over all her
   no-implant exams.

A line with fewer than `--min-cell` women (default 5) gives its count and no estimate.

**On each line** the stage reports:

- the shift as the average of the two direction means (no-implant first, implant first), each
  counted equally, which cancels a steady change over time; also each direction's mean, half
  their difference, and the plain mean;
- straight-line fits of the shift against the years between the exams and against the
  difference in how much of the breast the crop removes (not on line 8);
- the same for the score minus the radiologist's category;
- for a fine-tuned variant, its shift minus the pretrained model's, and the *two-model shift*:
  the variant's score on the implant exam minus the pretrained model's score on the no-implant
  exam, since a fine-tuned model is meant for implant exams only;
- the shares of women whose predicted category is higher, the same, or lower at the implant exam;
  on the headline, the full 4 × 4 table of predicted categories.

A line is split by direction only when both directions hold at least `--min-cell` women;
otherwise it gives the plain mean only.

**Agreement with the radiologist:** the quadratic-weighted kappa, exact agreement, agreement
within one category, and the mean of predicted minus reference category, on the test women's
implant exams, their no-implant exams, and the development women's exams. For a variant, each is
also given minus the pretrained model's value.

**The verdict for a variant.** From the interval of its kappa minus the pretrained model's, on
implant exams:

- "improved agreement with the radiologist's call on implant exams" if the interval lies wholly
  above zero;
- "lower agreement with the radiologist's call on implant exams" if it lies wholly below zero;
- "not determined at this size" otherwise.

Beside it, always, is the change on exams without an implant, with its own word: "fell" if its
interval lies wholly below zero, "no fall shown" if its lower limit is above -0.10, and "not
determined at this size" otherwise. This is given separately for the test women's no-implant
exams and for the development women's exams. The words are read from the unrounded interval, so
rounding never changes a word.

**Measures added for comparison with other studies** (added on 2026-12-11, after the first
results had been seen), in a block of their own: accuracy; top-2 and top-3 accuracy; accuracy for
dense (c, d) against not dense (a, b); the AUC of each category against the rest and their macro
average; and kappa unweighted, linear, and quadratic. A category with fewer than 5 reference
exams gets no AUC. The quadratic-weighted kappa stays the main measure.

**Also added after the first results:** the standard deviation of the shift by direction on each
line; the kappa on implant exams minus the kappa on no-implant exams; and, in the yardstick, the
share of women whose predicted category changes between two consecutive exams.

**Exams with an unclear grey scale** are scored as stored and marked. The record counts them among
the paired women and their pairs.

**Intervals.** Every interval is a bootstrap that resamples women, with all of each woman's exams:
10,000 draws, percentile limits, 95%. For the paired comparison women are resampled within each
direction.

**Printing.** Every measure and interval limit is printed to four places, and every count it
rests on is exact. A measure on fewer than `--min-cell` women is "not estimated". The record,
`export/reading_record.json`, starts with the limitations from the decision record and what the
estimates rest on.
