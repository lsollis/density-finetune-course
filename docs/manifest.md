# The manifest

The manifest is the table the code reads to find the images. It is a CSV file with a header line
and one row per image, plus one row for each exam that has no image at all. It is built on the
machine that holds the data and never leaves it.

## Columns

The first seven columns are required. The rest are optional: they are only needed by the
analyses that compare a woman's exams with each other, or to leave an exam out. Any other column
is ignored.

| Column | What it holds | Allowed values |
|---|---|---|
| `woman_key` | An identifier for the woman, used to keep her in one set and to pair her exams | Any text, not blank |
| `exam_key` | An identifier for the exam; all images of one exam share it | Any text, not blank |
| `view` | Which of the four standard views the image is | `L-CC`, `L-MLO`, `R-CC`, `R-MLO`; blank only on the single row of an exam with no image |
| `image_path` | The image file, relative to the image folder given at run time (or to the manifest's folder) | A path; each file on one row only. Blank only for an exam with no image |
| `density_reference` | The radiologist's density category | `a`, `b`, `c`, `d`, or blank if there is none |
| `set` | The woman's set | `train`, `validation`, `test`, `development` (in this study, women with no implant at any exam), or blank |
| `implant` | Whether the exam shows an implant | `1` or `0` |
| `exam_order` (optional) | The exam's position among the woman's exams, earliest first. Built from the dates on the data machine; no date goes in the manifest | A whole number from 1, the same on every row of an exam and different for each exam of a woman. Numbers may skip; a gap means an exam in between that is not listed |
| `left_out` (optional) | A short reason when an exam is excluded from every analysis, for example a partial view | Blank, or a few words with no identifier or date. The exam stays listed and counted, but is never scored, trained on, or paired |
| `unit_model` (optional) | The model of mammography unit | Any text; blank or `mixed` means unknown |
| `detector_spacing` (optional) | The imager pixel spacing, which tells the image's scale. Another column can be named at run time | One number, such as `0.07`. Two exams are on the same scale when the numbers agree to within 2%. Anything else counts as unknown |
| `prior_breast_cancer` (optional) | Whether the woman had breast cancer before the exam | `1`, `0`, or blank for unknown |
| `years_from_first_exam` (optional) | Years since the woman's first exam on record, built on the data machine | A number from 0, or blank |

`density_reference` uses the BI-RADS letters: `a` almost entirely fatty, `b` scattered areas of
fibroglandular density, `c` heterogeneously dense, `d` extremely dense. Letters avoid any
confusion with counts.

Which women go in which set, which density call is the reference, and which exams show an
implant are all decided before the manifest is built. The code only carries those decisions.

### How the optional columns affect the pairs

The last four columns are compared between the two exams of a pair.

- **Scale.** If the two exams are on different scales, the pair moves, when it can, to the two
  exams of the woman's first two runs that are on the same scale and skip the fewest exams. The
  original pair is always kept beside the moved one. `--do-not-move-pairs` turns this off and
  `--same-scale-within` changes the 2%.
- **Prior breast cancer.** A pair whose exams differ in the flag is marked and counted. It is only
  dropped from that line with `--cancer-flag-keeps-a-pair-out`.
- **Unit.** A pair whose exams come from different unit models goes on the different-units line.
- An unknown value never removes a pair; it is counted on its own line.

Each optional column must hold one value per exam, except the spacing column, where an exam whose
images disagree is read as `mixed`. `--spacing-column NAME` reads the spacing from another column,
and `--mark-column NAME` carries a per-woman flag into the pairs file.

## What stops a run

The reader stops before opening any image if the manifest contradicts itself:

- a required column is missing, or the file has no rows;
- a `woman_key` or `exam_key` is blank;
- a row has a blank `view` but a filled `image_path`, or the reverse;
- a `view`, `set`, `implant`, or `density_reference` value is not allowed;
- the same image file appears on two rows;
- a woman appears in more than one set;
- an exam belongs to more than one woman, or has more than one `implant` or `density_reference`
  value;
- `exam_order` is not a whole number from 1, differs within an exam, or repeats within a woman.

## What is counted instead of stopping

An exam that cannot be scored stays in the manifest, is skipped, and is counted by implant status
under its reason:

- a view missing;
- a view repeated (the code never chooses between two images);
- a view missing and another repeated;
- a problem found when the images are prepared, such as an image smaller than the model's input
  or a file that is not found.

A repeated view should be resolved when the manifest is built (the earliest image is kept). If
one is still listed twice, `infer` and `train` stop and say how many such exams there are;
`counts` reports them without stopping.

List every exam of every woman, scorable or not, so the counts are complete. An exam with no
image on file gets one row with blank `view` and `image_path`. Its implant status cannot be
confirmed from an image, so it is counted separately and never used in a pair.

An exam with no `density_reference` can still be scored; it just cannot be used where a reference
is needed.

## Counts before scoring

```
python -m density_finetune.counts --manifest PATH [--min-cell N]
```

This prints, from the manifest alone: the overall counts, exams by implant status and by whether
they can be scored, and, if `exam_order` is present, how many women have both implant and
no-implant exams and which exams would be compared. Counts from 1 to N-1 are printed as "fewer
than N" (N is 5 by default).

Messages and counts give numbers of rows, exams, and women, and line numbers in the manifest, but
never an identifier or a path, so console output can be copied off the data machine.

## A made-up example

```
woman_key,exam_key,view,image_path,density_reference,set,implant,exam_order
SYN-W0001,SYN-W0001-E1,L-CC,images/SYN-W0001-E1_L-CC.png,b,train,0,1
SYN-W0001,SYN-W0001-E1,R-CC,images/SYN-W0001-E1_R-CC.png,b,train,0,1
SYN-W0001,SYN-W0001-E1,L-MLO,images/SYN-W0001-E1_L-MLO.png,b,train,0,1
SYN-W0001,SYN-W0001-E1,R-MLO,images/SYN-W0001-E1_R-MLO.png,b,train,0,1
```

`density_finetune.synthetic.make_synthetic_dataset` writes a made-up manifest like this, with
made-up images, for the tests.
