# Glossary

## Words used throughout

| Word | Meaning |
|---|---|
| Exam | One screening mammogram of one woman: four views (L-CC, L-MLO, R-CC, R-MLO) |
| Score | The mean category under the model's four probabilities: 1 × the first + 2 × the second + 3 × the third + 4 × the fourth. It runs from 1 to 4 and moves smoothly when the probabilities move |
| Predicted category | The category with the highest probability |
| Reference category | The radiologist's BI-RADS density category for the exam (a, b, c, d) |
| Paired woman | A test-set woman with at least one exam with an implant and one without |
| Run | A woman's consecutive exams with the same implant status |
| Direction | Which status came first: no implant first, or implant first |
| Shift | The score on a woman's implant exam minus the score on her no-implant exam |
| Development women | Women with no implant at any exam, outside the training, validation, and test sets; used for checks |
| Variant | Which layers are fine-tuned: `fc`, `conv5-and-fc`, or `all` |
| Data machine | The machine that holds the images. Only `export/` folders are copied off it |
| Decision record | A file completed before the paired comparison is run. It fixes the headline, the checksums of every input, and the bootstrap seed |

## Checks

| Check | What it does |
|---|---|
| Side check | Confirms the breast is on the expected side after the right views are flipped: few images should be bright in the outer third away from the breast |
| Grey-scale check | Measures which way each image's grey scale runs. A bright background makes the exam unscorable; an unclear one is used as stored and marked |
| One-category check | Stops the pipeline if the model puts 90% or more of the development exams in a single category, a sign that the input does not suit it |
| Precision floor | From the yardstick: the narrowest interval the design could give for the implant effect, written down before the test women are scored |
| Crop difference | Flags a difference by implant status in how much of the breast the crop removes (more than 10 percentage points in the share of images cut, or 2 in the median share removed); results then carry a sentence saying so |

## What the exported records may print

Every number in an `export/` record is one of three kinds:

- **D, describing the women:** counts of women or their exams by something about the women (set,
  age, direction, number of exams). A count of 1 to 4 is printed as "fewer than 5", and no count
  may be recoverable by subtraction. No minimum or maximum is printed, and a quantile only when at
  least 5 values lie on each side of it.
- **P, model performance:** every measure from model outputs and the counts it rests on. Printed
  exactly, to four places.
- **I, images and equipment:** counts of images by view, size, or reason they cannot be used.
  Printed exactly.

A performance table split by something about the women (for example by direction) is only split
where every part holds at least 5 women. A measure on fewer than 5 women is "not estimated".
