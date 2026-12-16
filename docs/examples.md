# Example cases

The example images in the report were chosen by a fixed procedure, decided before any fine-tuned
output was looked at, so that they are not hand-picked for effect. There are four kinds of case:

1. the model and the radiologist agree, on an implant exam;
2. they differ by two categories or more, on an implant exam;
3. a woman whose predicted category changes between her no-implant and her implant exam;
4. a woman whose predicted category stays the same.

Within each kind the candidates are listed in a random order drawn from a seed written down
before the search, and the first suitable one is used.

## The search

```bash
python -m density_finetune.examples --manifest PATH --image-root DIR \
    --pairs runs/pairs-2026-12-08 --seed N --per-kind N \
    --model pretrained RUN [RUN ...] --model fc:1 RUN [RUN ...] \
    --exclude-column implant_one_side \
    --output-dir runs/examples-1
```

- `--manifest`: a manifest holding both the validation women and the paired women.
- `--model`: inference runs on those women. Kinds 1 and 2 are listed for each model given; kinds 3
  and 4 for the pretrained model only.
- `--seed`: the seed written down before the search. Each kind and model has its own random
  stream, so adding a model does not reorder another's list.
- `--per-kind`: how many cases of each kind, the same for every kind.
- `--exclude-column`: a manifest column whose flagged women are never drawn; may be repeated.

Kinds 1 and 2 are drawn from validation exams first, and from the paired women only if a model
has no validation exam of that kind. Kinds 3 and 4 need two exams, so they come from the paired
women, leaving out any small group that could identify someone.

The search opens no image. It writes `stays_on_data_machine/candidates.csv` (identifiers and
image paths, which stay on the data machine) and `export/examples_record.json` (the seed and the
number of candidates of each kind).

## The review

The candidates are then looked at on the data machine. An image is used only if it shows no
burned-in text or identifying mark, and its caption gives only the kind of case, how it was
drawn, the implant status, the view, the model, and the two categories. The notebook used for
that review displays the study's images and is not part of this repository.
