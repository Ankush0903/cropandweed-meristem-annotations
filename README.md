# CropAndWeed meristem annotations

Human annotations of the **apical meristem** of broadleaf weeds in the public
[CropAndWeed dataset](https://github.com/cropandweed/cropandweed-dataset). The repository also contains the plant
lists and code used to evaluate weed meristem localization with YOLOv8 and a fine-tuned Florence-2
vision-language model.

The repository contains:

- **95 meristem annotations, in two rounds.** These come from a stratified sample of 100 test-split broadleaf weeds. The same annotator clicked every plant twice, blind and in shuffled order. Round 1 is the ground truth; round 2 measures the annotator's repeatability.
- **The audited training plants.** These are the CropAndWeed plants whose stem points were used as fine-tuning targets (3,754 training and 536 validation plants). The uncleaned list used for the FT-all ablation is included as well.
- **The session-based train/validation/test split** (6,157 / 776 / 772 images).
- **The target points our methods predicted** for the sampled plants, plus aggregate test-split statistics.
- **The code** for the full pipeline, and a script that reproduces the annotation-based statistics from `data/` alone.

> **This repository contains no CropAndWeed data**: no images and none of its bounding boxes, stem points, labels,
> species names or masks. CropAndWeed may not be redistributed. Download it from its
> [official repository](https://github.com/cropandweed/cropandweed-dataset) and use it under its licence. Plants are
> identified only by image file name and `plant_id`. `code/attach_cropandweed.py` joins the CropAndWeed annotations
> back on from your own copy.

## Contents

```
data/
  annotations/
    meristem_annotations.csv      both rounds in one table (100 sampled plants)
    round1/, round2/              raw output of the click tool, one JSON per image
    sample_design.json            sampling parameters, strata, population counts, sampled plant ids
  training_lists/
    audited_{train,val}.csv       fine-tuning targets of FT and KP (image, plant_id)
    all_stem_points_{train,val}.csv   uncleaned targets of the FT-all ablation (image, plant_id)
  splits/{train,val,test}_images.txt   session split, image file names
  heldout/
    PROTOCOL.md                   frozen protocol of the confirmatory held-out test (fixed before annotation)
    sample_ids.csv                the 120 held-out plants (image, plant_id)
    sample_design.json            how they were drawn (pool, excluded sessions, seed)
    SHA256SUMS                    checksums of the full local sample file and of the scoring scripts
    heldout_annotations.csv       both annotation rounds in one table (120 held-out plants)
    round1/, round2/              raw output of the click tool, one JSON per image
  predictions/
    target_points_sampled_plants.csv   target point of every method for the 100 sampled plants
    test_split_aggregates.json         detector metrics and whole-plant grounding rates over all test detections
code/                             pipeline (see "Reproducing the results")
  revision/                       scripts and Slurm jobs of the revision, as run (see "Revision code")
```

### Identifiers

- **`image`**: the CropAndWeed image file name, e.g. `vwg-0416-0015.jpg`. The first 8 characters are the recording session.
- **`plant_id`**: the 0-based row index of the plant in CropAndWeed's `data/bboxes/CropAndWeed/<image stem>.csv`. Each row of that file is `Left, Top, Right, Bottom, Label ID, Stem X, Stem Y`.
- **`det_id`**: the index of the YOLOv8n detection matched to the plant (greedy IoU ≥ 0.5) among the detections of our detector in that image. Our detector's weights are not released (see Licences). A retrained detector numbers its detections differently, so use `attach_cropandweed.py sample --rematch <run>`.

All coordinates are in pixels of the original 1920 × 1088 images. The origin is the top-left corner, x points right and y points down.

### `meristem_annotations.csv`

| column | meaning |
|---|---|
| `image`, `plant_id`, `det_id` | identifiers (see above) |
| `stem_type` | `at_center`: the CropAndWeed stem point lies ≤ 2 px from its box centre (a likely default); `placed`: elsewhere |
| `size` | `small` / `medium` / `large`: ground-truth box diagonal < 72.1, 72.1–152.1, ≥ 152.1 px (tertiles of the population) |
| `stratum` | `stem_type/size`; the sample has near-equal quotas per stratum |
| `r1_visible`, `r1_x`, `r1_y` | round 1: 1 if the meristem was visible, and the click position (empty if not visible) |
| `r2_visible`, `r2_x`, `r2_y` | round 2, same format |

Annotation protocol, fixed before annotation began: the meristem is the point where the youngest leaves emerge, seen
from above; for plants with several shoots, the main one. The tool showed only the weed's bounding box, never the
CropAndWeed stem point, the box centre or any model output. Plants whose meristem was hidden or blurred were marked
not visible (5 in round 1, so n = 95 are scored). One annotator made all clicks.

### Population weights

`sample_design.json` → `population_count_per_stratum` gives the number of plants in each stratum among all
2,456 eligible plants. These are YOLO-detected broadleaf weeds in the test split with a ground-truth box diagonal
of at least 40 px. Population means weight each stratum by its share, `count / 2456`.

### `target_points_sampled_plants.csv`

One `<method>_x`, `<method>_y` pair per method. If a method returned no point, the cell is empty and the scorer uses
`cgeo` instead.

| method | |
|---|---|
| `cgeo` | centre of the YOLOv8n box (baseline) |
| `Z0` | zero-shot Florence-2-large-ft, tight crop, "the apical meristem of the weed" |
| `Z1`–`Z3` | zero-shot, context crop (κ = 0.5, s_min = 160), "the apical meristem" / "the shoot tip" / "the growing tip of the plant" |
| `FT` | Florence-2-large-ft fine-tuned on the audited stem points (κ = 0.2, s_min = 64) |
| `FT_all` | the same, fine-tuned on all broadleaf stem points (ablation) |
| `KP` | YOLOv8n-pose trained on the audited stem points (ablation) |

### Training lists

- **`audited_*`**: broadleaf weeds (CropOrWeed2 *Weed* without Fine24 *Grasses*) with a box diagonal of 40–152 px, whose stem point lies more than 2 px from the box centre. Only training- and validation-split images are used.
- **`all_stem_points_*`**: every broadleaf weed with a box diagonal of at least 40 px.

The validation lists keep the first 536 plants in file-name order (`--val_max 536`); this is the same for both lists.

### Held-out test

The 100-plant sample above was also used to choose the label rule, so its results are exploratory. `data/heldout/`
freezes a confirmatory test before any of its plants were annotated: 120 broadleaf weeds drawn at random, without
any model output, from the test-split sessions that contributed no plant to the first sample. `PROTOCOL.md` fixes
the annotation, the methods and checkpoints, the matching rule, the primary endpoint and the statistical tests;
addenda are appended (never edited) and each is dated before the results it affects were computed. The commit
history records when each part was fixed. Addendum 6 records a deviation: the second round (the same annotator; no
second annotator was available) was clicked one day after the first instead of after seven days, and after the
aggregate first-round results had been seen.

`heldout_annotations.csv` has one row per held-out plant: `r1_*` / `r2_*` are the first and second round
(visible flag and click in original image pixels; empty when not visible). As fixed in the protocol, a plant is
scored if it is visible in both rounds, round 1 is the ground truth, and the mean of both clicks is a sensitivity
analysis. `code/revision/score_heldout.py` is the scoring script whose checksum is in `SHA256SUMS`.

## Reproducing the results

**Annotation-based statistics (no GPU, no CropAndWeed download).** These cover the annotator's repeatability, and the MDE of every method: population-weighted mean with a stratified-bootstrap 95% CI, median, ≤ 10 / 20 px, Wilcoxon tests, and size breakdown.

```bash
pip install numpy pandas scipy
cd code && python reproduce_tables.py
```

**Statistics that need CropAndWeed's own annotations.** These are nMDE, the CropAndWeed stem point scored as a method, and the stem-point audit.

```bash
git clone https://github.com/cropandweed/cropandweed-dataset   # then run its cnw/setup.py to download the data
CNW_ROOT=/path/to/cropandweed-dataset python reproduce_tables.py --with_cropandweed
```

**Full pipeline (GPU).** This prepares the YOLO dataset, trains YOLOv8n, runs zero-shot and fine-tuned Florence-2, runs the KP ablation and scores everything. `code/run_pipeline.sh` lists the steps in order; `code/paths.py` documents the `CNW_ROOT` and `WORK_DIR` environment variables. We used Python 3.10 and `requirements.txt`; the base model is [`microsoft/Florence-2-large-ft`](https://huggingface.co/microsoft/Florence-2-large-ft). Retrained models will differ slightly from ours, so expect close but not identical numbers.

Notes:

- The bootstrap CI of the annotator's median repeatability printed by `reproduce_tables.py` (seed 0) is [1.9, 2.9] px. The value reported in the manuscript, [1.9, 3.0], came from a separate bootstrap run. All other statistics reproduce exactly.
- Millimetre values use a **nominal** scale of 36/50 × 1100/1920 ≈ 0.41 mm/px. It is derived from the acquisition geometry reported for CropAndWeed (full-frame sensor, 50 mm lens, about 1.1 m height) and is not a calibration.

## Revision code

`code/revision/` holds the scripts added or changed during the revision (held-out test, label controls, extra seeds,
HRNet, SegFormer, the reimplementation of Ma et al. 2026, P2PNet on audited labels, latency, WeedStemDetection and
field comparisons) and the Slurm jobs that ran them, exactly as they were run, so that the checksums in
`data/heldout/SHA256SUMS` can be verified. Unlike the files in `code/`, they have not been moved to `code/paths.py`:
paths to our cluster are hard-coded at the top of each script and must be edited before use, and they need the
CropAndWeed data and the trained checkpoints, which are not distributed here.

## Licences

- **`data/`**: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); see [`LICENSE-DATA.md`](LICENSE-DATA.md). The annotations refer to CropAndWeed images, whose licence allows non-commercial use only, including for derivative works.
- **`code/`**: GNU AGPL-3.0; see [`LICENSE`](LICENSE). The code builds on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is AGPL-3.0.
- **CropAndWeed**: © AIT Austrian Institute of Technology GmbH, under [its own licence](https://github.com/cropandweed/cropandweed-dataset/blob/main/LICENCE). It is not included here.
- **Florence-2**: © Microsoft, MIT licence. It is downloaded from Hugging Face and not included here.
- **Trained model weights are not released.** Weights trained on CropAndWeed must stay non-commercial under the CropAndWeed licence. Ultralytics distributes YOLO under AGPL-3.0, which does not allow such a restriction.

## Citation

If you use these annotations, please cite the CropAndWeed dataset, as its licence requires. Use the BibTeX entry
from its repository:

```bibtex
@InProceedings{Steininger_2023_WACV,
    author    = {Steininger, Daniel and Trondl, Andreas and Croonen, Gerardus and Simon, Julia and Widhalm, Verena},
    title     = {The CropAndWeed Dataset: A Multi-Modal Learning Approach for Efficient Crop and Weed Manipulation},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    month     = {January},
    year      = {2023},
    pages     = {3729-3738}
}
```

A citation for the accompanying article will be added here once it is published.
