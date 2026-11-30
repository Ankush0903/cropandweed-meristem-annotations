# Frozen protocol: held-out CropAndWeed meristem test

Fixed on 2026-11-29 BEFORE any plant of this sample was annotated or any model was run on it.
Nothing below may be changed after annotation starts. Commit this file and sample.json (e.g. to the public
annotation repository) before annotating, so the date is verifiable.

## Sample
- Pool: all ground-truth broadleaf weeds (CropOrWeed2 *Weed* minus grasses, GT box diagonal >= 40 px) in the
  51 test-split sessions (402 images) that contributed no plant to the original
  100-plant exploratory sample. Pool size 391 weeds.
- Simple random sample of 120 weeds (seed 2026, at most 2 per image), drawn without any
  model output. Sizes: {'small': 50, 'medium': 38, 'large': 32} (cuts 72 / 152 px, reporting only).

## Annotation
- Same written protocol and blind click tool as the exploratory sample: dicots, the point where the youngest leaves
  emerge seen from above; several shoots -> the main one; not visible -> marked hidden and excluded.
  `python annotate_cnw_meristem.py --gt_dir ground_truth/heldout --round 1`
- A second, independent annotator (weed-science training preferred) clicks the same plants as round 2, blind to
  round 1. Adjudication rule, fixed now: a plant is scored only if both mark it visible; the primary ground truth
  is annotator 1; the mean of both clicks is a sensitivity analysis; no click is edited after seeing any output.

## Methods (frozen; no retraining, no threshold or crop change)
- Label rule for FT: placed stem points (> 2 px from box centre) of broadleaf weeds with 40 <= diagonal < 152 px.
- Pipeline: YOLOv8n (conf 0.25, imgsz 1024), context crop kappa 0.2, s_min 64, prompt "the apical meristem",
  beam 3, first box inside the YOLO box else the first box; no box -> box centre.
- Compared: C_geo, FT, FT-all, KP (YOLOv8n-pose), the larger KP and audited-label P2PNet models at the checkpoints
  selected on the validation split, P2PNet (all labels), mask centroid. Weights (sha256):
  - YOLOv8n detector: `f904b02677024df7b24f2a4de705c02d1706e9fbf5511f37f7fcb27cfc079719`
  - FT (Florence-2, audited labels): `1b2c67aa9288077a5c7e04004d7879f59450e4bf81a021a8782a5781c3128d2e`
  - FT-all (Florence-2, all labels): `3b66b66b47d15ddff85db3a3a15e85edbf163e86625dc141aacbce711d95af5f`
  - KP (YOLOv8n-pose, audited labels): `73347a6f9b05b7de14b8c5e58034f97e5ea2077b4540e1c117631599e01ba168`
  - P2PNet (all labels): `1ea82b601e8318ba18f434f892a1f295b3a1234aa7362c823a49be0b70d879bf`

## Analysis (fixed now)
- Matching: YOLO weed detection to GT weed by greedy IoU >= 0.5.
- Primary endpoint: on detected, visible plants, mean MDE of FT minus C_geo (px); 95% CI from a bootstrap that
  resamples recording sessions; p from a session-level sign-flip permutation test. The sample is self-weighting
  (simple random), so no stratum weights.
- Secondary: median MDE, share <= 10 px and <= 20 px, nMDE; all-weed success (point <= 10 px, missed weeds =
  failures); FT vs each other method with the same tests; Holm correction over the secondary comparisons.
- Script: analysis_revision.py logic applied to this sample (to be added as a held-out mode before scoring).

## Addendum 1 (2026-11-30 15:51 CST), before annotation started and before any scoring
Annotators:
- Round 1 (primary ground truth): the first author, using the written protocol above, blind to every model output
  (the tool shows only the GT box and the species; images in a fixed shuffled order, seed 1001).
- Round 2: a second independent annotator was not available when annotation began. If one becomes available before
  scoring, they click all 120 plants as round 2, blind to round 1 and to model outputs, and the adjudication rule
  above applies unchanged. Otherwise round 2 is the first author re-clicking all 120 plants at least 7 days after
  finishing round 1, in a different shuffled order (seed 1002), without looking at round 1; it is then reported as
  intra-annotator repeatability only, and inter-annotator agreement is stated as not assessed. In both cases a plant
  is scored only if it is marked visible in both rounds, and round 1 stays the primary ground truth.
Scoring script (replaces "to be added" above): score_heldout.py, written and tested with random in-box placeholder
clicks only (no method accuracy on this sample was computed or viewed). Run only after round 1 is complete.
Methods trained after this protocol was written are frozen in a later addendum, with checkpoint sha256, before scoring.
