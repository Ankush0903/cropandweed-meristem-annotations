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

## Addendum 2 (2026-11-30 16:30 CST), round 1 finished, before any scoring
Round 1 was completed for all 120 plants (first pass: 71 marked visible, 49 not visible; 37 of the 49 were small,
40-72 px). Because this hidden rate was far above the exploratory sample's (5 of 100), the annotator re-reviewed the
plants marked not visible with the unchanged criterion (visible = the point where the youngest leaves emerge can be
located from above), still blind to every model output on these images; no model had been scored on this sample.
After the re-review 105 plants are visible and 15 are not (small 38/50, medium 36/38, large 31/32 visible). The
re-reviewed round 1 is the primary ground truth. The click tool saves in place, so the first pass survives only
as the counts above (which plants were re-marked was not kept); the paper reports both counts.

## Addendum 3 (2026-11-30 16:37 CST), before any scoring
The primary endpoint (FT minus C_geo, both frozen in the original protocol) is scored now, with
`score_heldout.py --primary_only` (only C_geo and FT are computed). Several secondary methods are still training;
they are frozen with their checkpoint sha256 in Addendum 4 before any secondary comparison is computed. None of them
can be changed in response to the primary result: their training and checkpoint selection use only the train and
validation splits, and their test predictions come from the job that trained them.

## Addendum 4 (2026-11-30 20:52), before any secondary held-out scoring
Methods added after the protocol was written, frozen at the checkpoints selected on the validation split; scored with the same matching, endpoints and tests as above (all secondary, Holm-corrected together with the other secondary comparisons). The primary endpoint is unchanged. Each model and its predictions for every test image come from the job that trained it; no job read the held-out clicks. Weights (sha256):
  - FT seed 1: `742eb8075a3fda4980117770134e1cc9c1f59ea6bbef7ad70219f45140238cd1`
  - FT seed 2: `66e7b139ddc6e429e2ded7c9f6d942b075de6c9109b1c86f97c73a72d14c4616`
  - FT-all seed 1: `f37dfbefd9e4bfffef30fd7538446f0f034e68cd801fc3eab42d6715dd9645bf`
  - FT-all seed 2: `fa964e42fb51ac009d3f2b3089676711e2fbafff3e2b13058097f2991906db98`
  - FT control, off-centre only: `01528094fda199958eff4ee5367c17abd4d71c7a2730b69f29409f756c898188`
  - FT control, size only: `06d6695404a4ea46b8fbaf4816276d2eba20c8959c3eae8cb4f3c9e68e266bfd`
  - FT control, count-matched: `bbb8bcbce0b184bdb6afbdded4a0a1a7caed4fa622321fc18cafc8e88124b486`
  - KP YOLOv8n-pose seed 1: `47a5be1c38510c743d0410d283639b9231f6ac0a860ec1df1e37a25574f70f75`
  - KP YOLOv8n-pose seed 2: `7278583f6013ac78b345244d69380d330191465f6af65f1f554e3806f8c16d76`
  - KP YOLOv8m-pose: `6cb1b1cdf89f70760e8827e0ad928793ec6b676716bc0ef95403f0fb2f8f54e4`
  - KP YOLOv8l-pose: `4e4ebb794104fa5f76e0b79d745fd496bc712744db95f65302f1578c0fd4863d`
  - KP YOLOv8n-pose, all labels: `d1dfad37789032678eecab6e0ae172f3dd329fb3311ccf115d972bd2473c351b`
  - P2PNet, audited labels (v2): `36fe2bb637d84c7e060d5a2738c1d4186b6bf5a014945abc46077bf0d9daea6b`
  - HRNet-W32 heatmap seed 0: `e610cf95004c2ab6404548ee39134f0e0cf2dcd461e70de001c3f69d3b6a0add`
  - HRNet-W32 heatmap seed 1: `bb62de0f840c54d251c1906ede6d1ef4fb24f48695feb6056ab769f1bf3256ee`
  - HRNet-W32 heatmap seed 2: `37c28248df492ad77fe1351f2e9dc2f5c6c026c3b4c52ea4e2cf42ca6ebc562e`
  - SegFormer-B2 segmenter (mask centroid): `c2c425c182a09174a65f0af2aff75f1830f31d40964e9b682b5d986dc604026c`
  - Ma et al. 2026 re-implementation (EPA): `f40b1fdcc683b7d8f9474d95f4b30d05e3a8cf1cbb33fcacff17ad4fa4e95ad7`
  - Ma et al. 2026 baseline (no EPA): `311a126760af524d9c069c7363fc9bf78efe918aeaed88b286294fb1faad0913`

## Addendum 5 (2026-11-30 20:57), correction found during the first full scoring
The first full run of `score_heldout.py` (after Addendum 4) showed four rows identical to C_geo. The P2PNet runs and
Grounding DINO had per-plant targets only for the exploratory images, and the scorer fell back to C_geo for every
held-out plant without warning. Those rows are void. Corrections, made before any P2PNet held-out error was computed:
- P2PNet (all labels) and P2PNet audited v2: held-out targets are built by `p2pnet_heldout.py` from the points each
  frozen run saved for all 770 test images when it finished (before annotation), with the same assignment rule as
  `run_cnw_p2pnet.py` (best point > 0.5 inside the YOLO box; inside the plant's CropAndWeed box). No model is rerun.
  `p2pnet/test_points.csv`: `9eae6f06d7233e1098364b8056db4757ddb99b444544e498d49d3c67d84c6f7b`;
  `p2pnet-audited-v2/test_points.csv`: `4ee8a727073678cfe29e6cb18f07026fdf06cb2d439637e47c9af12c44bdfb40`.
- Grounding DINO is not in this protocol and is not scored on the held-out sample.
- `score_heldout.py` now drops, with a message, any method that has no target for any held-out image, so no method
  can silently turn into C_geo. The Holm family is the remaining secondary comparisons.
- Primary endpoint: unchanged (re-run gives an identical file).

## Addendum 6 (2026-12-01 12:07), round 2 done early (deviation)
Round 2 (the first author again; no second annotator) was clicked on 2026-12-01 12:00-12:06, about 20 h after round 1
finished (2026-11-30 16:29), not after the 7 days stated in Addendum 1. It used the seed-1002 order, without looking at
round 1 clicks or any per-plant model output, but after the aggregate held-out results (Addenda 3-5) had been seen.
Consequences, stated in the paper:
- The round-1 vs round-2 agreement is intra-annotator repeatability at a 1-day gap; memory of round 1 can make it
  look better than it is. Inter-annotator agreement is not assessed.
- Scoring follows the protocol unchanged: round 1 is the primary ground truth, a plant is scored only if visible in
  both rounds, and the mean of both clicks is a sensitivity analysis. Because the visible set changes, the results on
  the round-1 visible set (scored before round 2 existed) are kept in results/heldout/round1_only_before_round2 and
  reported alongside.
- Round-2 click files, concatenated in sorted file order (sha256): `adc1ca1c2e0226e104f9d6d9edb595d93ebd0364051c67e94006b1611ff99e60`
