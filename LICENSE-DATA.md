# Licence for the files in `data/`

The annotations, lists and predictions in `data/` are licensed under the
**Creative Commons Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0)**:
https://creativecommons.org/licenses/by-nc/4.0/ (legal code:
https://creativecommons.org/licenses/by-nc/4.0/legalcode).

The code in `code/` is licensed separately, under the GNU Affero General Public License v3.0 (see `LICENSE`).

## Relation to the CropAndWeed dataset

These files refer to images of the CropAndWeed dataset (Steininger et al., WACV 2023,
https://github.com/cropandweed/cropandweed-dataset), which is owned by AIT Austrian Institute of Technology GmbH
and released under its own licence for **non-commercial purposes only**.

- This repository contains **no CropAndWeed data**: no images or image crops, and none of its bounding boxes,
  stem points, label IDs, species names or segmentation masks. Plants are referred to only by the image file name
  and `plant_id`, the row index in CropAndWeed's `data/bboxes/CropAndWeed/<image>.csv`.
- To use these annotations you need your own copy of CropAndWeed, obtained from its official source and used under
  its licence terms, including its citation requirement.
- The CropAndWeed licence does not allow derivative works to be used commercially. Because these annotations
  refer to CropAndWeed images, the NonCommercial terms of CC BY-NC 4.0 apply to them as well.
