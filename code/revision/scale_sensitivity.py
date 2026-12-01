"""
Co-author comment 16 (millimetre values): CropAndWeed has no EXIF and no scale object, so mm come from the nominal
acquisition geometry (full-frame 36 mm sensor width over 1920 px, 50 mm lens, camera ~1.1 m above ground;
Steininger et al. 2023, restated by Ma et al. 2026). GSD = 36 * h / (50 * 1920) mm/px. This script shows how the
paper's mm statements move over plausible camera heights (0.9-1.3 m), i.e. how much the claims depend on the
nominal scale. Pixel results and nMDE do not depend on it.
  python scale_sensitivity.py  -> results/revision/scale_sensitivity.csv
"""
import pandas as pd

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
OUT = f'{ROOT}/results/revision'
REPEAT_MEDIAN_PX = 2.3  # two-round repeatability, median (score_cnw_mde_gt.py)


def main():
    e = pd.read_csv(f'{OUT}/A_per_plant_errors_round1.csv')
    rows = []
    for h in (0.9, 1.0, 1.1, 1.2, 1.3):
        g = 36 * h * 1000 / (50 * 1920)
        row = {'camera_height_m': h, 'gsd_mm_per_px': round(g, 3), 'repeatability_median_mm': round(REPEAT_MEDIAN_PX * g, 2)}
        for name, col in (('FT', 'FT'), ('C_geo', 'C_geo')):
            mm = e[col] * g
            row[f'{name}_median_mm'] = round(float(mm.median()), 2)
            row[f'{name}_within_1mm_pct'] = round(float((mm <= 1).mean() * 100), 1)
            row[f'{name}_within_2mm_pct'] = round(float((mm <= 2).mean() * 100), 1)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(f'{OUT}/scale_sensitivity.csv', index=False)
    print(t.to_string(index=False))


if __name__ == '__main__':
    main()
