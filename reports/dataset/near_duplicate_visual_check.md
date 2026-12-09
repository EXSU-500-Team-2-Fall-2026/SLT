# Visual check of the 18 known near-duplicate pairs

Checked by: Giuliana Curcio (data lead)
Purpose: confirm by eye that each of the 18 published near-duplicate image pairs (listed in `src/data/known_issues.py`) shows the same lesion, as part of building the duplicate-aware split (`data/splits_v2/`, pull request #5).
Data: [`near_duplicate_visual_check.csv`](near_duplicate_visual_check.csv), transcribed from the original check sheet (`SplitV2ImageCheck_manual.xlsx`). The subset and diagnosis columns were added from `data/splits_v2/`.

## Summary

- All 18 pairs were judged to show the same lesion: 14 with high confidence, 4 as very likely (pairs 10, 11, 13 and 16).
- In pair 16 the shape, borders, internal structures and surroundings match, but the pigmentation differs between the two images.
- Pairs 3 and 6 appear to show the same lesion as each other, so their four images are probably one lesion. All four are in the training subset.
- In the duplicate-aware split, both images of every pair are in the same subset: 16 pairs in training, pair 12 in tuning, pair 16 in calibration. None crosses subsets, and none involves the held-out test set.

## Pairs

| Pair | Image 1 | Image 2 | Subset | Diagnosis | Same lesion? | Observations | Confidence |
|---|---|---|---|---|---|---|---|
| 1 | `ISIC_0033481` | `ISIC_0033421` | train | nv | Yes | Identical shape, pigmentation, and surrounding features | High |
| 2 | `ISIC_0033556` | `ISIC_0032634` | train | nv | Yes | Identical shape, borders, and internal patterns | High |
| 3 | `ISIC_0029152` | `ISIC_0033173` | train | nv | Yes | Identical shape, borders, internal structures, and surrounding features | High |
| 4 | `ISIC_0029036` | `ISIC_0027027` | train | bkl | Yes | Identical shape, borders, pigmentation, internal structures, and surrounding features | High |
| 5 | `ISIC_0027820` | `ISIC_0028209` | train | bkl | Yes | Identical shape, borders, pigmentation, internal structures, and surrounding features | High |
| 6 | `ISIC_0027689` | `ISIC_0032647` | train | nv | Yes | Identical shape, borders, pigmentation, internal structures, and surrounding features | High |
| 7 | `ISIC_0030906` | `ISIC_0024879` | train | nv | Yes | Identical shape, borders, pigmentation, and internal structures | High |
| 8 | `ISIC_0033391` | `ISIC_0034186` | train | bkl | Yes | Identical shapes, borders, pigmentation, internal structures, surrounding features | High |
| 9 | `ISIC_0025226` | `ISIC_0030074` | train | nv | Yes | Identical shapes, borders, pigmentation, internal structures, surrounding features | High |
| 10 | `ISIC_0026087` | `ISIC_0025664` | train | nv | Very likely | Similar shapes, borders, pigmentation, internal structures, surrounding features | Likely |
| 11 | `ISIC_0024736` | `ISIC_0029748` | train | nv | Very likely | Similar shapes, borders, pigmentation, internal structures, surrounding features | Likely |
| 12 | `ISIC_0024770` | `ISIC_0027811` | tune | bkl | Yes | Identical shapes, borders, pigmentation, internal structures, surrounding features | High |
| 13 | `ISIC_0027162` | `ISIC_0029061` | train | bkl | Very likely | Similar shapes, borders, pigmentation, internal structures, surrounding features | Likely |
| 14 | `ISIC_0024602` | `ISIC_0032283` | train | bkl | Yes | Identical shapes, borders, pigmentation, internal structures, surrounding features | High |
| 15 | `ISIC_0029625` | `ISIC_0024629` | train | nv | Yes | Identical shapes, borders, pigmentation, internal structures, surrounding features | High |
| 16 | `ISIC_0030000` | `ISIC_0031392` | calibration | nv | Very likely | Similar shapes, borders, internal structures, surrounding features, BUT pigmentation differs | Likely |
| 17 | `ISIC_0024437` | `ISIC_0031299` | train | nv | Yes | Identical shapes, borders, pigmentation, internal structures, surrounding features | High |
| 18 | `ISIC_0033374` | `ISIC_0033417` | train | nv | Yes | Identical shapes, borders, pigmentation, internal structures, surrounding features | High |

## Limits

This is a visual check of the 18 published pairs only, by one reviewer. It does not search for other near-duplicates, within the development data or between development and test images.
