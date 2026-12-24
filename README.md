# Dense weed detection on the ACRE benchmark: a controlled study

Code and logs for the paper "What limits dense weed detection in maize and bean fields? A controlled, size-stratified study on the ACRE benchmark" (Alipour and Balafar, submitted to Smart Agricultural Technology).

## Setup
- Dataset: ACRE Crop-Weed Dataset (https://zenodo.org/records/8102217), official split, weed class only.
- Models: Ultralytics YOLO (v8.4.48), COCO-pretrained weights.

## Files
| File | Purpose |
| --- | --- |
| `worker.py` | Training worker used for the Kaggle runs (augmentation recipes A, B, C, S). |
| `02_paired_bootstrap.ipynb` | Paired image-level bootstrap of checkpoint differences. |
| `03_bootstrap_and_ensembling.ipynb` | Bootstrap and weighted boxes fusion ensembling. |
| `04_error_analysis_and_containment.ipynb` | Size, density and IoU error analysis, and the containment check. |

## Notes
- The run ledger (47 training runs) is in Appendix A of the paper.
- Further scripts (Inner-CIoU loss, P2 head, test-time augmentation) will be added.

## License
MIT.
