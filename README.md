# Dense weed detection on the ACRE benchmark: a controlled study

Code and logs for the paper "What limits dense weed detection in maize and bean fields? A controlled, size-stratified study on the ACRE benchmark" (Alipour and Balafar, submitted to Smart Agricultural Technology).

## Setup
- Dataset: ACRE Crop-Weed Dataset (https://zenodo.org/records/8102217), official split, weed class only.
- Models: Ultralytics YOLO (v8.4.48), COCO-pretrained weights.

## Files
| File | Purpose |
| --- | --- |
| `worker_e3_augmentation.py` | Training worker for the augmentation recipes A, B, C and S (experiment E3). |
| `innerloss.py` | Inner-CIoU loss patch with a self-test (`innerloss.selftest()`). |
| `worker_e7_innerloss.py` | Training worker for CIoU against Inner-CIoU (experiment E7); checks on every epoch that the loss was actually used. |
| `02_paired_bootstrap.ipynb` | Paired image-level bootstrap of checkpoint differences. |
| `03_bootstrap_and_ensembling.ipynb` | Bootstrap and weighted boxes fusion ensembling. |
| `04_error_analysis_and_containment.ipynb` | Size, density and IoU error analysis, and the containment check. |

## Notes
- The run ledger (47 training runs) is in Appendix A of the paper.
- Scripts for the remaining experiments (input size, model size, P2 head, test-time augmentation) were run from Kaggle and Colab notebooks and are not all included here yet.

## License
MIT.
