# Changelog

## 2026-12-23

- Training no longer crashes when the training split has one image more than a multiple of the batch size (16). The last batch then held one image and the embedding head's BatchNorm1d raised `Expected more than 1 value per channel`; that batch is now dropped for the epoch. Fixed in `module2_train.py`, `ahp_system.py` and `ahp_system1.py`.

## 2026-12-14

- Dataset preparation (`module1_prepare_dataset.py`, `ahp_system.py`, `ahp_system1.py`) now splits photos, not crops, into train/val/test. The pads and background crop of one photo used to land in different splits, so test accuracy partly measured recognising scenes seen in training. Rebuild `ahp_dataset/` and retrain to get honest test numbers.
- `ahp_system.py` and `ahp_system1.py` seed the random generator before drawing background crops, so preparing the dataset twice gives the same files (as `module1_prepare_dataset.py` already did).

## 2026-12-13

- `detection_system.py` scores each object once per frame; the CNN used to run twice per object (once to decide, once to draw).
- `module2_train.py` skips images it cannot decode instead of training on a grey placeholder with the class label.

## 2026-12-12

- The similarity filter's reference embeddings are now built from the training pad images only, without random augmentation. Before, they included the no_pad background crops and randomly cropped and flipped images. `data/ahp_embeddings.npy` was built the old way: retrain or rerun the embedding step to regenerate it.
- `module1_prepare_dataset.py` seeds the random generator before drawing negative crops, so rebuilding the dataset gives the same files every time.
- YOLO label files that write the class id as `0.0` are now read correctly.
- `final_detection.py`, `ahp_system.py` and `ahp_system1.py` no longer run the CNN a second time on the first candidate when nothing is detected; the scores from the main loop are reused, including the per-filter checks.
- Added tests for dataset preparation, frame analysis, similarity and texture scoring.

## 2026-12-10

- Detection scripts now find `ahp_model.pth` and `ahp_embeddings.npy` in `data/` or next to the script, so the similarity filter is no longer silently disabled when running from the repo root.
- Added torch, torchvision and Pillow to `requirements.txt`.
- README documents each pipeline script, how artifacts are located and how to call detection from the flap controller, and shows the detection screenshots.

## 2026-07-02

- Organized scripts, screenshots, data artifacts, and technical paper into standard folders.
- Added README, docs, requirements, tests, and CI workflow.
