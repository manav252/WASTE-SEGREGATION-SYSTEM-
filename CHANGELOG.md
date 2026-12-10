# Changelog

## 2026-12-10

- Detection scripts now find `ahp_model.pth` and `ahp_embeddings.npy` in `data/` or next to the script, so the similarity filter is no longer silently disabled when running from the repo root.
- Added torch, torchvision and Pillow to `requirements.txt`.
- README documents each pipeline script, how artifacts are located and how to call detection from the flap controller, and shows the detection screenshots.

## 2026-07-02

- Organized scripts, screenshots, data artifacts, and technical paper into standard folders.
- Added README, docs, requirements, tests, and CI workflow.
