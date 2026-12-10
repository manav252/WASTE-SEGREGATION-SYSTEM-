# Smart Waste Segregation System

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E)
![Computer%20Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV-orange)
![License](https://img.shields.io/badge/License-MIT-green)

ML-powered waste segregation prototype combining computer vision, moisture sensing, metal detection, and robotic actuation.

## Problem Statement

Manual waste segregation is slow, unsafe, and inconsistent, especially for sanitary and mixed waste. This project proposes a low-cost automated segregation pipeline that identifies wet waste, sanitary waste, metal waste, and general waste using a combination of ML and hardware modules.

## Dataset / Source

The project includes model artifacts and detection scripts for sanitary waste classification. Hardware and system design details are documented in `docs/technical_paper_waste_segregation.pdf`.

## Tech Stack

- Python
- OpenCV
- NumPy
- Machine Learning / Computer Vision
- Moisture sensor
- Servo motors
- Robotic arm
- Electromagnet

## Workflow

1. Prepare image dataset.
2. Train sanitary waste detection model.
3. Detect wet waste using moisture sensing.
4. Detect and separate metal waste using electromagnet and robotic arm.
5. Sort remaining waste as general waste.

## Methodology

- Computer vision classifies sanitary waste.
- Moisture sensing identifies wet waste.
- Metal detection separates metallic objects.
- A shaker/conveyor mechanism improves single-item flow.
- Robotic actuation performs physical separation.

## Key Features

- Sanitary waste detection
- Metal separation with robotic arm
- Moisture-based wet waste signal
- Low-cost prototype design
- Technical paper and system flowchart

## Results / Metrics

- Approximate sanitary waste detection accuracy: 90%
- Prototype cost target: around ₹8,500
- Modular hardware/software pipeline

## Screenshots

| Open pad detection | Wrapped pad detection | Metal separation |
| --- | --- | --- |
| ![Open sanitary pad detection](screenshots/open%20sanitary%20pad%20detection.png) | ![Wrapped sanitary pad detection](screenshots/wrapped%20sanitary%20pad%20detection.png) | ![Electromagnet and robotic arm picking metal](screenshots/magnet%20detection%20with%20arm.png) |

System flowchart:

![Flowchart](screenshots/flowchart.png)

## How to Run Locally

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

On a machine without a GPU, `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
first gives a much smaller install.

### Pipeline scripts

| Script | What it does |
| --- | --- |
| `src/module1_prepare_dataset.py` | Unzips the labeled dataset, crops each annotated pad and splits crops into `ahp_dataset/train`, `val` and `test`. |
| `src/module2_train.py` | Trains the MobileNetV2 classifier and writes `ahp_model.pth` and `ahp_embeddings.npy`. |
| `src/final_detection.py` | Live camera detection using the trained model, the calibrated visual filters and embedding similarity. |
| `src/ahp_system.py` | All-in-one version: trains on first run if no model exists, then starts live detection. |
| `src/ahp_system1.py` | Same as `ahp_system.py`, but also draws the object's centre and X/Y coordinates (useful for aiming the robotic arm). |
| `src/detection_system.py` | Detection module that prints `RESULT`, `X` and `Y` each second; `get_detection()` returns the result with the object's coordinates. |

The scripts look for `ahp_model.pth` and `ahp_embeddings.npy` in the working directory, next to the
script, and then in `data/`. The trained embeddings are committed as `data/ahp_embeddings.npy`; the
model weights are not, so run `module2_train.py` (or `ahp_system.py`) once to create them.

To use detection from the flap controller:

```python
from final_detection import load_model, get_result

model, db_emb = load_model()
if get_result(frame, model, db_emb) == 1:
    ...  # open the sanitary-waste flap
```

## Folder Structure

```text
.
├── data/          # ahp_embeddings.npy (training embeddings)
├── docs/          # methodology, architecture, findings, technical paper (PDF)
├── screenshots/   # detection results and system flowchart
├── src/           # dataset prep, training and live detection scripts
├── tests/
├── README.md
└── requirements.txt
```

## Future Improvements

- Expand classification to plastic, paper, glass, and organic waste.
- Add IoT monitoring dashboard.
- Improve robotic arm speed and precision.
- Add more labeled image data and model evaluation reports.
