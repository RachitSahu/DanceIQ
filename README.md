# DanceIQ — Notebook-first AI Dance Evaluation

This is a notebook-first academic project with a separate Python/Streamlit application.

## What it does
- Extracts frames from dance videos.
- Uses pretrained YOLOv8n-Pose (COCO 17 keypoints) for human pose estimation.
- Uses ByteTrack through Ultralytics to track people across frames.
- Computes normalized pose sequences and selected joint-angle features.
- Aligns reference and performer sequences with Dynamic Time Warping (DTW).
- Produces an estimated pose-similarity score, joint-level diagnostics and annotated videos.
- Provides a Streamlit app for uploading a reference and an attempt video.

## Important: no custom dance model training is required in this version
The selected pose model is pretrained `yolov8n-pose.pt`. Ultralytics downloads it
on first use. DanceIQ does not train YOLO on a dance dataset. Instead, it builds
a choreography comparison system on top of pretrained pose landmarks.

For objective choreography evaluation, provide:
1. a reference video showing the target choreography; and
2. a performer video attempting that same choreography.

An arbitrary video can be pose-tracked on its own, but it cannot be scored for
choreography correctness without a reference sequence.

## Setup (Windows)
Use Python 3.10 or 3.11. Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name danceiq --display-name "Python (DanceIQ)"
```

Open this folder in VS Code or Jupyter. Select kernel **Python (DanceIQ)**.

## Run notebooks in order
Open `notebooks/` and run:
1. `01_video_preprocessing.ipynb`
2. `02_pose_estimation.ipynb`
3. `03_multi_person_tracking.ipynb`
4. `04_joint_angle_analysis.ipynb`
5. `05_dtw_comparison.ipynb`
6. `06_accuracy_scoring.ipynb`
7. `07_model_evaluation.ipynb`

Before running, put your two MP4 videos here:
- `data/reference/reference.mp4`
- `data/performer/performer.mp4`

The videos should show the same choreography. Use full-body, well-lit footage,
similar camera angles and preferably one dancer for the first experiment.
For group videos, tracking is supported, but the current comparison prototype
selects the longest visible track from each video. It does not yet produce a
reliable independent leaderboard for every dancer.

## Run the application
From the project root with `.venv` activated:

```powershell
streamlit run app.py
```

Then upload the reference and performer videos in the browser.

## Project layout
```text
DanceIQ_Notebook_Project/
├── app.py
├── requirements.txt
├── README.md
├── danceiq/
│   ├── __init__.py
│   ├── pose_engine.py
│   ├── features.py
│   └── comparison.py
├── notebooks/
│   ├── 01_video_preprocessing.ipynb
│   ├── 02_pose_estimation.ipynb
│   ├── 03_multi_person_tracking.ipynb
│   ├── 04_joint_angle_analysis.ipynb
│   ├── 05_dtw_comparison.ipynb
│   ├── 06_accuracy_scoring.ipynb
│   └── 07_model_evaluation.ipynb
├── data/
│   ├── reference/
│   └── performer/
└── outputs/
```

## Dataset/model selection
- Pose estimation: pretrained YOLOv8n-Pose weights trained on COCO keypoints.
- Keypoint format: 17 COCO body landmarks.
- Tracking: ByteTrack configuration provided by Ultralytics.
- Dance sequence comparison: custom DTW over normalized keypoints.

Useful datasets for future academic benchmarking:
- COCO: https://cocodataset.org/
- PoseTrack: https://posetrack.net/
- AIST++: https://google.github.io/aistplusplus_dataset/
- FineDance: https://github.com/Jeff-sjtu/FineDance

These datasets are not a ready-made set of labelled pairs containing a "correct"
and "incorrect" dance attempt. The project uses pretrained pose estimation and
requires paired videos for choreography comparison. For a defensible research
evaluation, collect consented video pairs and compare the algorithm's scores
against ratings from human dance instructors.

## Limitations to report honestly
- Current multi-person pipeline tracks IDs but comparison uses the longest track.
- COCO keypoints do not model fingers, detailed foot articulation or facial expression.
- The score is a heuristic similarity metric, not a validated professional grade.
- The timing estimate is derived from sequence alignment, not music beat detection.
- Large differences in viewpoint, camera distance, occlusion or choreography can
  reduce score reliability.
