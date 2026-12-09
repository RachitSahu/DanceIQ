# DanceIQ — AI-Powered Dance Pose Tracking & Choreography Comparison

DanceIQ is a computer-vision project that analyses two videos of the **same dance choreography** and estimates how closely a performer's movements match a reference performance. It detects human body keypoints, tracks dancers across video frames, aligns the two pose sequences, and reports an overall pose-similarity estimate with joint-level differences.

The project includes a **Streamlit web application** for interactive analysis and a set of **Jupyter notebooks** that explain the workflow step by step.

> **Project status:** Academic prototype. The similarity score is a heuristic pose-similarity estimate, not a certified dance grade or a validated measure of dance skill.

## Table of Contents

- [Features](#features)
- [How It Works](#how-it-works)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation on Windows](#installation-on-windows)
- [Run the Streamlit Application](#run-the-streamlit-application)
- [Run the Jupyter Notebooks](#run-the-jupyter-notebooks)
- [How to Get the Best Results](#how-to-get-the-best-results)
- [Model and Dataset Information](#model-and-dataset-information)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Troubleshooting](#troubleshooting)

## Features

- **Video input:** Upload a reference choreography video and a performer's attempt.
- **Human pose estimation:** Detects 17 body keypoints using a pretrained YOLOv8 Pose model.
- **Multi-person tracking:** Uses ByteTrack through Ultralytics to maintain person track IDs across processed frames.
- **Pose normalization:** Centers keypoints around the hip midpoint and scales them using torso length to reduce sensitivity to position and body size in the frame.
- **Joint-angle analysis:** Calculates selected shoulder, elbow, and knee angles.
- **Temporal alignment:** Uses Dynamic Time Warping (DTW) to align movements performed at different speeds.
- **Similarity estimate:** Produces an overall pose-similarity score from the aligned pose sequences.
- **Joint-level diagnostics:** Shows which body joints have the largest average pose differences.
- **Movement feedback:** Generates simple feedback for the joints with the largest differences.
- **Annotated video output:** Displays the reference and performer videos with detected pose annotations in the Streamlit interface.
- **Downloadable results:** Allows users to download annotated videos and a CSV analysis report.
- **Notebook workflow:** Provides separate notebooks for preprocessing, pose estimation, tracking, joint-angle analysis, DTW comparison, scoring, and evaluation.

## How It Works

The current pipeline follows these stages:

1. **Input videos:** The user supplies a reference video and a performer video showing the same choreography.
2. **Frame sampling:** The application processes every Nth frame. The sampling interval and maximum number of sampled frames can be adjusted.
3. **Pose detection:** The pretrained `yolov8n-pose.pt` model detects people and estimates 17 COCO body keypoints for each detected person.
4. **Person tracking:** ByteTrack associates detections across processed frames and assigns track IDs.
5. **Pose normalization:** Each pose is centered around the midpoint of the hips (or a fallback center when hips are unavailable) and scaled using the torso length when possible.
6. **Feature extraction:** Selected joint angles are calculated for shoulder, elbow, and knee movements. The comparison pipeline also evaluates normalized keypoint positions.
7. **Sequence alignment:** Dynamic Time Warping aligns the reference and performer pose sequences so that similar movements can be compared even when they occur at different speeds.
8. **Scoring and feedback:** The aligned pose distances are aggregated into a heuristic similarity score. The application also calculates joint-level differences and creates basic feedback.
9. **Results:** The Streamlit interface displays the score, annotated videos, joint-difference chart, feedback, and downloadable CSV report.

### Similarity score

The implementation converts the mean aligned pose distance into a score using:

`Similarity Score = 100 × exp(-0.72 × Mean Pose Distance)`

The result is clipped to the range 0–100 and displayed as a percentage. This is a project-specific heuristic; it should not be interpreted as an objectively validated dance-performance grade.

## Technology Stack

| Area | Technology | Purpose |
|---|---|---|
| Programming language | Python | Main project implementation |
| Pose estimation | Ultralytics YOLOv8n-Pose | Detects people and estimates body keypoints |
| Keypoint format | COCO 17 keypoints | Standard body landmark representation |
| Multi-person tracking | ByteTrack | Associates detected people across frames |
| Video processing | OpenCV | Reads, samples, annotates, and writes video frames |
| Numerical computation | NumPy | Pose normalization and distance calculations |
| Sequence alignment | Dynamic Time Warping (custom implementation) | Aligns pose sequences with different timing |
| Data handling | Pandas | Creates analysis tables and CSV reports |
| Visualisation | Plotly | Displays joint-level difference charts |
| Web interface | Streamlit | Uploads videos and displays analysis results |
| Experimentation | Jupyter Notebook / IPykernel | Step-by-step project workflow |

## Project Structure

```text
DanceIQ_Notebook_Project/
│
├── app.py                         # Streamlit application
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── run_windows.bat                # Windows setup and launch helper
│
├── danceiq/
│   ├── __init__.py
│   ├── pose_engine.py              # YOLO pose detection, tracking and annotation
│   ├── features.py                 # Joint-angle feature extraction
│   └── comparison.py               # DTW alignment, scoring and feedback
│
├── notebooks/
│   ├── 01_video_preprocessing.ipynb
│   ├── 02_pose_estimation.ipynb
│   ├── 03_multi_person_tracking.ipynb
│   ├── 04_joint_angle_analysis.ipynb
│   ├── 05_dtw_comparison.ipynb
│   ├── 06_accuracy_scoring.ipynb
│   └── 07_model_evaluation.ipynb
│
└── data/
    ├── README.md                  # Instructions for adding input videos
    ├── reference/                 # Add reference.mp4 here for notebooks
    └── performer/                 # Add performer.mp4 here for notebooks
```

Generated outputs and model weights may be created locally when the project runs. Input videos and downloaded model weights are not required to be committed to GitHub.

## Requirements

- Windows 10/11, macOS, or Linux (the commands below are for Windows PowerShell).
- Python **3.11 recommended**. Python 3.10 may also work. Newer Python versions can have compatibility differences with computer-vision and machine-learning packages.
- Internet connection on first model use so Ultralytics can download the pretrained YOLOv8 pose weights.
- A webcam is not required; the application works with uploaded video files.
- For practical performance, use a computer capable of running PyTorch/Ultralytics inference. A compatible GPU can improve processing speed, but is not mandatory for basic CPU inference.

## Installation on Windows

### 1. Clone the repository

Replace `<your-github-username>` with your GitHub username after uploading the project:

```powershell
git clone https://github.com/<your-github-username>/DanceIQ.git
cd DanceIQ
```

If you downloaded the repository as a ZIP instead, extract it and open the extracted project folder in VS Code.

### 2. Create a virtual environment

```powershell
py -3.11 -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation scripts, run this once for your current Windows user:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Confirm if prompted, then activate the environment again. Alternatively, for a temporary setting in the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements include Streamlit, Ultralytics, OpenCV, NumPy, Pandas, Plotly, Jupyter, and `imageio-ffmpeg`. The latter is used by the revised application to help convert annotated videos into a browser-friendly MP4 format. If the application file you are using calls `os.path` or `os.remove`, ensure it includes `import os` with its other imports at the top of `app.py`.

### 5. Register the Jupyter kernel (for notebook use)

```powershell
python -m ipykernel install --user --name danceiq --display-name "Python (DanceIQ)"
```

## Run the Streamlit Application

From the project root, with the virtual environment activated, run:

```powershell
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`, and may open it in your browser automatically.

### Using the application

1. Upload the **reference video** containing the target choreography.
2. Upload the **performer video** containing an attempt at the same choreography.
3. Adjust the analysis settings in the sidebar if needed:
   - **Process every Nth frame:** larger values reduce the number of frames processed and can make analysis faster.
   - **Detection confidence:** controls the minimum detection confidence used by the pose model.
   - **Maximum sampled frames per video:** limits the number of frames processed from each video.
4. Click **Analyse dance performance**.
5. Wait for pose extraction, tracking, sequence comparison, and video preparation to finish.
6. Review the pose-similarity estimate, annotated videos, joint-level difference chart, and movement feedback.
7. Download the annotated videos and CSV report if required.

The first run may take longer because the pretrained YOLOv8 pose weights need to be downloaded.

## Run the Jupyter Notebooks

Open the project folder in VS Code or Jupyter and select the kernel **Python (DanceIQ)**. Add your own videos to the following paths:

```text
data/reference/reference.mp4
data/performer/performer.mp4
```

Then run the notebooks in this order:

| Order | Notebook | Purpose |
|---:|---|---|
| 1 | `01_video_preprocessing.ipynb` | Read and prepare the input videos |
| 2 | `02_pose_estimation.ipynb` | Estimate body keypoints using YOLOv8 Pose |
| 3 | `03_multi_person_tracking.ipynb` | Track detected people across frames |
| 4 | `04_joint_angle_analysis.ipynb` | Calculate selected joint angles |
| 5 | `05_dtw_comparison.ipynb` | Align and compare pose sequences using DTW |
| 6 | `06_accuracy_scoring.ipynb` | Calculate the prototype similarity score and diagnostics |
| 7 | `07_model_evaluation.ipynb` | Review and evaluate the analysis outputs |

Run cells from top to bottom. If a notebook uses files from the `data/` directory, make sure the two videos are in the expected folders before running it.

## How to Get the Best Results

For a useful comparison:

- Both videos should show the **same choreography**, not just two different dance routines.
- Keep the dancer's full body visible, including feet and hands, as much as possible.
- Use clear, well-lit footage with minimal motion blur.
- Prefer similar camera angles, camera distances, and orientations for both videos.
- Avoid heavy occlusion, frequent cuts, and crowded scenes for the first experiment.
- Start with one dancer in each video. Although tracking supports multiple people, the current comparison selects the longest detected track from each video.
- Use reasonably short clips while testing. DTW uses a cost matrix, and very long pose sequences may exceed the configured memory/computation limit.

## Model and Dataset Information

### Pretrained model

DanceIQ uses the pretrained **Ultralytics YOLOv8n-Pose** model (`yolov8n-pose.pt`) and its COCO 17-keypoint body landmark format. Ultralytics downloads the model weights on first use when they are not already available locally.

**This version does not train a custom dance-recognition or dance-evaluation neural network.** It uses pretrained human pose estimation and tracking, then applies a custom pose normalization, sequence alignment, and comparison pipeline.

### Datasets

The application does not bundle a dance dataset. Users provide their own paired videos and should only use footage they have permission to analyse. The following public resources may be useful for future research or extensions:

- [COCO](https://cocodataset.org/) — general object and human keypoint dataset.
- [PoseTrack](https://posetrack.net/) — multi-person articulated human pose tracking.
- [AIST++](https://google.github.io/aistplusplus_dataset/) — 3D dance motion dataset.
- [FineDance](https://github.com/Jeff-sjtu/FineDance) — fine-grained dance dataset.

These datasets are not automatically used by the current application and do not provide a ready-made labelled set of correct/incorrect paired attempts for this prototype.

## Limitations and Future Improvements

### Current limitations

- The score is a heuristic based on normalized pose distances; it has not been validated as a professional dance grade.
- The multi-person pipeline tracks people, but the current comparison selects only the longest detected track from each video. It does not provide a reliable independent score or leaderboard for every dancer.
- COCO's 17 keypoints do not capture detailed finger articulation, facial expression, or fine foot movement.
- Similarity can be affected by camera viewpoint, distance, occlusion, lighting, frame sampling, and differences in how the videos are recorded.
- DTW aligns movement sequences by timing; the current implementation does not detect musical beats or evaluate rhythm against the audio track.
- Joint feedback is generated from pose differences and should be treated as guidance for review, not expert choreography coaching.

### Possible future work

- Add beat and rhythm alignment using audio analysis.
- Evaluate more detailed hand, finger, and foot landmarks.
- Support independent comparison and scoring for multiple dancers.
- Build a labelled evaluation dataset and compare scores with dance-instructor ratings.
- Add richer feedback on movement timing, transitions, and specific choreography segments.
- Benchmark the system across camera angles, dance styles, and performer experience levels.

## Troubleshooting

| Issue | What to try |
|---|---|
| `streamlit` is not recognized | Activate `.venv` and run `python -m pip install -r requirements.txt` again. Then try `python -m streamlit run app.py`. |
| PowerShell will not activate `.venv` | Use the execution-policy commands in [Installation on Windows](#installation-on-windows). |
| YOLO weights fail to download | Check your internet connection and run the application again. |
| No dancer detected | Use a clear, full-body video or lower the detection-confidence setting. |
| Video player shows a black screen or `0:00` | Ensure the revised app includes browser-compatible H.264 conversion and that `imageio-ffmpeg` is installed. Reinstall requirements with `pip install -r requirements.txt`. |
| `NameError: name 'os' is not defined` | Add `import os` at the top of `app.py`, save the file, and restart Streamlit. |
| DTW matrix is too large | Use shorter clips, increase the frame stride, or reduce the maximum sampled frames. |
| Notebook cannot find a video | Check the exact filenames and paths under `data/reference/` and `data/performer/`, and confirm the notebook's working directory. |

## Responsible Use

Use videos that you own or have permission to process. Obtain consent before analysing identifiable people, especially when sharing results publicly. Do not treat the prototype score as a definitive judgement of a person's dance ability.

## Acknowledgements

DanceIQ builds on the open-source computer-vision and data-science ecosystem, particularly Ultralytics, OpenCV, NumPy, Pandas, Plotly, and Streamlit. Please review the relevant project and model licences before redistribution or commercial use.

---

**DanceIQ — From pose detection to choreography comparison.**
