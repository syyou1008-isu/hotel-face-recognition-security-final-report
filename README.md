# Hotel Face-Recognition Workflow Security Simulation

This repository contains the runnable code and image datasets for the hotel face-recognition workflow security experiment.

## Included Files

- `hotel_workflow_security_simulation.py`: main experiment code.
- `images/`: image-demo inputs used by the workflow experiment.
  - `alice_enroll.png`
  - `alice_checkin.png`
  - `bob_checkin.png`
- `datasets/celeba_hq_selfpair/images/`: face images used for the self-pair dataset verifier.
- `smoke_dataset/`: tiny two-person image dataset for a quick verifier test.
- `requirements.txt`: Python dependencies for image and dataset-verifier modes.

Generated outputs are not committed. Running the commands below recreates the result folders.

## Setup

Run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The text-only workflow experiment uses only the Python standard library. The image demo can use `face_recognition` if installed, or the OpenCV fallback. The dataset-verifier mode requires `face_recognition`.

## Generate Results

### 1. Text-Only Workflow Results

```powershell
python hotel_workflow_security_simulation.py --text-only
```

This creates `results_final/` with:

- `attack_results.csv`
- `evaluation_metrics.csv`
- `final_evaluation_report.md`
- `attack_flow_diagram.mmd`
- `workflow_diagram.mmd`

### 2. Image-Based Workflow Results

```powershell
python hotel_workflow_security_simulation.py --image-demo --image-dir images
```

This uses the images in `images/` and creates `results_image/`.

### 3. Self-Pair Dataset Verifier Results

```powershell
python hotel_workflow_security_simulation.py `
  --train-dataset-verifier `
  --dataset-image-dir datasets\celeba_hq_selfpair\images `
  --dataset-output-dir results_dataset_selfpair `
  --max-identities 80 `
  --pair-count 80 `
  --self-pair-positives
```

This creates `results_dataset_selfpair/`.

### 4. Quick Smoke Dataset Verifier

```powershell
python hotel_workflow_security_simulation.py `
  --train-dataset-verifier `
  --dataset-image-dir smoke_dataset `
  --dataset-output-dir results_dataset_smoke `
  --max-identities 2 `
  --images-per-identity 2 `
  --pair-count 4
```

This creates `results_dataset_smoke/`.

## GitLab Upload

After creating an empty GitLab repository, run:

```powershell
git init
git lfs install
git lfs track "*.png" "*.jpg" "*.jpeg"
git add .
git commit -m "Add hotel workflow security simulation"
git branch -M main
git remote add origin <YOUR_GITLAB_REPOSITORY_URL>
git push -u origin main
```
