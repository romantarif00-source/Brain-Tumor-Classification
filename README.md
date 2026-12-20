# Brain Tumor Classification (CS455L)

Educational project starter for classifying contrast-enhanced brain MRI images into:
- Glioma
- Meningioma
- Pituitary tumor

**This is a starter scaffold, not a completed submission.** Run the experiments, inspect the dataset, record your own measured results, write your own analysis, and make sure every team member understands and contributes to the code. Do not claim results that you have not measured.

## Team
- Roman Tarif — F2024CS041
- Ishmal Faisal — F2024CS002
- Hamna — F2024CS007
- Ahmed Bin Zain — F2024CS009

Update names, roles, and contributions if the actual team arrangement differs.

## Dataset
The theory proposal identifies the Cheng et al. Figshare brain-tumor MRI dataset (DOI: https://doi.org/10.6084/m9.figshare.1512427).
Read the dataset page and its licence/terms before use. The download script queries the Figshare API and downloads the article's attached files:
```bash
python download_dataset.py
```
The script stores source files under `data/raw/`. It does not silently invent or replace missing data.

## Environment
Python 3.10 or 3.11 is recommended. TensorFlow installation can differ by operating system/GPU.
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Google Colab is also suitable. Upload this repository or clone it in a Colab notebook.

## Workflow
1. Download dataset: `python download_dataset.py`
2. Inspect/convert MAT files: `python src/prepare_data.py`
3. Train one model: `python src/train.py --model cnn`
4. Repeat with `--model ann` and `--model mobilenetv2`
5. Evaluate: `python src/evaluate.py --model cnn`
6. Predict one unseen image: `python src/predict.py --image path/to/image.jpg --model-path models/cnn.keras`

The data preparation script groups by patient ID (`PID`) where present to reduce patient leakage. Verify this behaviour against the downloaded files and dataset documentation. If the files do not expose usable patient IDs, document the limitation and do not describe the split as patient-independent.

## Proposed experiment settings
- Image size: 224 x 224
- Split: 70% train, 15% validation, 15% test
- Batch size: 32
- Optimizer: Adam
- Loss: sparse categorical cross-entropy
- Random seed: 42
- Up to 20 epochs, with early stopping

These are starting settings, not results. Adjust and record any changes.

## Outputs
Training and evaluation outputs are saved under `models/` and `results/`. Do not commit large model files over GitHub's file-size limit; use a release or approved storage link if necessary. The course brief asks for a trained model of 50 MB or less, or a download link.

## Important limitations
This is an academic image-classification prototype, not a diagnostic tool. The dataset has limited categories and may not represent other hospitals, scanners, or patient populations. Never use its predictions for medical decisions.
