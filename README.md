# ETC3123 — PCB Defect Detection (Object Recognition)

**Author:** Fan Yan Sheng (22070767)  
**Group:** 5 (Individual Submission)

## Overview
This repository contains the Google Colab notebook for classifying six Printed Circuit Board (PCB) defect types (`Missing_hole`, `Mouse_bite`, `Open_circuit`, `Short`, `Spur`, `Spurious_copper`) from padded defect patches extracted from `PCB_DATASET`.

The pipeline covers:
1. Reproducibility & environment setup (`SEED = 42`)
2. Dataset extraction, audit, and leakage-free `GroupShuffleSplit` patch cropping (`2,953` patches)
3. Baseline comparison: Traditional (`HOG + StandardScaler + LinearSVC`) vs. Deep Learning (`ResNet18`)
4. Validation-guided fine-tuning & lightweight edge variant (`MobileNetV3-Small`)
5. Held-out test evaluation, confusion matrix, and robustness stress testing

## Dataset Setup
1. Download `PCB_DATASET` (`pcb dataset.zip`) from Kaggle:
   https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset
2. Upload `pcb dataset.zip` to Google Drive at:
   `/content/drive/MyDrive/Ai application assignment/pcb dataset.zip`
   *(Alternatively, update `zip_path` in Phase 2 of the notebook to match your local/Drive path.)*
3. Phase 2 automatically extracts the archive to `/content/pcb_data`.

## Requirements & Hardware
- **Platform:** Google Colab (CUDA GPU recommended for Phases 3–5; CPU is used for the `HOG + LinearSVC` baseline)
- **Key Python libraries:** `torch`, `torchvision`, `scikit-learn`, `scikit-image`, `opencv-python`, `pillow`, `joblib`, `matplotlib`, `numpy`, `pandas`

## How to Run
1. Open the `.ipynb` notebook in Google Colab.
2. Select a GPU runtime (**Runtime → Change runtime type → T4 GPU**).
3. Run the cells sequentially from top to bottom:
   - **Phase 1:** Reproducibility (`SEED = 42`) & imports
   - **Phase 2:** Dataset extraction, audit, and leakage-free patch cropping/splitting
   - **Phase 3:** Traditional baseline (`HOG + LinearSVC`) and `ResNet18` baseline
   - **Phase 4:** Fine-tuning experiments (`Tune_1`–`Tune_4`) logged to `experiment_log.csv`
   - **Phase 5:** Held-out test evaluation, confusion matrix, and robustness stress test

## Generated Outputs
- `experiment_log.csv` — Full validation experiment log across all runs
- `robustness_results.csv` — Stress test results (lighting, glare, blur, rotation)
- `best_resnet18_tuned.pt` — Tuned `ResNet18` checkpoint (42.72 MB)
- `mobilenet_v3_small_variant.pt` — Lightweight `MobileNetV3-Small` checkpoint (5.95 MB)
- `test_confusion_matrix_resnet18.png` — Held-out test confusion matrix
