# MSc Cybersecurity Thesis Research Log

**Student:** Prachiti Chetan Chitta

**Project Title:**
Detecting Non-Consensual Deepfakes Using a Hybrid CNN-Transformer Architecture

---

# Week 1 – Project Initialisation & Preprocessing

## Day 1

### Project Setup

Completed the initial project setup.

Tasks completed:

- Created project repository
- Configured Python virtual environment
- Organised directory structure
- Created preprocessing, training, evaluation and model modules
- Created research documentation folder
- Initialised Git repository

Status:
Completed.

---

## Dataset Acquisition

Prepared datasets required for the project.

Completed:

- Requested access to FaceForensics++
- Downloaded Celeb-DF v2 dataset
- Organised dataset inside the project structure

Current datasets:

- Celeb-DF v2 (available)
- FaceForensics++ (access pending)

Status:
Completed.

---

## Frame Extraction

Implemented automated frame extraction using OpenCV.

Method:

- Read input video
- Extract frames at 10 FPS
- Store extracted frames in organised folders

Initial Experiment

Video:
id0_id16_0000.mp4

Results

- Original FPS: 30
- Frames extracted: 157

After optimisation, the pipeline was expanded to process multiple videos automatically.

Current Results

Videos processed: 5

Total frames extracted:

- Video 1: 157
- Video 2: 109
- Video 3: 109
- Video 4: 177
- Video 5: 109

Overall frames extracted:

661

Status:
Completed.

---

## Face Detection

Implemented face detection using MTCNN.

Objectives

- Detect facial regions
- Crop faces
- Align faces
- Resize images to 299×299

Initial Results

Single Video

Frames processed:

157

Faces detected:

157

Detection rate:

100%

Pipeline Improvement

Modified the implementation to automatically process every extracted video folder.

Current Results

Total frames processed:

661

Faces detected:

661

Failed detections:

0

Overall detection rate:

100%

Status:
Completed.

---

## Visual Validation

Generated visual evidence of preprocessing.

Outputs produced

- Original extracted frame
- Detected face
- Cropped face sample

Saved inside

results/images/

Status:
Completed.

---

## Dataset Statistics

Generated preprocessing statistics.

Outputs

- CSV summary
- Bar chart
- Detection statistics

Metrics recorded

- Videos processed
- Frames extracted
- Faces detected
- Detection rate

Saved inside

results/statistics/

Status:
Completed.

---

## CNN Baseline

Implemented the first baseline deep learning model.

Architecture

- Pretrained CNN backbone
- Binary classifier
- Two output classes
  - Real
  - Fake

Model validation

Verified:

- Model construction
- Input dimensions
- Output dimensions

Status:
Baseline implementation completed.

---

# Current Progress

Completed

✅ Project setup

✅ Dataset acquisition

✅ Frame extraction pipeline

✅ Multi-video preprocessing

✅ Face detection

✅ Face alignment

✅ Visual validation

✅ Dataset statistics

✅ CNN baseline architecture

---

# Next Tasks

1. Build PyTorch Dataset class

2. Implement DataLoader

3. Prepare train / validation / test datasets

4. Train CNN baseline

5. Evaluate CNN performance

6. Implement Transformer branch

7. Develop hybrid CNN-Transformer architecture

8. Compare hybrid model against CNN baseline

9. Evaluate using:

- Accuracy
- Precision
- Recall
- F1-score
- AUC
- ROC Curve
- Confusion Matrix

10. Validate using FaceForensics++, Celeb-DF and DFDC datasets.

---

# Notes

The preprocessing pipeline has been fully automated and is capable of processing multiple videos sequentially. The generated face images are now ready for model training.

Current implementation establishes the complete preprocessing foundation required before deep learning model training begins.
## Baseline CNN Evaluation

Trained and evaluated the CNN baseline on a balanced Celeb-DF subset.

Dataset split:
- Train: 462 real, 462 fake
- Validation: 99 real, 99 fake
- Test: 100 real, 100 fake

Test results:
- Accuracy: 100%
- Precision: 100%
- Recall: 100%
- F1-score: 100%

Confusion matrix:
- Real correctly classified: 100
- Fake correctly classified: 100
- Misclassified samples: 0

Note:
These are early controlled-subset results. Further evaluation is required on a larger dataset and cross-dataset samples.