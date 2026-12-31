# TOS_HYBRID
Cardiac Resynchronisation Therapy: Predicting Mechanical Activation Timing Using Deep Learning

Project Overview

Cardiac Resynchronisation Therapy (CRT) is an established treatment for patients with heart failure and electrical dyssynchrony. However, approximately 30–40% of recipients do not respond adequately to treatment.

One promising approach to improving CRT outcomes is positioning the left ventricular (LV) pacing lead at the site of latest mechanical activation. Identifying this location requires strain imaging, which is not routinely acquired in many clinical settings.

This dissertation investigates whether Time to Onset of Circumferential Shortening (ToS) can be predicted from routinely available cine cardiac magnetic resonance (CMR) myocardial segmentation masks using deep learning.

The research explores a hybrid Vision Transformer (ViT) and Long Short-Term Memory (LSTM) architecture alongside several alternative machine learning and deep learning models.

Research Objectives

* Predict regional myocardial activation timing (ToS) from cine CMR myocardial masks.
* Develop a hybrid Vision Transformer–LSTM architecture for spatiotemporal cardiac motion analysis.
* Investigate alternative CNN-based, recurrent, and polar-coordinate architectures.
* Address data leakage and evaluation bias through subject-grouped cross-validation.
* Establish reliable population-baseline comparisons for patient-specific prediction.
* Assess whether routinely available binary myocardial masks contain sufficient information for generalisable ToS prediction.

Dataset and Data Audit

The dataset consisted of:

* 128 samples from 24 individual subjects.
* Short-axis cardiac MRI slices.
* Myocardial segmentation masks.
* A 126-sector activation-timing representation.

An audit identified two major methodological issues in the earlier pipeline:

1. Input scaling: Binary masks were divided by 255, compressing their values to approximately 0–0.0039.
2. Data leakage: Slices belonging to the same subject were distributed across training and testing sets, potentially inflating model performance.

The corrected pipeline introduced binary inputs, temporal resampling, subject-grouped evaluation and a polar regional-mechanics representation.

Methodology and Model Architectures

Seven predictive models were evaluated:

Model	Architecture
1	Hybrid Vision Transformer (ViT-LSTM)
2	ViT with Temporal Mean Pooling
3	CNN-LSTM
4	3D CNN
5	Polar-LSTM
6	Polar Temporal Convolutional Network (Polar-TCN)
7	Random Forest using Regional Timing Features

An ensemble of learned predictors was also evaluated.

Evaluation Strategy

* Subject-grouped 5-fold cross-validation.
* Out-of-fold predictions on unseen subjects.
* Subject-bootstrap confidence intervals.
* Subject-level paired Wilcoxon signed-rank tests.
* Comparison against constant population mean and median curve baselines.

This evaluation strategy was designed to measure generalisation to previously unseen patients rather than previously unseen slices from known patients.

Results

Model Performance

Model / Baseline	Out-of-fold MAE
CNN-LSTM	8.92 ms
Hybrid ViT-LSTM	8.94 ms
Population Mean Curve	9.28 ms
Population Median Curve	8.85 ms

The CNN-LSTM achieved the lowest MAE among the learned models, while the hybrid ViT-LSTM achieved 8.94 ms.

Key Findings

* Four of the eight learned predictors showed statistically significant MAE reductions compared with the population mean curve (p < 0.05).
* None demonstrated statistically significant superiority over the constant population median curve.
* Polar-TCN and image-based 3D CNN performed significantly worse than the median baseline.
* The observed improvements over the mean baseline largely reflected predictions shifting towards the population median rather than learning patient-specific activation patterns.
* No evaluated model demonstrated a clinically meaningful improvement over a constant population curve.

Main conclusion: Binary myocardial segmentation masks from this 24-subject dataset did not contain sufficient learnable, subject-generalisable information for reliable patient-specific ToS prediction.

Key Research Contributions

1. Identified data leakage and input-normalisation issues in the earlier experimental pipeline.
2. Developed a corrected, reproducible and leakage-aware evaluation framework.
3. Implemented and benchmarked seven machine learning and deep learning architectures.
4. Introduced a polar regional-mechanics representation for cardiac activation modelling.
5. Established population mean and median curves as essential baseline comparisons.
6. Demonstrated the limitations of binary cine myocardial masks for patient-specific activation timing prediction.

Future Research Directions

Potential improvements and extensions include:

* Expanding the dataset to larger, multi-subject cohorts.
* Incorporating image intensity information rather than relying exclusively on binary masks.
* Exploring DENSE-informed cardiac motion and strain representations.
* Investigating pre-trained cine MRI foundation models.
* Developing improved spatiotemporal representations of regional myocardial mechanics.
* Evaluating generalisation across institutions and imaging protocols.

Technologies and Techniques

* Python
* Deep Learning
* PyTorch
* Vision Transformers (ViT)
* Long Short-Term Memory (LSTM)
* Convolutional Neural Networks (CNN)
* Temporal Convolutional Networks (TCN)
* Random Forest
* Cardiac Magnetic Resonance Imaging (CMR)
* Medical Image Segmentation
* Regression and Statistical Analysis
* Grouped Cross-Validation
* Bootstrap Confidence Intervals
* Wilcoxon Signed-Rank Testing

Keywords

Cardiac Magnetic Resonance, Cardiac Resynchronisation Therapy, Late Mechanical Activation, Time to Onset of Circumferential Shortening, Vision Transformer, LSTM, Deep Learning, Medical Image Regression, Data Leakage, Subject-Grouped Cross-Validation.

Research Disclaimer

This repository represents academic dissertation research. The models and findings are experimental and are not intended for clinical diagnosis, treatment planning or direct medical decision-making.

Author

Sreekanth Manchala

MSc Data Science | Artificial Intelligence & Machine Learning | Medical Imaging Research

GitHub: [Add your GitHub profile URL]

⸻

Academic research project exploring the feasibility of patient-specific cardiac mechanical activation prediction using deep learning and routinely available cine CMR segmentation data.
