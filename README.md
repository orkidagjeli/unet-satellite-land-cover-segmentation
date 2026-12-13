# Satellite Image Land Cover Segmentation Using U-Net

## Overview

This project focuses on semantic segmentation of satellite imagery using a U-Net deep learning architecture to identify and classify different land cover types.

The objective is to develop a pixel-wise classification model capable of distinguishing between land cover categories such as water, land, vegetation, and other classes defined in the dataset.

A particular focus of this project is addressing **class imbalance**, a common challenge in satellite image segmentation where certain land cover categories are significantly more represented than others.

To investigate its impact on segmentation performance, two experimental approaches were implemented:

- **U-Net without class weights:** A baseline model trained using the original class distribution.
- **U-Net with class weights:** A model trained using weighted loss to address class imbalance and improve the learning of underrepresented classes.

The performance of both approaches was evaluated and compared to investigate the effect of class weighting on segmentation results.

## Objectives

- Implement a U-Net architecture for semantic segmentation of satellite imagery.
- Perform pixel-level classification of different land cover categories.
- Investigate the impact of class imbalance on segmentation performance.
- Implement class-weighted loss to address underrepresented classes.
- Compare model performance with and without class weights.
- Analyze segmentation predictions and identify differences between the two approaches.

## Methodology

### 1. Data Preparation
Satellite images and their corresponding segmentation masks were prepared for model training and evaluation.

### 2. U-Net Architecture
A U-Net convolutional neural network was implemented to perform semantic segmentation, learning spatial features from satellite images to generate pixel-level class predictions.

### 3. Handling Class Imbalance
Two training configurations were investigated:

- Standard loss function without class weights.
- Weighted loss function, assigning higher importance to underrepresented classes.

### 4. Model Evaluation
Both configurations were evaluated and compared using segmentation performance metrics and visual inspection of predicted segmentation masks.

## Experimental Comparison

| Experiment | Description |
|---|---|
| Model 1 | U-Net without class weights |
| Model 2 | U-Net with class weights |

The comparison aims to assess whether incorporating class weights improves the segmentation of minority land cover classes.

## Technologies Used

- Python
- Deep Learning
- Convolutional Neural Networks (CNNs)
- U-Net
- Semantic Segmentation
- Satellite Image Processing
- [PyTorch / TensorFlow]
- [NumPy, OpenCV, Matplotlib, etc.]


## Results

The project includes a comparison of U-Net segmentation performance with and without class weighting.

Results include:
- Predicted segmentation masks.
- Visual comparisons between ground-truth masks and model predictions.
- Evaluation metrics.
- Analysis of the effect of class weighting on minority classes.

## Author

Developed as part of my thesis research on deep learning-based semantic segmentation of satellite imagery.

