
# Cats vs Dogs Image Classification using Custom CNN

## Project Overview

This project implements a custom Convolutional Neural Network (CNN)
to classify images into two categories: Cats and Dogs.

The model is developed using TensorFlow and Keras.
It includes data cleaning, preprocessing, augmentation,
model training, evaluation, and real-world image prediction.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow

## Dataset

Microsoft Cats and Dogs Dataset

- Total Images: 24,976
- Valid Images: 24,972
- Classes: Cat and Dog
- Image Size: 180 × 180

## Model Architecture

Custom CNN architecture containing:

- Convolutional Layers
- Batch Normalization
- ReLU Activation
- Max Pooling
- Global Average Pooling
- Dropout
- Dense Layer
- Sigmoid Output Layer

## Data Preprocessing

- Invalid image removal
- RGB image conversion
- Image resizing
- Pixel normalization
- Data augmentation
- Train, Validation and Test splitting

## Model Performance

Test Accuracy: 85.63%

Test Dataset: 2,498 images

## Real Image Prediction

The trained model can classify new unseen images
as either Cat or Dog.

## Project Structure

```text
CNN-Cats-Dogs/
├── data/
├── notebooks/
├── src/
│   ├── data_cleaning.py
│   ├── data_split.py
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
├── outputs/
├── tests/
├── requirements.txt
└── README.md
```

## How to Run

1. Install project dependencies.
2. Prepare and clean the dataset.
3. Split the dataset.
4. Run preprocessing.
5. Train the CNN model.
6. Evaluate the model.
7. Predict new images.

## Author

AI/ML and Deep Learning Project
