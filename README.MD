🖊️ MNIST Digit Classifier (CNN with PyTorch)
📌 Project Overview

This project builds a Convolutional Neural Network (CNN) using PyTorch to classify handwritten digits (0–9) from the MNIST dataset.

The MNIST dataset contains 60,000 training images and 10,000 test images, each a 28×28 grayscale image of a digit.

📊 Dataset

MNIST: 70,000 grayscale images of digits (0–9), each 28×28 pixels.

Split: 60,000 training samples, 10,000 test samples.

PyTorch automatically downloads and caches it.

By the end, the model achieves ~98% accuracy in digit recognition. 🚀

Conv layers → detect edges & shapes.

Pooling → reduce image size (faster training).

FC layers → combine features → final classification.

CrossEntropyLoss → measures how far predictions are from truth.

Adam optimizer → updates weights efficiently.


pip install torch torchvision matplotlib