
# 🧠 CNN for CIFAR-10 Classification

This project implements a Convolutional Neural Network (CNN) to classify images from the CIFAR-10 dataset using PyTorch. The CIFAR-10 dataset contains 60,000 32x32 color images across 10 classes (e.g., airplane, cat, dog, etc.).

This repository demonstrates a full deep learning pipeline including:
- Data loading and preprocessing
- Model training with GPU acceleration
- Performance evaluation
- Prediction visualization

---

## 🚀 Features

- **Custom CNN**: Built from scratch with convolutional, pooling, and fully connected layers for CIFAR-10.
- **GPU Acceleration**: Supports CUDA (e.g., GTX 1050 with CUDA 12.1).
- **Stable Training**: Uses `CrossEntropyLoss` for robust performance.
- **Visualization**: Generates a grid of test images with predicted vs. true labels.
- **Modular Code**: Clearly structured with comments and docstrings for maintainability.

---

## ✅ Requirements

Make sure the following dependencies are installed:

- Python ≥ 3.8
- [PyTorch](https://pytorch.org/) with CUDA support
- `torchvision`: For loading CIFAR-10
- `matplotlib`: For prediction visualization
- `numpy`: For numerical operations

---

## 🛠️ Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/CNN-for-CIFAR-10.git
   cd CNN-for-CIFAR-10
   ```

2. **Create a Conda Environment**:
   ```bash
   conda create -n DL-25 python=3.8
   conda activate DL-25
   ```

3. **Install Dependencies**:
   ```bash
   conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
   conda install matplotlib numpy
   ```

---

## ▶️ Usage

1. **Run the Script**:  
   The script (`train_cnn.py`) will automatically download the CIFAR-10 dataset, train the model (if not already trained), and generate predictions on test images.

   ```bash
   python train_cnn.py
   ```

2. **Output**:  
   The script will save a visualization of predictions as `cifar10_predictions.png` in the project directory.

   **Example output**:
   ```
   Using device: cuda
   Loading pre-trained model from cnn_model.pth
   Visualization saved to /home/khaled/Desktop/cnn_project/cifar10_predictions.png
   ```

   The visualization shows a grid of 10 test images with their **true and predicted labels**.

---

## 📊 Training Results

```
Training the model...
Epoch 1/10, Average Loss: 1.4400
Epoch 2/10, Average Loss: 1.0986
Epoch 3/10, Average Loss: 0.9378
Epoch 4/10, Average Loss: 0.8178
Epoch 5/10, Average Loss: 0.7108
Epoch 6/10, Average Loss: 0.6128
Epoch 7/10, Average Loss: 0.5202
Epoch 8/10, Average Loss: 0.4180
Epoch 9/10, Average Loss: 0.3242
Epoch 10/10, Average Loss: 0.2443
```

---

## 📌 Notes

- **Model Weights**: The `cnn_model.pth` file is not included in the repository to keep the size manageable. The script will train the model and save the weights if they don’t exist.
- **Performance**: The model’s accuracy depends on the number of epochs and hyperparameters. You can adjust `EPOCHS`, `LEARNING_RATE`, and `BATCH_SIZE` in the script to experiment with performance.
- **Visualization**: The pixelated appearance of CIFAR-10 images is due to their 32x32 resolution. The visualization uses `interpolation="none"` to preserve the raw pixel structure.

---

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## 📬 Contact

For questions or feedback, feel free to reach out:

- **Author**: Khaled Auf  
- **GitHub**: [Khaled-Auf](https://github.com/Khaled-Auf)  
- **Email**: khaleddmamdouh99@gmail.com

---

⭐ *If you find this project helpful, please give it a star on GitHub!*
