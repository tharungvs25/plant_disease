# Plant Disease Detection

A deep learning-based application for detecting and classifying plant diseases from leaf images using Convolutional Neural Networks (CNN) and Transfer Learning with ResNet50.

## 🌿 Overview

This project uses computer vision and deep learning to identify various diseases affecting pepper, potato, and tomato plants. The system can classify 15 different disease categories with high accuracy, helping farmers and agricultural professionals detect plant diseases early.

## 📊 Dataset

### PlantVillage Dataset

The model is trained on the **PlantVillage dataset**, which contains images of healthy and diseased plant leaves.

**Dataset Structure:**
- **Total Classes**: 15
- **Image Format**: JPEG
- **Image Size**: Resized to 224×224 pixels for training

**Classes:**
1. Pepper__bell___Bacterial_spot
2. Pepper__bell___healthy
3. Potato___Early_blight
4. Potato___Late_blight
5. Potato___healthy
6. Tomato_Bacterial_spot
7. Tomato_Early_blight
8. Tomato_Late_blight
9. Tomato_Leaf_Mold
10. Tomato_Septoria_leaf_spot
11. Tomato_Spider_mites_Two_spotted_spider_mite
12. Tomato__Target_Spot
13. Tomato__Tomato_YellowLeaf__Curl_Virus
14. Tomato__Tomato_mosaic_virus
15. Tomato_healthy

**Dataset Download:**
- Source: [PlantVillage Dataset](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)
- Place the downloaded dataset in a folder named `PlantVillage/` in the project root
- The dataset folder is excluded from version control due to its large size

**Dataset Structure:**
```
PlantVillage/
├── Pepper__bell___Bacterial_spot/
├── Pepper__bell___healthy/
├── Potato___Early_blight/
├── Potato___Late_blight/
├── Potato___healthy/
├── Tomato_Bacterial_spot/
├── Tomato_Early_blight/
├── Tomato_Late_blight/
├── Tomato_Leaf_Mold/
├── Tomato_Septoria_leaf_spot/
├── Tomato_Spider_mites_Two_spotted_spider_mite/
├── Tomato__Target_Spot/
├── Tomato__Tomato_YellowLeaf__Curl_Virus/
├── Tomato__Tomato_mosaic_virus/
└── Tomato_healthy/
```

## 🏗️ Project Structure

```
plant-disease-detection/
├── index.ipynb                      # Basic CNN training notebook
├── plant.ipynb                      # Advanced ResNet50 training notebook
├── ui.ipynb                         # Gradio web interface
├── plant_disease_model.h5           # Trained Keras model (not in repo)
├── plant_disease_model.tflite       # TensorFlow Lite model
├── README.md                        # Project documentation
└── PlantVillage/                    # Dataset folder (not in repo)
```

## 🚀 Features

### Model Training
- **Basic CNN** (`index.ipynb`):
  - Custom 3-layer CNN architecture
  - Image augmentation with validation split
  - 10 training epochs
  - Model export to `.h5` and `.tflite` formats

- **Advanced Transfer Learning** (`plant.ipynb`):
  - ResNet50 pre-trained on ImageNet
  - Custom dense layers (512, 256 neurons) with dropout
  - Extensive data augmentation (rotation, shifts, zoom, flips)
  - Adam optimizer with learning rate 0.0001

### Web Interface
- **Gradio UI** (`ui.ipynb`):
  - User-friendly image upload interface
  - Real-time disease classification
  - Shareable public link option
  - Displays predicted disease class

## 📋 Requirements

```
tensorflow>=2.10.0
numpy>=1.21.0
pillow>=9.0.0
gradio>=3.0.0
matplotlib>=3.5.0
```

## 🔧 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/plant-disease-detection.git
   cd plant-disease-detection
   ```

2. **Install dependencies:**
   ```bash
   pip install tensorflow numpy pillow gradio matplotlib
   ```

3. **Download the PlantVillage dataset:**
   - Download from [Kaggle](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)
   - Extract the dataset to a folder named `PlantVillage/` in the project root

## 🎯 Usage

### Training the Model

**Option 1: Basic CNN (Quick Training)**
```bash
jupyter notebook index.ipynb
# Run all cells to train the basic CNN model
```

**Option 2: Transfer Learning (Better Accuracy)**
```bash
jupyter notebook plant.ipynb
# Run all cells to train the ResNet50 model
```

### Running the Web Interface

1. Open the UI notebook:
   ```bash
   jupyter notebook ui.ipynb
   ```

2. Run all cells to launch the Gradio interface

3. Upload a plant leaf image to get disease prediction

4. Optional: Use `share=True` to create a public link

## 🧪 Model Performance

### Model Architecture

**Basic CNN:**
- Conv2D (32 filters) → MaxPooling
- Conv2D (64 filters) → MaxPooling
- Conv2D (128 filters) → MaxPooling
- Dense (128 neurons)
- Output (15 classes, softmax)

**ResNet50 Transfer Learning:**
- ResNet50 base (pre-trained, frozen)
- Flatten layer
- Dense (512, ReLU) → Dropout (0.5)
- Dense (256, ReLU) → Dropout (0.3)
- Output (15 classes, softmax)

## 📱 Deployment

The model is exported in two formats:
- **`.h5`**: For web applications and Python environments
- **`.tflite`**: For mobile and edge device deployment

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

Created as part of a plant disease detection research project.

## 🙏 Acknowledgments

- PlantVillage Dataset for providing the training data
- TensorFlow and Keras teams for the deep learning framework
- Gradio team for the easy-to-use UI framework

## 📧 Contact

For questions or suggestions, please open an issue in the repository.
