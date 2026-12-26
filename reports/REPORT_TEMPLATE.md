# 🧠 Brain Tumor Classification Using Deep Learning

**NASTP Institute of Information Technology**

![Project](https://img.shields.io/badge/Project-Brain%20Tumor%20Classification-purple)
![Course](https://img.shields.io/badge/Course-CS455L-pink)
![Semester](https://img.shields.io/badge/Semester-Fall%202026-blue)

## 📌 Project Information

| Field | Details |
|---|---|
| Institute | NASTP Institute of Information Technology |
| Course | Deep Learning Lab |
| Course Code | CS455L |
| Semester | Fall 2026 |
| Section | BSCS Fall 2024 |
| Resource Person | Lec. M. Haseeb |
| Group Size | 4 Students |

## 👥 Submitted By

| Student Name | Registration ID |
|---|---|
| Roman Tarif | F2024CS041 |
| Hamna Waheed | F2024CS007 |
| Ishmal Faisal | F2024CS002 |
| Ahmed Bin Zain | F2024CS009 |

---

## 🌟 Project Overview

Brain Tumor Classification Using Deep Learning is an academic machine-learning project that classifies brain MRI images into three categories:

1. Glioma
2. Meningioma
3. Pituitary Tumor

The project uses Python, TensorFlow/Keras, Convolutional Neural Networks (CNN), and MobileNetV2 to develop and evaluate deep-learning models.

A Streamlit web application provides an interface where users can upload an MRI image and view the model's predicted category.

**Note:** This project is an educational prototype and is not intended for clinical diagnosis or medical decision-making.

## 🎯 Project Objectives

- Prepare an MRI dataset for three-class classification.
- Implement and compare ANN, CNN, and MobileNetV2 architectures.
- Train and evaluate deep-learning models.
- Compare model accuracy and loss.
- Develop a Streamlit-based prediction interface.
- Document the experimental results and limitations.

## 📂 Dataset Information

**Dataset:** Brain Tumor MRI Dataset  
**Source:** Figshare  
**DOI:** https://doi.org/10.6084/m9.figshare.1512427

The dataset contains 3,064 MRI images.

| Tumor Class | Images | Percentage |
|---|---:|---:|
| Meningioma | 708 | 23.1% |
| Glioma | 1,426 | 46.5% |
| Pituitary Tumor | 930 | 30.4% |
| **Total** | **3,064** | **100%** |

### Dataset Split

| Partition | Images | Patients |
|---|---:|---:|
| Training | 1,829 | 140 |
| Validation | 590 | 46 |
| Testing | 645 | 47 |
| **Total** | **3,064** | **233** |

A patient-wise split was recorded to reduce data leakage between training, validation, and testing partitions.

## ⚙️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PIL (Pillow)
- Streamlit
- Google Colab
- Git and GitHub

## 🧠 Models Implemented

### 1. Artificial Neural Network (ANN)
A baseline neural network used for comparison with more advanced image-classification architectures.

### 2. Convolutional Neural Network (CNN)
Uses convolutional and pooling layers to extract spatial features such as edges, textures, and patterns from MRI images.

### 3. MobileNetV2
A lightweight deep-learning architecture using transfer learning to reuse pretrained visual features and adapt them to the three tumor categories.

## 📊 Experimental Results

The following results are the team's recorded experimental outcomes.

| Model | Test Accuracy | Test Loss |
|---|---:|---:|
| ANN | 71.16% | 0.6349 |
| CNN | 81.09% | 0.4356 |
| MobileNetV2 | **87.75%** | **0.3114** |

### Results Analysis

MobileNetV2 achieved the highest recorded test accuracy of 87.75% and the lowest test loss of 0.3114.

Based on the recorded experiment results, MobileNetV2 was selected as the candidate model for the Streamlit prediction application.

## 🌐 Live Web Application

**Try the project here:**

https://brain-tumor-classification-cqbpm7qdt89ynhkqkdyuwn.streamlit.app

### Application Features

- Upload brain MRI images.
- Process images for model inference.
- Predict one of three tumor categories.
- Display the predicted result through a web interface.
- Custom white, pink, and purple user interface.

## 📁 Repository Structure

```text
Brain-Tumor-Classification/
│
├── app.py
├── requirements.txt
├── README.md
├── GIT_LINK.txt
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── mobilenetv2_final.keras
│
├── notebooks/
│   └── Brain_Tumor_Classification.ipynb
│
├── reports/
│   └── REPORT_TEMPLATE.md
│
├── results/
│
└── src/
    ├── data_preprocessing.py
    ├── train_ann.py
    ├── train_cnn.py
    ├── train_mobilenetv2.py
    ├── evaluate.py
    └── predict.py
```

*The structure above represents the intended project organization; filenames should match the actual repository contents.*

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/romantarif00-source/Brain-Tumor-Classification.git
```

### Step 2: Open Project Directory

```bash
cd Brain-Tumor-Classification
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔬 Methodology

The project follows these stages:

1. Dataset acquisition.
2. Data inspection and preprocessing.
3. Image resizing and normalization.
4. Patient-wise dataset partitioning.
5. ANN, CNN, and MobileNetV2 model development.
6. Model training and validation.
7. Performance evaluation.
8. Selection of the candidate model.
9. Streamlit application development.
10. Image upload and prediction.

## ⚠️ Limitations

- The model supports only three tumor categories.
- Predictions may not generalize to external MRI datasets.
- Accuracy alone does not establish clinical reliability.
- The application does not perform tumor segmentation or localization.
- The system is not a replacement for professional medical diagnosis.

## 🔮 Future Improvements

- Add confusion matrices and class-wise precision, recall, and F1-scores.
- Include training and validation accuracy/loss curves.
- Perform error analysis on at least five incorrectly classified images.
- Implement Grad-CAM for model explainability.
- Evaluate performance on independent MRI datasets.
- Improve model validation and deployment reliability.

## 🏁 Conclusion

This project demonstrates the practical implementation of deep learning for brain MRI image classification.

Three models, ANN, CNN, and MobileNetV2, were compared. MobileNetV2 achieved the best recorded performance, with 87.75% test accuracy.

The project also demonstrates the integration of a trained deep-learning model into a Streamlit web application for interactive image classification.

The system is intended strictly for academic and educational purposes.

## 👨‍💻 Team Contributions

| Member | Contribution |
|---|---|
| Roman Tarif | Team coordination, repository integration, model workflow, and report compilation |
| Hamna Waheed | Dataset review, preprocessing checks, and experiment documentation |
| Ishmal Faisal | Model comparison, evaluation review, and result interpretation |
| Ahmed Bin Zain | Streamlit interface testing, demonstration preparation, and documentation review |

*Contributions should be verified by all team members before final submission.*

## 📚 References

1. Cheng, J. et al. Brain Tumor MRI Dataset, Figshare. https://doi.org/10.6084/m9.figshare.1512427
2. Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR.
3. TensorFlow Documentation: https://www.tensorflow.org/
4. Streamlit Documentation: https://docs.streamlit.io/
5. GitHub Repository: https://github.com/romantarif00-source/Brain-Tumor-Classification

---

**Course:** CS455L – Deep Learning Lab  
**Institute:** NASTP Institute of Information Technology  
**Semester:** Fall 2026

*Submitted for Academic Evaluation – 2026*
