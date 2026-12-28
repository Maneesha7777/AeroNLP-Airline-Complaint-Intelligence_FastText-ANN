# AeroNLP – Airline Complaint Intelligence (FastText + ANN)

## 📌 Project Overview

AeroNLP is an NLP-based Airline Complaint Classification system developed using **FastText Word Embeddings and an Artificial Neural Network (ANN)**.

The project aims to automatically identify the category of an airline passenger complaint by analyzing the complaint text. It helps organize customer feedback into meaningful categories, making it easier to understand common airline service issues.

The application provides an interactive interface built using Streamlit, where users can enter complaints, view predicted categories, explore dashboard insights, and review previous predictions.

## 🌐 Live Application

< [🚀 Launch AeroNLP – Airline Complaint Intelligence](https://aeronlp-airline-complaint-intelligencefasttext-ann-ckzp3thdhwe.streamlit.app/) >

Explore the live application to:
- Classify airline passenger complaints.
- View predicted complaint categories and confidence scores.
- Explore the interactive dashboard.
- Review previous prediction history.


## 🎯 Project Objectives

- Develop an NLP-based system to classify airline passenger complaints.
- Convert textual complaints into numerical representations using FastText embeddings.
- Train an Artificial Neural Network for multi-class text classification.
- Evaluate the model's classification performance.
- Build an interactive Streamlit application for real-time complaint classification.
- Present complaint insights through an interactive dashboard.

## 🚀 Application Features

### 1. Dashboard
- Provides an overview of the airline complaint classification project.
- Displays visual insights related to complaint categories and predictions.

### 2. Complaint Classifier
- Allows users to enter airline passenger complaints.
- Processes the complaint text using the trained FastText model.
- Predicts the complaint category using the trained ANN model.
- Displays the predicted category and confidence score.

### 3. Prediction History
- Provides access to previous complaint predictions.
- Helps users review previously classified complaints.

### 4. About Project
- Explains the project overview and objectives.
- Provides information about the technologies and model development approach.

## 🖥️ Application Screenshots

### Dashboard

![Dashboard Page 1](Screenshots/Dashboard_page_1.png)

![Dashboard Page 2](Screenshots/Dashboard_page_2.png)

### Complaint Classifier

![Complaint Classifier Page 1](Screenshots/Complaint%20Classifier_page_1.png)

![Complaint Classifier Page 2](Screenshots/Complaint%20Classifier_page_2.png)

### Prediction History

![Prediction History Page 1](Screenshots/Prediction%20History_page_1.png)

![Prediction History Page 2](Screenshots/Prediction%20History_page_2.png)

### About Project

![About Project Page 1](Screenshots/About%20Project_page_1.png)

![About Project Page 2](Screenshots/About%20Project_page_2.png)

![About Project Page 3](Screenshots/About%20Project_page_3.png)

![About Project Page 4](Screenshots/About%20Project_page_4.png)

![About Project Page 5](Screenshots/About%20Project_page_5.png)

## 🛠️ Technologies Used

- **Programming Language:** Python
- **NLP:** Natural Language Processing
- **Word Embeddings:** FastText
- **Deep Learning:** Artificial Neural Network (ANN)
- **Libraries:** Gensim, TensorFlow, Keras, Scikit-learn, NumPy, Pandas
- **Data Visualization:** Matplotlib, Seaborn
- **Application Framework:** Streamlit
- **Development Environment:** Google Colab, VS Code
- **Version Control:** Git and GitHub
- **Git LFS:** For storing large model-related files

## 🧠 Model Development

The project follows an NLP and deep learning workflow.

### 1. Data Preprocessing
- Loaded and explored the airline passenger complaint dataset.
- Selected the complaint text and target category.
- Cleaned and preprocessed the textual data.
- Prepared the data for model training and evaluation.

### 2. FastText Word Embeddings

FastText is used to convert complaint text into numerical vectors.

Unlike traditional Word2Vec embeddings, FastText considers character-level subword information, which helps represent words using their internal character n-grams.

The generated sentence representations are used as input features for the ANN classifier.

### 3. Artificial Neural Network (ANN)

An Artificial Neural Network is trained using the FastText sentence vectors.

The ANN learns patterns from the numerical text representations and predicts the corresponding complaint category.

### 4. Model Evaluation

The trained model is evaluated using classification performance metrics such as:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 📂 Complaint Categories

The model classifies airline complaints into five categories:

1. Bad Flight
2. Cancelled Flight
3. Customer Service Issue
4. Late Flight
5. Lost Luggage

## 📁 Repository Structure

```text
AeroNLP-Airline-Complaint-Intelligence_FastText-ANN/
│
├── Screenshots/
│   ├── About Project_page_1.png
│   ├── About Project_page_2.png
│   ├── About Project_page_3.png
│   ├── About Project_page_4.png
│   ├── About Project_page_5.png
│   ├── Complaint Classifier_page_1.png
│   ├── Complaint Classifier_page_2.png
│   ├── Dashboard_page_1.png
│   ├── Dashboard_page_2.png
│   ├── Prediction History_page_1.png
│   └── Prediction History_page_2.png
│
├── airline_complaint_model_FastText/
│   ├── ann_model.keras
│   ├── fasttext.model
│   ├── fasttext.model.wv.vectors_ngrams.npy
│   ├── label_encoder.pkl
│   └── scaler.pkl
│
├── .gitattributes
├── Airline_Complaint_Classification(ft).ipynb
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Maneesha7777/AeroNLP-Airline-Complaint-Intelligence_FastText-ANN.git
```

### 2. Navigate to the Project Directory

```bash
cd AeroNLP-Airline-Complaint-Intelligence_FastText-ANN
```

### 3. Create a Virtual Environment

Python 3.11 is recommended for the current TensorFlow environment.

```bash
python -m venv venv311
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv311\Scripts\activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 💾 Saved Model Files

The trained model and supporting files are stored in the `airline_complaint_model_FastText` directory.

| File | Description |
|---|---|
| `ann_model.keras` | Trained Artificial Neural Network model |
| `fasttext.model` | Trained FastText word embedding model |
| `fasttext.model.wv.vectors_ngrams.npy` | FastText subword n-gram vectors |
| `label_encoder.pkl` | Encodes and decodes complaint category labels |
| `scaler.pkl` | Scaler used for input feature transformation |

**Note:** All model files are required for the application to work correctly. The `.npy` file is stored using Git Large File Storage (Git LFS).

## 🔮 Future Improvements

- Expand the complaint dataset to improve model generalization.
- Explore additional NLP techniques and embedding approaches.
- Improve classification performance for less frequent complaint categories.
- Add more detailed complaint analytics.
- Extend the application to support additional airline feedback categories.

## 👩‍💻 Author

**Maneesha Gourigari**

Final-Year Artificial Intelligence and Machine Learning Student

GitHub: [Maneesha7777](https://github.com/Maneesha7777)

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback!


