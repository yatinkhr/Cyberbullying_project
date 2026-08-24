# Cyberbullying Detection Using Python & Machine Learning
# 🛡️ Cyberbullying Detection System

An AI-powered content moderation system that automatically detects and classifies cyberbullying in social media text using Natural Language Processing (NLP) and Machine Learning.

![Cyberbullying Detection](https://img.shields.io/badge/Python-3.8%2B-blue)
![NLP](https://img.shields.io/badge/NLP-Text%20Classification-green)
![ML](https://img.shields.io/badge/ML-Supervised%20Learning-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Features](#-features)
- [Technologies Used](#-technologies-used)
- [System Architecture](#-system-architecture)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Performance](#-model-performance)
- [Project Structure](#-project-structure)
- [Screenshots](#-screenshots)
- [Future Enhancements](#-future-enhancements)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)

## 🎯 Problem Statement

With the rapid growth of social media platforms, cyberbullying has become a critical issue affecting millions of users worldwide. Traditional manual content moderation is:

- ❌ Time-consuming and inefficient
- ❌ Prone to human bias and inconsistency
- ❌ Unable to scale with the volume of user-generated content
- ❌ Reactive rather than proactive

This project addresses these challenges by building an **automated detection system** that can:
- ✅ Identify cyberbullying content in real-time
- ✅ Classify different types of bullying (hate speech, threats, harassment)
- ✅ Scale to handle large volumes of social media data
- ✅ Support platform safety and trust teams

## ✨ Features

- **Multi-class Classification**: Detects 6 categories of cyberbullying:
  - Not cyberbullying
  - Age-based bullying
  - Ethnicity-based bullying
  - Gender-based bullying
  - Religion-based bullying
  - Other cyberbullying types

- **NLP Pipeline**:
  - Text preprocessing (tokenization, stopword removal, lemmatization)
  - TF-IDF vectorization for feature extraction
  - URL and special character cleaning

- **Machine Learning Models**:
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Random Forest
  - Naive Bayes

- **Web Application**:
  - Real-time text analysis
  - User-friendly interface (Flask/Streamlit)
  - Instant prediction results

## 🛠️ Technologies Used

| Category | Tools & Libraries |
|----------|------------------|
| **Programming Language** | Python 3.8+ |
| **NLP Libraries** | NLTK, spaCy |
| **Machine Learning** | Scikit-learn, Pandas, NumPy |
| **Text Vectorization** | TF-IDF (TfidfVectorizer) |
| **Web Framework** | Flask / Streamlit |
| **Visualization** | Matplotlib, Seaborn |
| **Development** | Jupyter Notebook, Git, GitHub |

## 🏗️ System Architecture

```
┌─────────────────┐
│  User Input     │
│  (Text/Tweet)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Text Preprocessing │
│ - Tokenization      │
│ - Stopword Removal  │
│ - Lemmatization     │
│ - URL Cleaning      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ TF-IDF          │
│ Vectorization   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ ML Model        │
│ (SVM/RF/LR)     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Classification  │
│ Output          │
└─────────────────┘
```

## 📊 Dataset

The system is trained on a curated dataset from multiple sources:

- **Kaggle**: Cyberbullying classification dataset
- **Twitter**: Parsed tweets with bullying labels
- **Wikipedia Talk Pages**: Annotated comments
- **YouTube**: Comment sections

**Dataset Statistics**:
- Total samples: ~47,000+ labeled tweets
- Classes: 6 (multi-class classification)
- Target variable: `cyberbullying_type`
- Features: Text content (tweet/message)

**Sample Data**:
```
text: "You're so stupid, nobody likes you"
label: "gender"

text: "Great job on the presentation!"
label: "not_cyberbullying"
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git

### Step-by-Step Setup

1. **Clone the repository**:
```bash
git clone https://github.com/your-username/cyberbullying-detection.git
cd cyberbullying-detection
```

2. **Create virtual environment** (recommended):
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Download NLTK data**:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

## 💻 Usage

### 1. Run the Web Application

```bash
# Flask app
python app.py

# Or Streamlit app
streamlit run streamlit_app.py
```

Then open your browser and navigate to `http://127.0.0.1:5000` (Flask) or `http://localhost:8501` (Streamlit).

### 2. Use the API

```python
import requests

# Send text for prediction
response = requests.post('http://127.0.0.1:5000/predict', 
                        json={'text': 'Your message here'})
print(response.json())
```

### 3. Run the Model Directly

```python
from predict import predict_cyberbullying

text = "This is a test message"
result = predict_cyberbullying(text)
print(f"Prediction: {result['label']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## 📈 Model Performance

| Model | Accuracy | F1-Score | Precision | Recall |
|-------|----------|----------|-----------|--------|
| Logistic Regression | 84.2% | 0.83 | 0.85 | 0.82 |
| **SVM (Best)** | **85.1%** | **0.84** | **0.86** | **0.83** |
| Random Forest | 83.7% | 0.82 | 0.84 | 0.81 |
| Naive Bayes | 81.5% | 0.80 | 0.82 | 0.79 |

**Evaluation Metrics**:
- **Accuracy**: Overall correctness of predictions
- **F1-Score**: Balance between precision and recall
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)

## 📁 Project Structure

```
cyberbullying-detection/
│
├── data/
│   └── cyberbullying_tweets.csv      # Dataset
│
├── models/
│   ├── svm_model.pkl                 # Trained SVM model
│   ├── tfidf_vectorizer.pkl          # TF-IDF vectorizer
│   └── model_comparison.ipynb        # Model evaluation notebook
│
├── notebooks/
│   ├── data_exploration.ipynb        # EDA and visualization
│   ├── preprocessing.ipynb           # Text cleaning pipeline
│   └── model_training.ipynb          # Model training & evaluation
│
├── templates/
│   └── index.html                    # Web app frontend
│
├── static/
│   └── styles.css                    # Styling
│
├── app.py                            # Flask web application
├── predict.py                        # Prediction functions
├── preprocess.py                     # Text preprocessing utilities
├── requirements.txt                  # Dependencies
├── README.md                         # This file
└── .gitignore                        # Git ignore rules
```

## 📸 Screenshots

### Web Application Interface
![Web App](assets/web_app_screenshot.png)

### Model Performance Visualization
![Confusion Matrix](assets/confusion_matrix.png)

### Data Distribution
![Class Distribution](assets/class_distribution.png)

## 🔮 Future Enhancements

- [ ] **Deep Learning Models**: Implement LSTM, BERT, or Transformer-based models for improved accuracy
- [ ] **Multi-language Support**: Extend detection to Hinglish, Spanish, and other languages
- [ ] **Real-time API**: Deploy as a cloud-based REST API (AWS/GCP/Azure)
- [ ] **Browser Extension**: Chrome/Firefox extension for real-time content warnings
- [ ] **Explainability**: Add LIME/SHAP explanations for model predictions
- [ ] **Mobile App**: React Native or Flutter mobile application
- [ ] **Ensemble Methods**: Combine multiple models for better performance
- [ ] **Active Learning**: Continuously improve model with user feedback

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">



[⬆ Back to Top](#-cyberbullying-detection-system)

</div>
