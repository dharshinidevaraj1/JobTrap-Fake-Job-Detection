# JobTrap – Deep Learning-Based Fake Job Advertisement Detection

<p align="center">

**An AI-powered application for identifying potentially fraudulent job advertisements using Natural Language Processing and a Bidirectional LSTM model.**

</p>

---

## 👥 Project Team

**Institution:** Sai University, Chennai  
**School:** School of Computing and Data Science  
**Course:** Deep Learning (CDS301)  
**Project Title:** JobTrap – Fake Job Advertisement Detection

| S. No. | Student Name |
|:---:|---|
| 1 | **Dharshini D** |
| 2 | **Alok K** |

---

## 🌐 Live Application

**Try JobTrap here:**

https://jobtrap-fake-job-detection.streamlit.app/

JobTrap is deployed using Streamlit Community Cloud. Users can enter job advertisement details and receive a model-generated fraud risk prediction.

---

## 📌 1. Project Overview

Online job platforms have made employment opportunities more accessible. However, fraudulent job advertisements have also become a growing concern.

Fake job postings may mislead job seekers through unrealistic salary promises, requests for upfront payments, misleading company information and suspicious recruitment practices.

**JobTrap** is a deep learning-based fake job advertisement detection application designed to analyse job posting information and identify patterns associated with potentially fraudulent advertisements.

The system uses Natural Language Processing (NLP) and a Bidirectional Long Short-Term Memory (BiLSTM) neural network to classify job advertisements.

The application provides:
- Job advertisement input through a web interface.
- Text preprocessing and model-based analysis.
- Estimated fraud probability.
- Risk classification.
- A warning when potentially fraudulent patterns are detected.

---

## 🎯 2. Project Objectives

The main objectives of JobTrap are:

1. To develop a deep learning-based system for fake job advertisement detection.
2. To apply NLP techniques to process job advertisement text.
3. To implement a Bidirectional LSTM model for binary classification.
4. To integrate the trained model into an interactive web application.
5. To deploy the application through a cloud hosting platform.
6. To demonstrate a complete input-to-prediction workflow.
7. To highlight the importance of responsible and informed online job searching.

---

## 🗂️ 3. Dataset Description

The project uses the **Employment Scam Aegean Dataset (EMSCAD)**, commonly distributed as the Fake Job Postings dataset.

Dataset source:

https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

Dataset characteristics:

| Attribute | Description |
|---|---|
| Total records | 17,880 |
| Legitimate advertisements | 17,014 |
| Fraudulent advertisements | 866 |
| Total columns | 18 |
| Target column | `fraudulent` |
| Classification type | Binary classification |

Target labels:

- `0` – Legitimate job advertisement
- `1` – Fraudulent job advertisement

The dataset contains information such as job title, company profile, description, requirements, benefits, employment type and other job-related attributes.

**Dataset note:** The dataset is used for academic experimentation. Its original licence and terms should be checked before redistribution or commercial reuse.

---

## 🧠 4. Deep Learning Methodology

JobTrap uses a **Bidirectional Long Short-Term Memory (BiLSTM)** architecture.

### Why BiLSTM?

A job advertisement contains sequential textual information. The meaning of a sentence can depend on both earlier and later words.

A BiLSTM processes text in both forward and backward directions, allowing the model to learn contextual relationships from both directions.

### Model Architecture

The model consists of:

1. **Embedding Layer** – Converts tokenised words into numerical vector representations.
2. **Bidirectional LSTM Layer** – Learns contextual information from both directions.
3. **Dropout Layer** – Helps reduce overfitting during training.
4. **Fully Connected Layer** – Produces the classification score.
5. **Sigmoid Activation** – Converts the output into a fraud score.

### Processing Workflow

Job Advertisement → Text Preprocessing → Tokenisation → Embedding → BiLSTM → Classification → Fraud Risk Prediction

---

## 📊 5. Model Evaluation

The model was evaluated using a stratified holdout test set.

### Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | 97.68% |
| Precision – Fraud Class | 72.28% |
| Recall – Fraud Class | 84.39% |
| F1-Score – Fraud Class | 77.87% |
| ROC-AUC | 0.9765 |
| PR-AUC | 0.8550 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 3,347 | 56 |
| Actual Fraud | 27 | 146 |

The model achieved a fraud recall of approximately 84.39%, indicating that it identified a substantial proportion of fraudulent advertisements in the holdout evaluation.

Because the dataset is imbalanced, precision, recall, F1-score and PR-AUC are important evaluation measures alongside accuracy.

---

## 💻 6. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning model development |
| BiLSTM | Text classification architecture |
| NLP | Text processing and analysis |
| Pandas | Dataset handling |
| NumPy | Numerical operations |
| Scikit-learn | Model evaluation and preprocessing utilities |
| Streamlit | Interactive web application |
| Git and GitHub | Version control and source code management |
| Streamlit Community Cloud | Application deployment |

---

## 🏗️ 7. System Architecture

The JobTrap application follows this workflow:

```text
        USER
          |
          v
   STREAMLIT FRONTEND
          |
          v
  JOB ADVERTISEMENT INPUT
          |
          v
    TEXT PREPROCESSING
          |
          v
    TOKENISATION
          |
          v
     EMBEDDING LAYER
          |
          v
    BIDIRECTIONAL LSTM
          |
          v
    CLASSIFICATION
          |
          v
    FRAUD PROBABILITY
          |
          v
    RISK CLASSIFICATION
          |
          v
      USER RESULTS
```

The Streamlit application connects user inputs to the preprocessing and trained model inference pipeline and displays the resulting prediction.

---

## 🚀 8. Application Features

- Interactive job advertisement analysis.
- Multiple job information input fields.
- NLP-based text processing.
- BiLSTM-based fraud classification.
- Estimated fraud probability display.
- Potential Risk and Lower Risk classification.
- Warning message for potentially fraudulent advertisements.
- Cloud-deployed application accessible through a public URL.

---

## 🧪 9. Live Application Testing

The deployed application was tested using representative job advertisements.

### Test Case 1 – Suspicious Job Advertisement

**Input characteristics:**
- Work-from-home data entry opportunity.
- Unrealistically high daily earnings.
- Upfront refundable registration fee.
- No experience required.
- Immediate selection claims.

**Observed result:**
- Estimated fraud probability: 99.9%
- Classification: Potential Risk

**Evaluation:** The prediction matched the expected suspicious classification.

### Test Case 2 – Legitimate-Looking Job Advertisement

A Junior Software Engineer advertisement containing professional responsibilities, technical requirements and a structured recruitment process was submitted.

**Observed result:**
- Classification: Lower Risk

**Evaluation:** The prediction matched the expected lower-risk classification.

These two illustrative tests demonstrate the deployed application's functional prediction workflow. They do not establish a general accuracy rate for all job advertisements.

---

## ⚙️ 10. Installation and Setup

### Prerequisites

- Python 3.10 or 3.11 recommended.
- Git.
- Visual Studio Code or another Python-compatible IDE.

### Step 1 – Clone the Repository

```bash
git clone https://github.com/dharshinidevaraj1/JobTrap-Fake-Job-Detection.git
```

### Step 2 – Navigate to the Project

```bash
cd JobTrap-Fake-Job-Detection
```

### Step 3 – Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 4 – Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5 – Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

**Note:** The trained model files must be present in the `artifacts/` directory for inference.

---

## 📁 11. Project Structure

```text
JobTrap-Fake-Job-Detection/
│
├── app.py
│
├── train.py
│
├── requirements.txt
│
├── README.md
│
├── ARCHITECTURE.md
│
├── BUSINESS_MODEL_CANVAS.md
│
├── REPORT_OUTLINE.md
│
├── artifacts/
│   ├── bilstm_jobtrap.pt
│   ├── vocabulary.json
│   ├── model_config.json
│   └── evaluation_metrics.json
│
├── jobtrap/
│   ├── __init__.py
│   ├── inference.py
│   ├── model.py
│   └── text.py
│
└── data/
    └── fake_job_postings.csv
```

The local dataset and virtual environment are excluded from the GitHub repository through `.gitignore`.

---

## 🔐 12. Privacy, Ethics and Limitations

JobTrap is an academic prototype and should be used as a decision-support tool rather than a definitive fraud verification service.

Important considerations:

- The model may produce false positives and false negatives.
- A low-risk prediction does not guarantee that a job advertisement is genuine.
- A potential-risk prediction does not independently prove fraud.
- Dataset imbalance may affect classification performance.
- Model performance may vary across countries, languages, industries and changing scam techniques.
- Job advertisement information should be handled responsibly.
- Users should independently verify employers and avoid paying recruitment or registration fees without proper verification.

Further work is needed to improve generalisation, fairness, calibration and robustness.

---

## 🔮 13. Future Enhancements

Possible future improvements include:

1. Integration with job portals for automated advertisement screening.
2. Improved model architectures such as transformer-based NLP models.
3. Multilingual job advertisement analysis.
4. Explainable AI to highlight suspicious textual patterns.
5. User accounts and prediction history.
6. Continuous model evaluation and retraining.
7. Enhanced fraud reporting and employer verification features.

---

## 📚 14. References

1. Employment Scam Aegean Dataset (EMSCAD), commonly distributed through Kaggle:  
   https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

2. PyTorch Documentation:  
   https://pytorch.org/docs/stable/index.html

3. Streamlit Documentation:  
   https://docs.streamlit.io/

4. Scikit-learn Documentation:  
   https://scikit-learn.org/stable/

5. Hochreiter, S., and Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.

---

## ❤️ 15. Acknowledgement

This project was developed as part of the Deep Learning (CDS301) course at Sai University, Chennai.

We would like to acknowledge the academic guidance and learning opportunities provided through the course, which supported the development of this deep learning-based application.

**Developed by:**

- Dharshini D
- Alok K

**Project:** JobTrap – Fake Job Advertisement Detection

**Course:** Deep Learning (CDS301)

**Institution:** Sai University, Chennai

---

<p align="center">

**JobTrap – Making Online Job Searching Safer Through Deep Learning.**

</p>
