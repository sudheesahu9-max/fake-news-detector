# Fake News Detector

A machine-learning-based web application that classifies news content as **Real News** or **Fake News**. The project uses Natural Language Processing (NLP) and multiple machine-learning models to analyze news text and make predictions.

## Project Overview

The Fake News Detector was developed as a collaborative project by **Sudhee Sahu and Shruti Khare**.

Our objective was to build a system that can analyze the text of a news article and predict whether it is real or fake.

Instead of relying on just one algorithm, we experimented with four different machine-learning approaches, trained and evaluated the models, and compared their performance before selecting the final model for the web application.

## Machine Learning Approach

We experimented with and trained four different machine-learning models:

1. **Logistic Regression**
2. **Multinomial Naive Bayes**
3. **Random Forest Classifier**
4. **Support Vector Machine (SVM)**

We used TF-IDF (Term Frequency–Inverse Document Frequency) to convert textual news content into numerical features that machine-learning algorithms can process.

After training and evaluating the models, we compared their performance. Although SVM achieved a higher accuracy in our evaluation, we selected **Logistic Regression** as the final model for our Flask application because it offers faster prediction and is more suitable for our application's response-time requirements.

This decision reflects a trade-off between predictive performance and computational efficiency.

The three selected models (Logistic Regression, Naive Bayes, and Random Forest) and their corresponding TF-IDF vectorizers are saved using Joblib. SVM was also trained and evaluated during experimentation.

## Technologies Used

- Python
- Flask
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Pandas
- NumPy
- Joblib
- HTML and CSS
- BeautifulSoup
- Requests

## Project Structure

```text
Fake-News-Detector/
│
├── app.py
├── model1.pkl
├── vectorizer1.pkl
├── model2.pkl
├── vectorizer2.pkl
├── model3.pkl
├── vectorizer3.pkl
├── model_training.ipynb
├── requirements.txt
├── Procfile
├── .gitignore
│
└── templates/
    └── index.html
```

## Features

- Predicts whether news content is real or fake.
- Displays prediction confidence.
- Supports news text input.
- Includes URL-based news text extraction.
- Uses a trained Logistic Regression model for final predictions.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Fake-News-Detector
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Flask application

```bash
python app.py
```

### 4. Open the application

Visit:

```text
http://127.0.0.1:5000/
```

## Model Files

The project includes three saved models and their corresponding vectorizers:

| Model | Model file | Vectorizer file |
|---|---|---|
| Logistic Regression | model1.pkl | vectorizer1.pkl |
| Naive Bayes | model2.pkl | vectorizer2.pkl |
| Random Forest | model3.pkl | vectorizer3.pkl |
| SVM | Evaluated in notebook | Not saved as a separate artifact |

The Flask application currently uses Logistic Regression as its final prediction model.

## Dataset

The dataset used for training contains news content and labels indicating whether the news is real or fake.

The dataset file is not included in this repository. Please refer to the original dataset source and its licensing terms before obtaining or redistributing it.

## Limitations

- Predictions depend on the quality and coverage of the training dataset.
- The model may not correctly classify every news article.
- Prediction confidence is a model score, not a guarantee that a news article is true or false.
- This application is an educational machine-learning project and should not be treated as an authoritative fact-checking system.

## Contributors

- **Sudhee Sahu**
GitHub: [@sudheesahu9-max](https://github.com/sudheesahu9-max)

- **Shruti Khare**
GitHub: [@shruti-khare2007](https://github.com/shruti-khare2007)

Developed collaboratively as a machine-learning project.