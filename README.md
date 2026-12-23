# Credit Card Fraud Detection Using Machine Learning

## Project Overview

This project uses Machine Learning to identify fraudulent credit card transactions. It includes model training, performance comparison, data visualization, and an interactive Streamlit application for fraud prediction.

## Project Objectives

- Identify fraudulent and legitimate transactions.
- Analyze imbalanced transaction data.
- Train and compare machine learning models.
- Evaluate model performance using classification metrics.
- Develop an interactive fraud detection application.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Git and GitHub

## Machine Learning Workflow

1. Data collection
2. Exploratory data analysis
3. Data preprocessing
4. Training and testing
5. Machine learning model evaluation
6. Model comparison
7. Model serialization
8. Streamlit application development

## Data Visualization and Model Evaluation

### Transaction Distribution

![Transaction Distribution](transaction_distribution.png)

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

### Random Forest Confusion Matrix

![Random Forest Confusion Matrix](random_forest_confusion_matrix.png)

### Model Performance Comparison

![Model Comparison](model_comparison.png)

## Streamlit Application

The interactive Streamlit application uses a trained machine learning model to predict whether a transaction is fraudulent or legitimate.

## Project Structure

```text
credit-card-fraud-detection/
├── app.py
├── main.py
├── fraud_detection_model.pkl
├── feature_names.pkl
├── confusion_matrix.png
├── random_forest_confusion_matrix.png
├── model_comparison.png
├── transaction_distribution.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/Karthik1212121/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Application

```bash
streamlit run app.py
```

## Dataset

The credit card transaction dataset is excluded from this repository.

To retrain the machine learning models, obtain the original dataset, place `creditcard.csv` in the project directory, and run:

```bash
python main.py
```

## Key Learnings

- Handling imbalanced classification problems.
- Understanding fraud detection using machine learning.
- Comparing classification model performance.
- Visualizing machine learning evaluation results.
- Saving and reusing trained models.
- Developing interactive applications using Streamlit.
- Managing projects using Git and GitHub.

## Future Improvements

- Hyperparameter optimization.
- Advanced fraud detection algorithms.
- Explainable AI integration.
- Real-time transaction monitoring.
- Cloud deployment.

## Disclaimer

This project is developed for educational and portfolio purposes and is not intended for production banking systems.

## Author

**Karthik Modepalli**

GitHub: https://github.com/Karthik1212121

## Live Demo

Try the deployed Credit Card Fraud Detection application:

[Launch Streamlit App](https://karthik-credit-card-fraud-detection.streamlit.app/)