# 🎓 Placement Prediction System

## About the Project

The **Placement Prediction System** is a machine learning-based web application developed using Python and Streamlit.

The main purpose of this project is to analyze student data, train different machine learning classification algorithms, compare their performance, and predict whether a student is likely to get placed.

## Features

- **Dataset Upload:** Upload student data in CSV format.
- **Data Explorer:** View dataset records, dimensions, columns, data types, descriptive statistics and missing values.
- **Data Preprocessing:** Handle missing values and prepare categorical data for machine learning.
- **Model Training:** Train six different machine learning algorithms.
- **Model Evaluation:** Evaluate models using accuracy, classification reports and confusion matrices.
- **Model Comparison:** Compare model performance.
- **Placement Prediction:** Predict placement outcomes using student details.

## Machine Learning Algorithms

This project uses six classification algorithms:

1. Logistic Regression
2. Gaussian Naive Bayes
3. K-Nearest Neighbors (KNN)
4. Decision Tree Classifier
5. Random Forest Classifier
6. Support Vector Machine (SVM)

## Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- Machine Learning

## Dataset Requirements

Upload a CSV file containing the following columns:

| Column | Description |
|---|---|
| name | Student's name |
| age | Student's age |
| cgpa | Student's CGPA |
| city | Student's city |
| gender | Student's gender |
| profession | Student's profession |
| placed | Placement outcome (target variable) |

The `placed` column is the target variable used to train the classification models.

### Sample Dataset

A sample dataset is provided in the **`data`** folder of this repository.

If you want to test the application, follow these steps:

1. Open the `data` folder in the GitHub repository.
2. Click on `Student_placement_datasset.csv`.
3. Click the **Download raw file** button to download the dataset.
4. Open the Placement Analysis page in the application.
5. Upload the downloaded CSV file using the dataset uploader.

You can also upload your own CSV dataset, provided it contains all the required columns.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the Project Folder

```bash
cd PlacementPrediction
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python -m streamlit run home.py
```

The application will open in your web browser.

## Project Structure

```text
PlacementPrediction/
│
├── home.py
├── requirements.txt
├── README.md
│
├── data/
│   └── Student_placement_datasset.csv
│
└── pages/
    └── placement.py
```

## Developed By

**Mansi Darji**

Machine Learning Project