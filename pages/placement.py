# Import Streamlit and Pandas libraries
import streamlit as st
import pandas as pd

# Import Sklearn libraries for model training and evaluation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Import Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Import Metrics
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load The dataset

with st.expander("Load Dataset"):
    myFile = st.file_uploader("Upload the csv File", type=["csv"])

with st.expander("Data Explorer"):
    if myFile is not None:
        # Load the dataset
        df = pd.read_csv(myFile)

        # Display first 5 records
        st.write("First 5 Records")
        st.write(df.head(5))

        # Display last 5 records
        st.write("Last 5 Records")
        st.write(df.tail(5))

        # Display dataset dimensions
        st.write("Dataset Dimensions")
        st.write(df.shape)

        # Display column names
        st.write("Columns Names")
        st.write(df.columns.tolist())

        # Display data types
        st.write("Data Types")
        st.write(df.dtypes)

        # Display descriptive statistics
        st.write("Descriptive Statistics")
        st.write(df.describe())

        # Display missing values
        st.write("Missing Values")
        st.write(df.isnull().sum())

        # Display number of unique classes
        st.write("Number of Unique Classes")
        st.write(df.nunique())

with st.expander("Handle Missing Values"):
    if myFile is not None:
        st.write("Dropping the 'name' column as it is not useful for model training.")
        df.drop(['name'], axis=1, inplace=True)
        st.write(df.head())
        st.write(df.shape)
        st.write("Filling Empty Values with Median and Mode")
        df['age'] = df['age'].fillna(df['age'].median())
        df['cgpa'] = df['cgpa'].fillna(df['cgpa'].median())
        df['city'] = df['city'].fillna(df['city'].mode()[0])
        df['gender'] = df['gender'].fillna(df['gender'].mode()[0])
        df['profession'] = df['profession'].fillna(df['profession'].mode()[0])
        st.write("Missing Values after filling:")
        st.write(df.isnull().sum())

with st.expander("Feature Engineering"):
    if myFile is not None:
        st.write("Encoding Categorical Variables")
        label_encoder = LabelEncoder()
        df['city'] = label_encoder.fit_transform(df['city'])
        df['gender'] = label_encoder.fit_transform(df['gender'])
        df['profession'] = label_encoder.fit_transform(df['profession'])
        st.write("Encoded DataFrame:")
        st.write(df.head())

with st.expander("Train-Test Split"):
    if myFile is not None:
        st.write("Splitting the dataset into training and testing sets")
        X = df.drop('placed', axis='columns')
        y = df['placed']
        test_size = st.slider("Select Test Size", 0.1, 0.4, 0.2, 0.05)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        st.write("X_train:", X_train.shape)
        st.write("X_test:", X_test.shape)

        # Apply Standard Scaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

with st.expander("Model 1 : Logistic Regression"):
    if myFile is not None:
        st.write("Training Logistic Regression Model")
        logistic_model = LogisticRegression(max_iter=1000)
        logistic_model.fit(X_train_scaled, y_train)
        st.write("Logistic Regression Model Trained Successfully")

        y_pred_logistic = logistic_model.predict(X_test_scaled)

        st.write("Classification Report for Logistic Regression:")
        st.write(classification_report(y_test, y_pred_logistic))
        st.write("Confusion Matrix for Logistic Regression:")
        st.write(confusion_matrix(y_test, y_pred_logistic))
        st.write("Accuracy Score for Logistic Regression:")
        accuracy_logistic = accuracy_score(y_test, y_pred_logistic)
        st.write(accuracy_logistic)

with st.expander("Model 2 : Naive Bayes"):
    if myFile is not None:
        st.write("Training Naive Bayes Model")
        nb_model = GaussianNB()
        nb_model.fit(X_train_scaled, y_train)
        st.write("Naive Bayes Model Trained Successfully")

        y_pred_nb = nb_model.predict(X_test_scaled)

        st.write("Classification Report for Naive Bayes:")
        st.write(classification_report(y_test, y_pred_nb))
        st.write("Confusion Matrix for Naive Bayes:")
        st.write(confusion_matrix(y_test, y_pred_nb))
        st.write("Accuracy Score for Naive Bayes:")
        accuracy_nb = accuracy_score(y_test, y_pred_nb)
        st.write(accuracy_nb)

with st.expander("Model 3 : K-Nearest Neighbors"):
    if myFile is not None:
        st.write("Training K-Nearest Neighbors Model")
        k = st.slider("Select number of neighbors (k)", 1, 20, 5)
        knn_model = KNeighborsClassifier(n_neighbors=k)
        knn_model.fit(X_train_scaled, y_train)
        st.write("K-Nearest Neighbors Model Trained Successfully")

        y_pred_knn = knn_model.predict(X_test_scaled)

        st.write("Classification Report for K-Nearest Neighbors:")
        st.write(classification_report(y_test, y_pred_knn))
        st.write("Confusion Matrix for K-Nearest Neighbors:")
        st.write(confusion_matrix(y_test, y_pred_knn))
        st.write("Accuracy Score for K-Nearest Neighbors:")
        accuracy_knn = accuracy_score(y_test, y_pred_knn)
        st.write(accuracy_knn)

with st.expander("Model 4 : Decision Tree"):
    if myFile is not None:
        st.write("Training Decision Tree Model")
        dt_model = DecisionTreeClassifier(random_state=42)
        dt_model.fit(X_train, y_train)
        st.write("Decision Tree Model Trained Successfully")

        y_pred_dt = dt_model.predict(X_test)

        st.write("Classification Report for Decision Tree:")
        st.write(classification_report(y_test, y_pred_dt))
        st.write("Confusion Matrix for Decision Tree:")
        st.write(confusion_matrix(y_test, y_pred_dt))
        st.write("Accuracy Score for Decision Tree:")
        accuracy_dt = accuracy_score(y_test, y_pred_dt)
        st.write(accuracy_dt)

with st.expander("Model 5 : Random Forest"):
    if myFile is not None:
        st.write("Training Random Forest Model")
        rf_model = RandomForestClassifier(random_state=42)
        rf_model.fit(X_train, y_train)
        st.write("Random Forest Model Trained Successfully")

        y_pred_rf = rf_model.predict(X_test)

        st.write("Classification Report for Random Forest:")
        st.write(classification_report(y_test, y_pred_rf))
        st.write("Confusion Matrix for Random Forest:")
        st.write(confusion_matrix(y_test, y_pred_rf))
        st.write("Accuracy Score for Random Forest:")
        accuracy_rf = accuracy_score(y_test, y_pred_rf)
        st.write(accuracy_rf)

with st.expander("Model 6 : Support Vector Machine"):
    if myFile is not None:
        st.write("Training Support Vector Machine Model")
        svm_model = SVC(random_state=42)
        svm_model.fit(X_train_scaled, y_train)
        st.write("Support Vector Machine Model Trained Successfully")

        y_pred_svm = svm_model.predict(X_test_scaled)

        st.write("Classification Report for Support Vector Machine:")
        st.write(classification_report(y_test, y_pred_svm))
        st.write("Confusion Matrix for Support Vector Machine:")
        st.write(confusion_matrix(y_test, y_pred_svm))
        st.write("Accuracy Score for Support Vector Machine:")
        accuracy_svm = accuracy_score(y_test, y_pred_svm)
        st.write(accuracy_svm)

with st.expander("New Data Prediction using the best model"):
    if myFile is not None:
       st.write("Enter the values for the features:")
       city = st.number_input("Enter the values for 'city' feature:")
       gender = st.number_input("Enter the values for 'gender' feature:")
       profession = st.number_input("Enter the values for 'profession' feature:")
       age = st.number_input("Enter the values for 'age' feature:") 
       cgpa = st.number_input("Enter the values for 'cgpa' feature:")

    if st.button("Predict"):
        new_data = pd.DataFrame({
            'city': [city],
            'gender': [gender],
            'profession': [profession],
            'age': [age],
            'cgpa': [cgpa]
        })
        prediction = rf_model.predict(new_data)
        st.write("Predicted Class:", prediction[0])    