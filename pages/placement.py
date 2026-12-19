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

if myFile is not None:
    with st.expander("Data Explorer"):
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
            
            st.write("Encoding Categorical Variables")
            
            city_encoder = LabelEncoder()
            gender_encoder = LabelEncoder()
            profession_encoder = LabelEncoder()
            df['city'] = city_encoder.fit_transform(df['city'])
            df['gender'] = gender_encoder.fit_transform(df['gender'])
            df['profession'] = profession_encoder.fit_transform(df['profession'])
            
            st.write("Encoded DataFrame:")
            st.write(df.head())

    with st.expander("Train-Test Split"):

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

        st.write("Enter the values for the features:")

        # Dropdown menus
        city = st.selectbox("Select City", city_encoder.classes_)
        gender = st.selectbox("Select Gender", gender_encoder.classes_)
        profession = st.selectbox("Select Profession", profession_encoder.classes_)

        # Number inputs
        age = st.number_input("Enter Age:", min_value=18, max_value=60) 
        cgpa = st.number_input("Enter CGPA:", min_value=0.0, max_value=10.0)

        if st.button("Predict"):

            # Convert selected values into encoded numbers
            city_encoded = city_encoder.transform([city])[0]
            gender_encoded = gender_encoder.transform([gender])[0]
            profession_encoded = profession_encoder.transform([profession])[0]

            new_data = pd.DataFrame({
                'city': [city_encoded],
                'gender': [gender_encoded],
                'profession': [profession_encoded],
                'age': [age],
                'cgpa': [cgpa]
            })

            # Select the best model based on accuracy
            models = {
                "Logistic Regression" : logistic_model,
                "Naive Bayes": nb_model,
                "K-Nearest Neighbors": knn_model,
                "Decision Tree": dt_model,
                "Random Forest": rf_model,
                "Support Vector Machine": svm_model
            }

            model_accuracies = {
                "Logistic Regression": accuracy_logistic,
                "Naive Bayes": accuracy_nb,
                "K-Nearest Neighbors": accuracy_knn,
                "Decision Tree": accuracy_dt,
                "Random Forest": accuracy_rf,
                "Support Vector Machine": accuracy_svm
            }

            best_model_name = max(model_accuracies, key=model_accuracies.get)
            best_model = models[best_model_name]

            # Make Prediction using best model
            prediction = best_model.predict(new_data)

            st.write("Best Model Selected:", best_model_name)
            st.write("Predicted Class:", prediction[0])   

            if prediction[0] == 1:
                st.success("Congratulations!!!! The Student is likely to get Placed")
            else:
                st.warning("The Student is likely to be Not Placed")
