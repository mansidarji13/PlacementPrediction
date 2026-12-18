import streamlit as st

st.set_page_config(
    page_title="Placement Prediction System",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Placement Prediction System")
st.subheader("Machine Learning Based Placement Analysis")
st.write(
    "Explore student data, prepare it for machine learning, compare classification "
    "algorithms, and predict placement outcomes for new student records."
)

st.divider()

st.markdown("### What can you do with this application?")
col1, col2 = st.columns(2)
with col1:
    st.markdown("#### 📁 Dataset Explorer")
    st.write("Upload a CSV file and inspect its records, columns, data types, and missing values.")
    st.markdown("#### 🧹 Data Preprocessing")
    st.write("Automatically handle missing values and encode categorical features.")
    st.markdown("#### 🤖 Model Training")
    st.write("Train and evaluate six classification algorithms on your dataset.")
with col2:
    st.markdown("#### 📊 Model Comparison")
    st.write("Compare model accuracy and weighted F1-score to identify the strongest model.")
    st.markdown("#### 🎯 Placement Prediction")
    st.write("Enter student details using understandable input fields and generate a prediction.")
    st.markdown("#### 📈 Evaluation")
    st.write("Review classification reports and confusion matrices for trained models.")

st.divider()
st.info(
    "To begin, open the **Placement Analysis** page from the sidebar and upload a CSV dataset. "
    "The dataset must contain age, cgpa, city, gender, profession, and placed columns."
)

st.caption("Developed by Mansi Darji | Machine Learning Project")
