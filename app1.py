import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

st.set_page_config(
    page_title="ML Analysis Dashboard",layout="wide")
st.title("Machine Learning Analysis Dashboard")

model_path=r"C:/Users/User/Desktop/guvi project1/project6/dataset/car_insurance_data/final_pipeline_car.pkl"
st.write("model exists",os.path.exists(model_path))
#load model:
@st.cache_resource
def load_trained_model():
    if not os.path.exists(model_path):
        st.error(f"model file not found")
        return None
    model=tf.keras.models.load_model(model_path)
    return model

model = load_trained_model()

if model is None:
    st.error("model not loaded")
    st.stop()

st.sidebar.header("Navigation")
page=st.sidebar.radio("Go To",
                      ["EDA Overview","Model Prediction"])

#Upload dataset
st.sidebar.header("Upload data")
uploaded_file=st.sidebar.file_uploader("Upload CSV file",type=["csv"])

if uploaded_file is not None:
    data=pd.read_csv(uploaded_file)
else:
    st.warning("Please upload a CSV file to continue.")
    st.stop()

if page == "EDA Overview":
    st.header("Exploratory Data Analysis")
    st.subheader("Dataset Preview")
    st.dataframe(data.head())
    st.subheader("Dataset shape")
    st.write(f"Rows: {data.shape[0]} | Columns: {data.shape[1]}")
    st.subheader("Missing values")
    st.dataframe(data.isnull().sum())
    st.subheader("Numerical Feature Distribution")
    num_cols=data.select_dtypes(include=['int64','float64']).columns
    col1,col2=st.columns(2)
    with col1:
        selected_num=st.selectbox("Select numerical feature",num_cols)
    fig,ax=plt.subplots()
    sns.histplot(data[selected_num],kde=True,ax=ax)
    st.pyplot(fig)
    st.subheader("Correlation Heatmap")
    fig,ax=plt.subplots(figsize=(8,5))
    sns.heatmap(data[num_cols].corr(),annot=False,cmap="coolwarm",ax=ax)
    st.pyplot(fig)
# Page 2: Model prediction
elif page == "Model Prediction":
    st.header("Model Prediction")
    st.write("Upload data without the target column")
    X=data.copy()
    if st.button("Run Prediction"):
        predictions=model.predict(X)
        result_df=X.copy()
        result_df["Prediction"]=predictions
        st.subheader("Prediction Distribution")
        fig,ax=plt.subplots()
        sns.countplot(x=predictions,ax=ax)
        st.pyplot(fig)
        csv=result_df.to_csv(index=False)
        st.download_button(
            label="Download Predictions",
            data=csv,
            file_name="predictions.csv",
                    mime="text,csv"
                )
        
