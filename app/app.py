import streamlit as st
import pickle
import numpy as np

# Load the trained model and scaler
model = pickle.load(open("model/housemodel.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))

st.title("House Price Prediction")

st.write("Enter the details of the house : ")

area = st.number_input("Area (in sqft)", min_value=100.0, max_value=10000.0, step=10.0)
bedrooms = st.number_input("Number of Bedrooms : ", min_value=1)
bathrooms = st.number_input("Number of Bathrooms : ",min_value=1)
stories = st.number_input("Number of Stories : ", min_value=1)
parking = st.number_input("Parking Space : ", min_value=0)
mainroad = st.selectbox("Main Road : ", ["yes", "no"])
guestroom = st.selectbox("Guest Room : ", ["yes", "no"])
basement = st.selectbox("Basement : ", ["yes", "no"])
hotwaterheating = st.selectbox("Hot Water Heating : ", ["yes", "no"])
airconditioning = st.selectbox("Air Conditioning : ", ["yes", "no"])
prefarea = st.selectbox("Preferred Area : ", ["yes", "no"])
furnishingstatus = st.selectbox("Furnishing Status : ", ["furnished", "semi-furnished", "unfurnished"])
if st.button("Predict Price"):
    # Convert categorical inputs to numerical values
    mainroad = 1 if mainroad == "yes" else 0
    guestroom = 1 if guestroom == "yes" else 0
    basement = 1 if basement == "yes" else 0
    hotwaterheating = 1 if hotwaterheating == "yes" else 0
    airconditioning = 1 if airconditioning == "yes" else 0
    prefarea = 1 if prefarea == "yes" else 0
    furnishingstatus = {"furnished": 2, "semi-furnished": 1, "unfurnished": 0}[furnishingstatus]

    # Create a feature array for prediction
    features = np.array([[area, bedrooms, bathrooms, stories, parking, mainroad, guestroom,
                          basement, hotwaterheating, airconditioning, prefarea, furnishingstatus]])

    # Scale the features
    features_scaled = scaler.transform(features)

    # Predict the price
    predicted_price = model.predict(features_scaled)

    st.write(f"Estimated house : {predicted_price[0]:.2f}")