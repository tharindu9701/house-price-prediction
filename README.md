# 🏠 House Price Prediction App

A Machine Learning web application that predicts house prices based on various features such as area, number of bedrooms, bathrooms, and other amenities.

## 🚀 Features
- Predict house prices using trained ML model
- User-friendly web interface built with Streamlit
- Supports multiple house features (area, rooms, parking, etc.)
- Real-time prediction

## 🧠 Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn (KNN)
- Streamlit

## 📊 Machine Learning
- Model: K-Nearest Neighbors (KNN)
- Data preprocessing: Encoding + Feature Scaling
- Evaluation:
  - R² Score: ~0.58
  - Improved using StandardScaler

## 📁 Project Structure
Housing-price-predict/
│
├── data/
│   └── Housing.csv
│
├── model/
│   ├── house_model.pkl
│   ├── scaler.pkl
│   └── data_analysis.py
│
├── app/
│   └── app.py
│
└── README.md

## ▶️ How to Run

1. Clone the repository
2. Create virtual environment:

    python -m venv .venv
    source .venv/bin/activate

3. Install dependencies:
    pip install pandas numpy scikit-learn streamlit

4. Run the app:
    streamlit run app/app.py

## 💡 Future Improvements
- Add more advanced models (SVM, Linear Regression)
- Improve UI design
- Deploy online (Streamlit Cloud)

## 👨‍💻 Author
Tharindu Priyaneth
