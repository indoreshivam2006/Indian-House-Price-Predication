# 🏠 Indian House Price Predictor

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange.svg)

An interactive, AI-powered web application that predicts property prices in India based on various features such as location, property type, size, and amenities.

## ✨ Features

- **Real-time Price Prediction**: Instantly get estimated house prices (in Lakhs) by tweaking property details.
- **Dynamic Property Segmentation**: Classifies properties into Budget, Mid-Range, or Luxury segments based on the predicted price.
- **Model Insights**: View the top feature importances driving the house prices in real-time.
- **Performance Metrics**: Transparently displays model performance (MAE, RMSE, R², and Cross-Validation R²).

## 🛠️ Tech Stack

- **Frontend/UI**: [Streamlit](https://streamlit.io/)
- **Machine Learning**: Scikit-Learn (Random Forest Regressor)
- **Data Manipulation**: Pandas, NumPy
- **Data Visualization**: Matplotlib

## 🚀 Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/indoreshivam2006/Indian-House-Price-Predication.git
   cd Indian-House-Price-Predication
   ```

2. **Create a virtual environment (optional but recommended)**
   ```bash
   python -m venv .venv
   # On Windows
   .venv\Scripts\activate
   # On macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model (Generates necessary artifacts)**
   ```bash
   python train_model.py
   ```
   > Note: Ensure `India_house_prices.csv` is present in the root directory before running the training script.

5. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

## 📂 Project Structure

```
.
├── app.py                            # Streamlit web application
├── train_model.py                    # Script to train the ML model & save artifacts
├── Indian_House_Price_Prediction.ipynb # Jupyter Notebook for EDA and prototyping
├── India_house_prices.csv            # Dataset
├── requirements.txt                  # Python dependencies
├── model_artifacts/                  # Directory containing serialized model and encoders
└── README.md                         # Project documentation
```

## 👨‍💻 Author

**Shivam Indore** 
ML Course Project

---
*If you find this project helpful, please consider giving it a ⭐!*
