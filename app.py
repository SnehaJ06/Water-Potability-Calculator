import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("water_potability.csv")
df.fillna(df.mean(), inplace=True)

X = df.drop("Potability", axis=1)
y = df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("💧 AI-Based Multi-Use Water Safety Prediction System")

st.write("Enter Water Quality Parameters:")

pH = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0)
Hardness = st.number_input("Hardness", value=200.0)
Solids = st.number_input("Total Dissolved Solids", value=15000.0)
Chloramines = st.number_input("Chloramines", value=7.0)
Sulfate = st.number_input("Sulfate", value=300.0)
Conductivity = st.number_input("Conductivity", value=400.0)
Organic_carbon = st.number_input("Organic Carbon", value=15.0)
Trihalomethanes = st.number_input("Trihalomethanes", value=70.0)
Turbidity = st.number_input("Turbidity", value=4.0)

if st.button("Predict Water Safety"):

    sample = np.array([[pH, Hardness, Solids, Chloramines,
                        Sulfate, Conductivity, Organic_carbon,
                        Trihalomethanes, Turbidity]])

    prediction = model.predict(sample)
    probability = model.predict_proba(sample)

    prob = np.max(probability)

    # Multi-Usage Logic
    if prob > 0.65:
        usage = "✅ Safe for Drinking, Cooking, Bathing, Washing"
    elif prob > 0.55:
        usage = "⚠ Safe for Cooking, Bathing, Washing"
    elif prob > 0.45:
         usage = "⚠ Safe for Washing and Irrigation Only"
    else:
         usage = "❌ Not Safe for Any Use"

    st.subheader("🔍 Prediction Result")
    st.write("Potable (1=Safe, 0=Not Safe):", int(prediction[0]))
    st.write("Confidence Score:", round(prob, 2))
    st.write("Recommended Usage:", usage)

    # ----------------------------
    # SHAP Explanation
    # ----------------------------
    st.subheader("📊 Explanation (Feature Impact)")

    explainer = shap.Explainer(model, X_train)
    shap_values = explainer(sample)

    shap_values_class1 = shap_values[:, :, 1]

    fig = plt.figure()
    shap.plots.waterfall(shap_values_class1[0], show=False)
    st.pyplot(fig)
