import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Churn Prediction", layout="centered")

st.title("📉 Customer Churn Prediction")

# Upload dataset
uploaded_file = st.file_uploader("Upload Customer Data CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.write(df.head())

    # Basic preprocessing
    df = df.dropna()

    # Convert categorical to numeric
    df = pd.get_dummies(df, drop_first=True)

    # Target column (must be named 'Churn')
    if 'Churn' not in df.columns:
        st.error("Dataset must contain 'Churn' column")
    else:
        X = df.drop('Churn', axis=1)
        y = df['Churn']

        # Train model
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        model = RandomForestClassifier()
        model.fit(X_train, y_train)

        accuracy = model.score(X_test, y_test)
        st.success(f"Model Accuracy: {accuracy:.2f}")

        st.subheader("🔮 Predict Customer Churn")

        input_data = {}

        for col in X.columns:
            val = st.number_input(f"{col}", value=0.0)
            input_data[col] = val

        input_df = pd.DataFrame([input_data])

        if st.button("Predict"):
            prediction = model.predict(input_df)[0]

            if prediction == 1:
                st.error("⚠️ Customer is likely to CHURN")
            else:
                st.success("✅ Customer will STAY")

else:
    st.info("Upload dataset to start")