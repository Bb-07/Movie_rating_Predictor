import streamlit as st
import joblib
import numpy as np

st.title("🎬 Movie Rating Predictor")

model = joblib.load("movie_rating_model.pkl")

st.sidebar.header("Enter Movie Details")

budget = st.sidebar.slider("Budget (Million $)", 10, 250, 50)
duration = st.sidebar.slider("Duration (Minutes)", 80, 200, 120)
genre_popularity = st.sidebar.slider("Genre Popularity (1-10)", 1.0, 10.0, 5.0)
director_score = st.sidebar.slider("Director Success Score (1-10)", 1.0, 10.0, 5.0)

if st.sidebar.button("Predict Rating"):
    features = np.array([[budget, duration, genre_popularity, director_score]])
    prediction = model.predict(features)

    st.success(f"Predicted Movie Rating: {prediction[0]:.2f}")