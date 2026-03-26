import streamlit as st
import requests

st.set_page_config(page_title="IMDB Movie Predictor", layout="centered")

st.title("🎬 IMDB Movie Success Predictor")
st.write("Predict whether a movie will be a **Hit or Flop** using ML models")

# Sidebar
model_choice = st.sidebar.selectbox("Choose Model", ["Logistic Regression", "KNN"])

st.subheader("Enter Movie Details")

# Input fields
budget = st.number_input("Budget", min_value=0.0)
gross = st.number_input("Gross", min_value=0.0)
num_voted_users = st.number_input("Number of Voted Users", min_value=0)
duration = st.number_input("Duration (minutes)", min_value=0)
num_critic_for_reviews = st.number_input("Critic Reviews", min_value=0)
num_user_for_reviews = st.number_input("User Reviews", min_value=0)
movie_facebook_likes = st.number_input("Movie Facebook Likes", min_value=0)
cast_total_facebook_likes = st.number_input("Cast Facebook Likes", min_value=0)

genres = st.selectbox("Genre", ["Action", "Drama", "Comedy", "Adventure", "Romance"])
content_rating = st.selectbox("Content Rating", ["PG", "PG-13", "R"])
language = st.selectbox("Language", ["English", "French", "Spanish"])

# Button
if st.button("Predict"):

    data = {
        "budget": budget,
        "gross": gross,
        "num_voted_users": num_voted_users,
        "duration": duration,
        "num_critic_for_reviews": num_critic_for_reviews,
        "num_user_for_reviews": num_user_for_reviews,
        "movie_facebook_likes": movie_facebook_likes,
        "cast_total_facebook_likes": cast_total_facebook_likes,
        "genres": genres,
        "content_rating": content_rating,
        "language": language
    }

    # API URL
    if model_choice == "Logistic Regression":
        url = "http://127.0.0.1:8000/predict_logistic_regression"
    else:
        url = "http://127.0.0.1:8000/predict_knn"

    try:
        response = requests.post(url, json=data)
        result = response.json()

        prediction = result["prediction"]

        if prediction == 1:
            st.success("🎉 This movie is likely a HIT!")
        else:
            st.error("❌ This movie is likely a FLOP!")

    except:
        st.error("⚠️ API not running! Start FastAPI first.")