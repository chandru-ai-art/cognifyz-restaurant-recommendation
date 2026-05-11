# 🍽️ AI Restaurant Recommendation System

## Overview
This project is a Machine Learning-powered Restaurant Recommendation System. It uses Content-Based Filtering (TF-IDF and Cosine Similarity) to suggest restaurants based on user preferences such as cuisine, location, price range, and ratings. 

The project includes a full Data Science pipeline (EDA, Preprocessing, Model Building) in a Jupyter Notebook, and an interactive web interface built with Streamlit.

## 📂 Project Structure
```text
restaurant_recommendation/
│
├── data/
│   └── restaurants.csv                   # The raw dataset
│
├── notebook/
│   └── restaurant_recommendation.ipynb   # ML code, EDA, and Model training
│
├── app/
│   └── app.py                            # Streamlit Web Application
│
├── models/                               
│   ├── similarity.pkl                    # Exported Cosine Similarity matrix
│   └── restaurant_dict.pkl               # Exported Restaurant Data dictionary
│
├── requirements.txt                      # List of dependencies
└── README.md                             # Project documentation