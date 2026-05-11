import streamlit as st
import pandas as pd
import pickle

# Page Configuration
st.set_page_config(page_title="Restaurant Recommender", page_icon="🍽️", layout="wide")

st.title("🍽️ AI Restaurant Recommendation System")
st.markdown("Find your next favorite meal using Machine Learning!")

# Load Models
@st.cache_resource
def load_data():
    rest_dict = pickle.load(open('models/restaurant_dict.pkl', 'rb'))
    df = pd.DataFrame(rest_dict)
    similarity = pickle.load(open('models/similarity.pkl', 'rb'))
    return df, similarity

try:
    df, cosine_sim = load_data()
except FileNotFoundError:
    st.error("Model files not found. Please run the Jupyter Notebook first to generate the .pkl files.")
    st.stop()

# Create Tabs for UI
tab1, tab2 = st.tabs(["🔍 Find Similar Restaurants", "🎯 Search by Preferences"])

# TAB 1: Content-Based Similarity Search
with tab1:
    st.subheader("Liked a restaurant? Find similar ones!")
    restaurant_list = df['Restaurant Name'].str.title().unique()
    selected_rest = st.selectbox("Type or select a restaurant name:", restaurant_list)
    
    if st.button("Recommend Similar Places"):
        indices = pd.Series(df.index, index=df['Restaurant Name']).drop_duplicates()
        idx = indices[selected_rest.lower()]
        if isinstance(idx, pd.Series): idx = idx.iloc[0]
        
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
        rest_indices = [i[0] for i in sim_scores]
        
        cols = st.columns(3)
        for i, row in enumerate(df.iloc[rest_indices].iterrows()):
            row_data = row[1]
            with cols[i % 3]:
                st.info(f"### {row_data['Restaurant Name'].title()}")
                st.write(f"**Cuisine:** {row_data['Cuisines'].title()}")
                st.write(f"**Location:** {row_data['Locality'].title()}, {row_data['City'].title()}")
                st.write(f"**Rating:** ⭐ {row_data['Aggregate rating']} ({row_data['Votes']} votes)")
                st.write(f"**Price Range:** {'$' * row_data['Price range']}")

# TAB 2: Dynamic Preference Filtering
with tab2:
    st.subheader("Filter by your exact mood!")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        pref_cuisine = st.text_input("Cuisine (e.g., Italian, Chinese)").lower()
    with col2:
        pref_location = st.text_input("City (e.g., New Delhi)").lower()
    with col3:
        pref_price = st.slider("Max Price Range", 1, 4, 4)
        pref_rating = st.slider("Min Rating", 0.0, 5.0, 3.5)
        
    if st.button("Find Restaurants"):
        filtered = df.copy()
        if pref_cuisine:
            filtered = filtered[filtered['Cuisines'].str.contains(pref_cuisine, na=False)]
        if pref_location:
            filtered = filtered[filtered['City'].str.contains(pref_location, na=False)]
            
        filtered = filtered[(filtered['Price range'] <= pref_price) & (filtered['Aggregate rating'] >= pref_rating)]
        filtered = filtered.sort_values(by=['Aggregate rating', 'Votes'], ascending=[False, False])
        
        if filtered.empty:
            st.warning("No restaurants found matching those criteria. Try widening your search!")
        else:
            st.dataframe(
                filtered[['Restaurant Name', 'Cuisines', 'City', 'Locality', 'Aggregate rating', 'Price range', 'Votes']]
                .head(10)
                .style.format({'Aggregate rating': '{:.1f}'})
            )