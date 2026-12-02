"""Streamlit frontend for the Social Media User Segmentation project.
Run with:  streamlit run app.py
"""
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from train_model import train, FEATURES

MODEL_PATH = "model.pkl"
DATA_PATH = "social_media_usage.csv"

DESCRIPTIONS = {
    "Low Engagement Users": "Spend the least time on the app and are the least active in posting, liking and following.",
    "Heavy Content Consumers": "Spend the most time on the app and like a lot of content, but rarely post themselves.",
    "Active Content Creators": "Post the most content, with a high amount of time spent on the app.",
    "Networking Content Creators": "Follow the most accounts and like a lot of content, with moderate posting.",
}

st.set_page_config(page_title="User Segmentation", page_icon="📱", layout="centered")


# ---------- Load model and data (train automatically if the model file cannot be loaded) ----------
@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:          # file missing, or saved with a different scikit-learn version
        train(csv_path=DATA_PATH, model_path=MODEL_PATH)
        return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


saved = load_model()
scaler, kmeans, pca, names = saved["scaler"], saved["kmeans"], saved["pca"], saved["cluster_names"]
df = load_data()

# Label every user in the dataset (used for the chart and the segment averages)
df_scaled = scaler.transform(df[FEATURES])
df["Segment"] = pd.Series(kmeans.predict(df_scaled)).map(names)
segment_avg = df.groupby("Segment")[FEATURES].mean().round(1)

# ---------- Header ----------
st.title("📱 Social Media User Segmentation")
st.write("Enter a user's daily activity to find out which **user segment** they belong to.")

# ---------- Input form ----------
with st.form("input_form"):
    c1, c2 = st.columns(2)
    minutes = c1.slider("Daily Minutes Spent", 5, 500, 200)
    posts = c2.slider("Posts Per Day", 0, 20, 7)
    likes = c1.slider("Likes Per Day", 0, 200, 80)
    follows = c2.slider("Follows Per Day", 0, 50, 19)
    submitted = st.form_submit_button("Find Segment")

# ---------- Prediction ----------
if submitted:
    user = pd.DataFrame([[minutes, posts, likes, follows]], columns=FEATURES)
    user_scaled = scaler.transform(user)
    segment = names[int(kmeans.predict(user_scaled)[0])]

    st.divider()
    st.subheader("Result")
    st.success(f"This user belongs to the **{segment}** segment")
    st.write(DESCRIPTIONS.get(segment, ""))

    # Compare the user with the average of their segment
    st.write("**You vs. segment average**")
    compare = pd.DataFrame({"This user": user.iloc[0], "Segment average": segment_avg.loc[segment]})
    st.dataframe(compare)

    # Show where the user falls among all users (2D view of the 4 features)
    st.write("**Where this user fits among all users**")
    coords = pca.transform(df_scaled)
    user_point = pca.transform(user_scaled)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for seg_name in sorted(df["Segment"].unique()):
        mask = (df["Segment"] == seg_name).values
        ax.scatter(coords[mask, 0], coords[mask, 1], s=15, alpha=0.5, label=seg_name)
    ax.scatter(user_point[0, 0], user_point[0, 1], s=250, c="black", marker="*", label="This user")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(fontsize=8)
    st.pyplot(fig)

# ---------- Sidebar: model info ----------
with st.sidebar:
    st.header("About the Model")
    st.write("**Algorithm:** K-Means (4 clusters)")
    st.write(f"**Silhouette score:** {saved['silhouette']:.3f}")
    st.write("**Segment averages**")
    overview = segment_avg.copy()
    overview["Users"] = df["Segment"].value_counts()
    st.dataframe(overview)
