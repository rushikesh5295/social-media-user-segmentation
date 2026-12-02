# 📱 Social Media User Segmentation

An unsupervised machine learning project that groups social media users into **4 behaviour-based segments** using **K-Means clustering**, with a simple **Streamlit web app** where you can enter a user's daily activity and instantly see which segment they belong to.

---

## 📌 Table of Contents
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Methodology](#-methodology)
- [Results](#-results)
- [User Segments](#-user-segments)
- [Streamlit App](#-streamlit-app)
- [How to Run](#-how-to-run)
- [Limitations & Future Work](#-limitations--future-work)
- [Tech Stack](#-tech-stack)

---

## 🎯 Problem Statement
Social media platforms have users who behave very differently: some scroll for hours without posting, some post constantly, and some barely use the app. Treating them all the same leads to poor recommendations and weak engagement strategies.

**Goal:** Automatically discover groups of similar users from their daily activity, so each group can be understood and targeted differently. Because there are no labels, this is an **unsupervised learning (clustering)** problem.

---

## 📂 Dataset
**File:** `social_media_usage.csv` - 1,000 users across 7 platforms (Facebook, Instagram, TikTok, Twitter, LinkedIn, Snapchat, Pinterest).

| Column | Description | Range |
|---|---|---|
| `User_ID` | Unique user identifier | - |
| `App` | Social media platform used | 7 platforms |
| `Daily_Minutes_Spent` | Minutes spent on the app per day | 5 - 500 |
| `Posts_Per_Day` | Number of posts per day | 0 - 20 |
| `Likes_Per_Day` | Number of likes given per day | 0 - 200 |
| `Follows_Per_Day` | Number of accounts followed per day | 0 - 50 |

The data has **no missing values and no duplicate rows**. The four behaviour columns are used for clustering.

---

## 🗂 Project Structure
```
social_app/
├── app.py                    # Streamlit web app
├── train_model.py            # Trains the K-Means model and saves model.pkl
├── model.pkl                 # Trained model (scaler + K-Means + segment names)
├── Social_Media_EDA.ipynb    # Exploratory data analysis
├── social_media_usage.csv    # Dataset
├── requirements.txt          # Python libraries
└── README.md
```

---

## 🔬 Methodology
1. **Exploratory Data Analysis** - checked data quality and looked at the distribution of each feature and the number of users per platform.
2. **Feature Scaling** - applied `StandardScaler` to the four features. They are on very different scales (minutes go up to 500, posts only up to 20), so without scaling, minutes would dominate the clustering.
3. **Choosing K** - tried K from 2 to 10 and compared the **Elbow method** (inertia) with the **Silhouette score**. The silhouette score is highest at **K = 4**.
4. **K-Means Clustering** - trained with `n_clusters=4`, `random_state=42`.
5. **Hierarchical Clustering** - built a dendrogram and an Agglomerative (Ward) model with the same K, to compare against K-Means.
6. **Visualization** - used **PCA** to reduce the four features to two dimensions so the clusters can be plotted.
7. **Segment Naming** - named each cluster from its average behaviour (not from its cluster number, which can change between runs).

---

## 📊 Results

| Model | Clusters | Silhouette Score |
|---|---|---|
| **K-Means** | 4 | **0.446** |
| Hierarchical (Ward) | 4 | 0.427 |

- K-Means scored higher, so it is the final model.
- The two models agree closely (Adjusted Rand Index of about 0.82), which shows the segments are stable and not an accident of one algorithm.
- Exact values can vary slightly with library versions.

---

## 👥 User Segments

| Segment | Avg. Minutes | Avg. Posts | Avg. Likes | Avg. Follows | Users |
|---|---|---|---|---|---|
| **Low Engagement Users** | 95 | 3.0 | 35 | 9 | 323 |
| **Heavy Content Consumers** | 352 | 4.2 | 138 | 14 | 223 |
| **Active Content Creators** | 232 | 16.1 | 73 | 20 | 260 |
| **Networking Content Creators** | 171 | 6.2 | 104 | 40 | 194 |

- **Low Engagement Users** - spend the least time and are the least active on every measure.
- **Heavy Content Consumers** - spend the most time and like the most content, but rarely post.
- **Active Content Creators** - post the most, with high time spent on the app.
- **Networking Content Creators** - follow the most accounts and like a lot of content, with moderate posting.

**How platforms can use this:** target Low Engagement Users with re-engagement features, give Content Creators better creation and analytics tools, show Heavy Consumers more recommendations and ads, and suggest more accounts to Networkers.

---

## 🖥 Streamlit App
The app lets you enter a user's activity and get an instant prediction.

**Features**
- Four sliders for daily minutes, posts, likes, and follows
- **Find Segment** button that shows the predicted segment with a short description
- Table comparing the user with the average of their segment
- Chart showing where the user falls among all 1,000 users
- Sidebar with the model details, silhouette score, and the average behaviour and size of every segment

> 💡 Tip: add a screenshot of the app here, for example `![App Screenshot](screenshot.png)`

---

## ▶️ How to Run

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

**2. Install the libraries**
```bash
pip install -r requirements.txt
```

**3. Start the app**
```bash
streamlit run app.py
```
The app opens at http://localhost:8501.

**Optional: retrain the model**
```bash
python train_model.py
```
If `model.pkl` is missing or was saved with a different scikit-learn version, the app retrains it automatically on startup.

**Optional: view the EDA**
Open `Social_Media_EDA.ipynb` in Jupyter and run all cells.

---

## ⚠️ Limitations & Future Work
- The model uses only 4 behaviour features. Adding platform, age group, or session time could give richer segments.
- K = 4 was chosen from the silhouette score and kept for easy interpretation. Other values of K could suit different business needs.
- The dataset is small (1,000 users), so segments should be re-checked on larger real-world data.
- Possible next steps: try other algorithms (DBSCAN, Gaussian Mixture), add segment-wise recommendations in the app, and deploy the app on Streamlit Community Cloud.

---

## 🛠 Tech Stack
Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Seaborn · Streamlit
