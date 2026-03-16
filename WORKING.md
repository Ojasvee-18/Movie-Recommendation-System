# How the Movie Recommendation System Works

This document provides a detailed technical explanation of the architecture, algorithms, and data flow of the Movie Recommendation System.

## 1. Project Architecture

The project follows a standard web-application structure for Machine Learning:

- **Frontend**: A responsive web interface built with HTML, CSS (in `static/css/style.css`), and Vanilla JavaScript (in `templates/index.html`).
- **Backend**: A Flask application (`app.py`) that serves the web pages and handles API requests.
- **Model Layer**: A `ModelWrapper` class (`model_wrapper.py`) that abstracts the different recommendation algorithms, providing a unified interface for the Flask app.
- **Recommendation Engines**: Three distinct implementations of collaborative filtering:
    - **SVD** (`SVDmodel.py`)
    - **KNN** (`KNNModel.py`)
    - **Deep Learning** (`DeepLearningModel.py` & `CFModel.py`)

## 2. Recommendation Algorithms

### A. Singular Value Decomposition (SVD)
The SVD model uses matrix factorization to decompose the User-Item interaction matrix into three smaller matrices: $U$, $\Sigma$, and $V^T$.
- It handles the "latent factors" that represent underlying features of movies and users.
- The system uses `scipy.sparse.linalg.svds` to compute the top $k$ (default 50) singular values.
- **Prediction**: It reconstructs the matrix to estimate missing ratings.

### B. K-Nearest Neighbors (KNN)
This is an **Item-Based Collaborative Filtering** approach.
- It uses a sparse matrix where rows represent movies and columns represent users.
- **Similarity Metric**: Cosine similarity is used to find the $k$ most similar movies to a given movie.
- **Recommendation Strategy**: When a user is identified, the system finds their highest-rated movie and recommends its nearest neighbors.

### C. Deep Learning (Neural Collaborative Filtering)
Built using **TensorFlow/Keras**, this model learns user and movie embeddings.
- **Architecture**: It uses two embedding layers (one for users, one for movies) which are flattened and then combined via a Dot product layer.
- **Training**: The model minimizes Mean Squared Error (MSE) between the predicted and actual ratings.
- **Implementation**: `CFModel.py` defines the Keras Model subclass, and `DeepLearningModel.py` handles the training and recommendation logic.

## 3. The Hybrid Logic (Personalization Boost)

One of the unique features of this project is the real-time personalization boost implemented in `app.py`. When a user provides ratings in the web interface:

1.  **Base Recommendations**: The system first gets a large set of candidates (top 400) from the selected Collaborative Filtering model.
2.  **Content-Based Boosting**:
    - It identifies the genres of the movies the user rated highly (3.5+ stars).
    - It calculates a **Jaccard Similarity** between the genres of the candidate movies and the user's "liked" genres.
    - Higher user ratings provide a greater weight to those genres.
3.  **Blending**:
    - The final prediction is a weighted sum: `Final Score = Collaborative Prediction + (2.0 * Content Boost)`.
    - This ensures that recommendations are both globally relevant (via CF) and personally tailored to preferred genres (via Content-based).

## 4. Data Flow

- **Startup**: When `app.py` starts, it initializes the `ModelWrapper`, which in turn loads the datasets and prepares the models.
- **Datasets**: The system uses the MovieLens 1M dataset, specifically `movies.csv`, `ratings.csv`, and `users.csv`. (Note: These are typically excluded from Git due to size but are expected in the `movie_recs/` directory).
- **In-Memory Storage**: Given the size of the 1M dataset, the system often stores pre-computed prediction matrices (SVD) or sparse matrices (KNN) in memory for fast retrieval.

## 5. Web Interaction & API

- **`/`**: Serves the main page with a random selection of 12 movies for the user to rate.
- **`/predict` (POST)**: Receives user ratings and the selected model name, calculates the hybrid recommendations, and returns the top 20 results.
- **`/metrics` (GET)**: Returns performance statistics (RMSE, MAE, Precision, Recall, Coverage) for each model to be displayed in the UI.
- **`/more_movies` (POST)**: Fetches a new batch of random movies for the user to rate, ensuring no duplicates are shown.

## 6. Model Performance Metrics

The system tracks several metrics to compare the three models:
- **RMSE/MAE**: Measures the error in rating prediction.
- **Precision@10 / Recall@10**: Measures the quality of the top-10 recommended list.
- **Coverage**: The percentage of the total items that the model is capable of recommending.
