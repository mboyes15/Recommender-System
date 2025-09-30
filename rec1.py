import pickle
import numpy as np
import pandas as pd

def load_model(model_path):
    """Load the trained recommender model"""
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        print(f"Error: {model_path} not found. Please train the recommender system first.")
        return None
def normalize_ratings(ratings):
    ''' Normalise the movie ratings and keep within range of 0-5'''
    min_rating = ratings.min()
    max_rating = ratings.max()
    return 5 * (ratings - min_rating) / (max_rating - min_rating)
def apply_time_weighting(data, lambda_decay=0.000001):
    """Apply time-based weighting to ratings."""
    T_current = data['timestamp'].max()  # Latest timestamp in dataset
    data['time_weight'] = np.exp(-lambda_decay * (T_current - data['timestamp']))
    data['weighted_rating'] = data['rating'] * data['time_weight']
    return data
def get_user_recommendations(user_id, model, data, movies):
    """Generate recommendations for a specific user."""
    
    data=apply_time_weighting(data)
    user_item_matrix = data.pivot(index='userId', columns='movieId', values='rating').fillna(0)
    
    if user_id not in user_item_matrix.index:
        print("User not found in dataset.")
        return []

    movie_means = data.groupby('movieId')['weighted_rating'].mean()
    user_vector = user_item_matrix.loc[user_id].values.reshape(1, -1)
    transformed_vector = model.transform(user_vector)
    reconstructed_vector = transformed_vector @ model.components_
    
    # Add the mean ratings back to the predicted scores
    predicted_ratings = reconstructed_vector.flatten() + movie_means.reindex(user_item_matrix.columns).fillna(0).values
    predicted_ratings=normalize_ratings(predicted_ratings)
    
    # Filtering out already seen movies
    movie_scores = pd.Series(predicted_ratings, index=user_item_matrix.columns)
    already_rated = set(data[data['userId'] == user_id]['movieId'])
    
    # ==================== GENERAL RECOMMENDATIONS =========================
    top_general_pool = movie_scores[~movie_scores.index.isin(already_rated)].sort_values(ascending=False).head(20)
    recommendations = top_general_pool.sample(n=10, random_state=np.random.randint(0, 1000))  # Random sample top 10 from top 20
    recommended_movies = movies[movies['movieId'].isin(recommendations.index)]
    recommended_movies['predicted_rating'] = recommended_movies['movieId'].map(recommendations)
    general_recommendations_list = recommended_movies.sort_values(by='predicted_rating', ascending=False)
    
    general_recommendations_list = [(row['title'], row['predicted_rating']) for _, row in general_recommendations_list.iterrows()]
    # ======================================================================
    
    # =============== FAVOURITE GENRE RECOMMENDATIONS======================= 
    favorite_genre = get_user_favourite_genre(user_id, data, movies)
    genre_recommendations = []
    if favorite_genre:
        genre_movies = movies[movies['genres'].str.contains(favorite_genre, na=False)]
        genre_movies = genre_movies[~genre_movies['movieId'].isin(already_rated)]  # Remove seen movies
        genre_movie_scores = movie_scores[movie_scores.index.isin(genre_movies['movieId'])]
        genre_recommendations = genre_movie_scores.sort_values(ascending=False).head(5)
        genre_movies_filtered = movies[movies['movieId'].isin(genre_recommendations.index)]
        genre_movies_filtered['predicted_rating'] = genre_movies_filtered['movieId'].map(genre_recommendations)
        genre_movies_sorted = genre_movies_filtered.sort_values(by='predicted_rating', ascending=False)
        genre_recommendations_list = [(row['title'], row['predicted_rating']) for _, row in genre_movies_sorted.iterrows()]
    else:
        genre_recommendations_list = []
    # ======================================================================

    return general_recommendations_list, genre_recommendations_list, favorite_genre
def get_user_favourite_genre(user_id, data, movies, lambda_decay=0.000001):
    """
    Determines the user's favorite genre based on a weighted rating system.
    
    Args:
        user_id (int): User ID.
        data (pd.DataFrame): Ratings dataset.
        movies (pd.DataFrame): Movies dataset with genres.
        lambda_decay (float): Time decay factor (higher means more recent ratings matter more).
    
    Returns:
        str: The user's favorite genre.
    """
    user_ratings = data[data['userId'] == user_id]
    merged = user_ratings.merge(movies, on='movieId')

    # Apply time decay weighting
    T_current = data['timestamp'].max()
    merged['time_weight'] = np.exp(-lambda_decay * (T_current - merged['timestamp']))
    merged['weighted_rating'] = merged['rating'] * merged['time_weight']

    # Expand genres into separate rows
    merged['genres'] = merged['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])
    genre_ratings = merged.explode('genres').groupby('genres')['weighted_rating'].sum()

    # Pick the genre with the highest weighted rating
    favorite_genre = genre_ratings.idxmax() if not genre_ratings.empty else None
    
    return favorite_genre

