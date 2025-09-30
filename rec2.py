import torch
import numpy as np
from train_rs2 import process_tags, process_genres
from rec1 import normalize_ratings


def get_time_weighting(unseen_movies,ratings, lambda_decay=0.00001):
    """Calculate time-based weighting"""
    current_time = ratings['timestamp'].max()
    movie_timestamps = ratings.groupby('movieId')['timestamp'].median().to_dict()

    time_weights = np.array([
        np.exp(-lambda_decay * (current_time - movie_timestamps.get(movie, current_time)))
        for movie in unseen_movies
    ])
    return time_weights

def get_user_rec_dl(user_id, model, ratings, movies, tags):
    """
    Generate recommendations for a specific user.
    
    Args:
        user_id (int): User ID.
        model (pkl): trained deep learning model
        ratings (pd.DataFrame): Ratings dataset.
        movies (pd.DataFrame): Movies dataset with genres.
        tags (pd.DataFrame): tags dataset.
    
    Returns:
        lists: general_recommendations_list, genre_recommendations_list, favorite_genre
    """
    model.eval()

    unseen_movies = get_unseen_movies(user_id, ratings, movies)
    if not unseen_movies:
        return "You've rated all movies!"

    user_ids = torch.LongTensor([user_id] * len(unseen_movies))
    movie_ids = torch.LongTensor(unseen_movies) 

    # Get tag and genre IDs for embeddings
    tag_data, tag2id = process_tags(tags)
    genre_data,genre2id = process_genres(movies)

    # =============== Process Tags ======================
    tag_ids = []
    for movie in unseen_movies:
        movie_tags = tags[tags['movieId'] == int(movie)]['tag'].values
        if len(movie_tags) > 0:
            tag_ids.append([tag2id.get(tag, 0) for tag in movie_tags])
        else:
            tag_ids.append([0])  # Default to unknown tag
    tag_ids = [torch.tensor(tags) for tags in tag_ids]
    tag_ids = torch.nn.utils.rnn.pad_sequence(tag_ids, batch_first=True, padding_value=0)
    # =====================================================
    
    # =============== Process Genres ======================
    movie_genre_ids = []
    for movie_id in unseen_movies:
        movie_genres = movies[movies['movieId'] == int(movie_id)]['genres'].values
        if len(movie_genres) > 0:
            movie_genre_ids.append([genre2id.get(genre, 0) for genre in movie_genres]) 
        else:
            movie_genre_ids.append([0])  # Default to unknown genre

    movie_genre_ids = [torch.tensor(genre_list, dtype=torch.long) for genre_list in movie_genre_ids]
    movie_genre_ids = torch.nn.utils.rnn.pad_sequence(movie_genre_ids, batch_first=True, padding_value=0)
    # =====================================================

    # Make predictions
    with torch.no_grad():
        predicted_ratings = model(user_ids, movie_ids, tag_ids, movie_genre_ids).cpu().numpy()
    predicted_ratings=normalize_ratings(predicted_ratings)

    # ========= GENERAL RECOMMENDATIONS ==========
    top_movie_indices = np.argsort(predicted_ratings)[-10:][::-1]  # Sort in descending order
    recommended_movie_ids = [unseen_movies[i] for i in top_movie_indices]
    recommended_ratings = [predicted_ratings[i] for i in top_movie_indices]
    # Retrieve movie titles
    movie_titles = movies[movies['movieId'].isin(recommended_movie_ids)][['movieId', 'title']]
    general_recommendations_list = [
        (title, rating) for title, rating in zip(movie_titles['title'].values, recommended_ratings)
    ]
    # ============================================
    # ======= FAVOURITE GENRE RECOMMENDATIONS ===========
    favorite_genre = get_user_favourite_genre(user_id, ratings, movies)
    unseen_movies_df = movies[movies['movieId'].isin(unseen_movies)]
    unseen_fav_genre_movies = get_unseen_movies(user_id, ratings, unseen_movies_df)
    genre_recommendations_list = []
    # process tags for just the favourite genre
    tag_ids = []
    if unseen_fav_genre_movies:
        user_ids_tensor = torch.LongTensor([user_id] * len(unseen_fav_genre_movies))
        movie_ids_tensor = torch.LongTensor(unseen_fav_genre_movies)
        for movie in unseen_fav_genre_movies:
            movie_tags = tags[tags['movieId'] == int(movie)]['tag'].values
            if len(movie_tags) > 0:
                tag_ids.append([tag2id.get(tag, 0) for tag in movie_tags])
            else:
                tag_ids.append([0])  # Default to unknown tag
        tag_ids = [torch.tensor(tags) for tags in tag_ids]
        tag_ids = torch.nn.utils.rnn.pad_sequence(tag_ids, batch_first=True, padding_value=0)


    # Process genres associated with the movies that also have favourite genre.
    # e.g a movie can be action|comedy
        movie_genre_ids = []
        for movie_id in unseen_fav_genre_movies:
            movie_genres = movies[movies['movieId'] == int(movie_id)]['genres'].values
            if len(movie_genres) > 0:
                movie_genre_ids.append([genre2id.get(genre, 0) for genre in movie_genres])
            else:
                movie_genre_ids.append([0])  # Default to unknown tag
        movie_genre_ids = [torch.tensor(genre_list, dtype=torch.long) for genre_list in movie_genre_ids]
        movie_genre_ids = torch.nn.utils.rnn.pad_sequence(movie_genre_ids, batch_first=True, padding_value=0)

        # Predict the rating
        with torch.no_grad():
            predicted_rating = model(user_ids_tensor, movie_ids_tensor, tag_ids, movie_genre_ids).cpu().numpy()
        predicted_rating=normalize_ratings(predicted_ratings)

        top_genre_movie_indices = np.argsort(predicted_ratings)[-5:][::-1]  # Sort in descending order
        genre_recommended_movie_ids = [unseen_fav_genre_movies[i] for i in top_genre_movie_indices]
        genre_recommended_ratings = [predicted_rating[i] for i in top_genre_movie_indices]
        movie_titles = movies[movies['movieId'].isin(genre_recommended_movie_ids)][['movieId', 'title']]
        genre_recommendations_list = [
            (title, rating) for title, rating in zip(movie_titles['title'].values, genre_recommended_ratings)
        ]
    else:
        genre_recommendations_list = []
    # ====================================================

    return general_recommendations_list, genre_recommendations_list, favorite_genre

def get_user_favourite_genre(user_id, ratings, movies):
    """
    Find the user's favorite genre based on highest-rated movies.
    
    Args:
        user_id (int): User ID.
        ratings (pd.DataFrame): Ratings dataset.
        movies (pd.DataFrame): Movies dataset with genres.
    
    Returns:
        str: The user's favorite genre.
    """
    user_ratings = ratings[ratings['userId'] == user_id]
    if user_ratings.empty:
        return "Unknown"
    
    top_movies = user_ratings.sort_values(by="rating", ascending=False).head(5)
    top_movie_ids = top_movies['movieId'].tolist()

    top_movies_df = movies[movies['movieId'].isin(top_movie_ids)]
    genre_counts = {}

    for genres in top_movies_df['genres']:
        for genre in genres.split('|'):
            genre_counts[genre] = genre_counts.get(genre, 0) + 1

    favorite_genre = max(genre_counts, key=genre_counts.get, default="Unknown")
    return favorite_genre

def get_unseen_movies(user_id, ratings, all_movies):
    """Returns a list of movieIds the user has not rated yet.
    Args:
        user_id (int): User ID.
        ratings (pd.DataFrame): Ratings dataset.
        all_movies (pd.DataFrame): Movies dataset.
    
    Returns:
        lst: The user's unseen movies.
    """
    seen_movies = set(ratings[ratings['userId'] == user_id]['movieId'])
    all_movie_ids = set(all_movies['movieId'].unique())  # Extract movie IDs properly
    unseen_movies = list(all_movie_ids - seen_movies)  # Only return unseen movie IDs
    return unseen_movies