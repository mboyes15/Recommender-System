import numpy as np
import torch
import pickle

from data_manager import make_databases
from train_rs1 import evaluate_recommender1
from train_rs2 import evaluate_recommender2, process_tags, process_genres


def train_test_split(data, train_percentage=0.8):
    """
    Splits the pivoted user-item matrix into train and test sets.
    Args:
        data (pd.DataFrame): DataFrame of ratings containing 'userId', 'movieId', 'rating', 'timestamp'.
        train_percentage (float): Fraction of data to use as train set (default 0.8).

    Returns:
        train_df (pd.DataFrame): Training user_item matrix..
        test_df (pd.DataFrame): Testing user_item matrix."""
    # Pivot ratings into a user-item matrix
    user_item_matrix = data.pivot(index='userId', columns='movieId', values='rating')

    # Shuffle users and then split them
    shuffled_users = user_item_matrix.sample(frac=1, random_state=42)
    train_size = int(len(shuffled_users) * train_percentage)

    train_data = shuffled_users.iloc[:train_size].fillna(0)  # Fill missing ratings with 0 for training
    test_data = shuffled_users.iloc[train_size:]  # Keep test data sparse (don't fill with 0)

    return train_data, test_data

def split_data(ratings_df, train_percentage=0.8, random_state=42):
    """
    Splits the ratings dataframe into train and test sets.

    Args:
        ratings_df (pd.DataFrame): DataFrame containing 'userId', 'movieId', 'rating', 'timestamp'.
        train_percentage (float): Fraction of data to use as train set (default 0.8).
        random_state (int): Seed for reproducibility.

    Returns:
        train_df (pd.DataFrame): Training dataset.
        test_df (pd.DataFrame): Testing dataset.
    """
    # Shuffle users, then split them
    shuffled_users = ratings_df.sample(frac=1, random_state=42)
    train_size = int(len(shuffled_users) * train_percentage)

    train_data = shuffled_users.iloc[:train_size].fillna(0)  # Fill missing ratings with 0 for training
    test_data = shuffled_users.iloc[train_size:]  # Keep test data sparse (don't fill with 0)

    return train_data, test_data

def compute_novelty(recommendations, item_popularity, total_users):
    """
    Computes novelty as the average log-inverse popularity of recommended items.
    
    Args:
        recommendations (list of lists): List of recommended movie IDs per user.
        item_popularity (dict): A dictionary mapping movieId to number of ratings.
        total_users (int): The total number of users.
    
    Returns:
        float: The novelty score (higher means more novel recommendations).
    """
    novelty_scores = []

    for recs in recommendations:
        if not recs:
            continue  # Skip users with no recommendations

        # Compute novelty for each recommended item
        novelty = [-np.log2(item_popularity.get(movie, 1) / total_users) for movie in recs]
        
        # Average novelty per user
        novelty_scores.append(np.mean(novelty))

    # Overall novelty score
    return np.mean(novelty_scores) if novelty_scores else 0

def rmse(test, predictions):
    """
    Computes root mean squared error (RMSE)
    
    Args:
        test (pd.dataframe): Testing data.
        predictions (pd.dataframe): The Predictions outputted by the model being evaluated.
    
    Returns:
        error (float): The RMSE score (closer to 0 the more accurate predictions are).
    """
    predictions = np.array(predictions)
    test = np.array(test)
    
    mse = np.mean((predictions - test) ** 2)
    error = np.sqrt(mse)
    return error

def compute_diversity_aware_novelty(recommendations, item_popularity, total_users, movies):
    """
    Computes novelty while considering diversity by checking how many unique genres are recommended.

    Args:
        recommendations (list of lists): List of recommended movie IDs per user.
        item_popularity (dict): A dictionary mapping movieId to number of ratings.
        total_users (int): The total number of users.
        movies (pd.DataFrame): Movie metadata containing 'movieId' and 'genres'.

    Returns:
        float: The novelty score (higher means more novel and diverse recommendations).
    """
    novelty_scores = []
    
    for recs in recommendations:
        if not recs:
            continue  # Skip users with no recommendations

        # Compute novelty for each recommended item
        popularity_novelty = [-np.log2(item_popularity.get(movie, 1) / total_users) for movie in recs]

        # Get genres of recommended movies
        genres = movies[movies['movieId'].isin(recs)]['genres'].str.split('|').explode().unique()
        
        # Diversity factor: More genres = Higher novelty boost
        diversity_factor = len(genres) / 10  # Normalize (max ~10 genres)
        
        # Combine novelty and diversity
        user_novelty = np.mean(popularity_novelty) * (1 + diversity_factor)

        novelty_scores.append(user_novelty)

    return np.mean(novelty_scores) if novelty_scores else 0

def evaluate_model(data,movies, tags):
    """
    Evaluate the trained models using RMSE on the test set 
    and novelty on each set of predictions.

    Args:
        data (pd.dataframe): DataFrame of ratings containing 'userId', 'movieId', 'rating', 'timestamp'.
        movies (pd.dataframe): DataFrame of movies containing 'movieId', 'title', 'genres'.
        tags (pd.dataframe): DataFrame of tags applied to movies by users containing 'userId', 'movieId', 'tag', 'timestamp'.
        
    Returns:
        error1 (float): RMSE score for RS1.
        novelty1 (float): Novelty score for RS1
        alternativeNovelty1 (float): Diversity aware novelty score for RS1

        error2 (float): RMSE score for RS2.
        novelty2 (float): Novelty score for RS2.
        alternativeNovelty2 (float): Diversity aware novelty score for RS2.
    """
    # Split the data
    train_data, test_data = train_test_split(data)
    train_dl_data,test_dl_data = split_data(data)

    # Create offline models based on training data
    evaluate_recommender1(train_data)
    evaluate_recommender2(train_dl_data, tags, movies)

    # Load in models
    with open("recommender1.pkl", "rb") as f:
        model1 = pickle.load(f)
    with open("recommender2.pkl","rb") as f:
        model2 = pickle.load(f)

    # ===== prepare RS1 evaluation ===== 
    # Fill missing values to be the correct shape
    test_data = test_data.fillna(0)  
    
    # use trained model to create predictions on test_data
    transformed_data1 = model1.transform(test_data)
    reconstructed_data1 = np.dot(transformed_data1, model1.components_)
    
    # ================ prepare RS2 evaluation ==================
    model2.eval()

    user_ids = torch.LongTensor(test_dl_data['userId'].values)
    movie_ids = torch.LongTensor(test_dl_data['movieId'].values)
    ratings = test_dl_data['rating'].values  # Ground truth ratings

    _, tag2id = process_tags(tags)
    _, genre2id = process_genres(movies)

    # Convert tags to IDs and handle missing tags
    tag_ids = []
    for movie in test_dl_data['movieId'].values:
        movie_tags = tags[tags['movieId'] == int(movie)]['tag'].values
        if len(movie_tags) > 0:
            tag_ids.append([tag2id.get(tag, 0) for tag in movie_tags]) 
        else:
            tag_ids.append([0])  # Default to unknown tag

    # Convert to PyTorch tensor and pad sequences for consistent shape
    tag_ids = [torch.tensor(tags) for tags in tag_ids]
    tag_ids = torch.nn.utils.rnn.pad_sequence(tag_ids, batch_first=True, padding_value=0)

    # Process movie genres
    movie_genre_ids = []
    for movie_id in test_dl_data['movieId'].values:
        movie_genres = movies[movies['movieId'] == int(movie_id)]['genres'].values
        if len(movie_genres) > 0:
            movie_genre_ids.append([genre2id.get(genre, 0) for genre in movie_genres]) 
        else:
            movie_genre_ids.append([0])  # Default to unknown genre

    movie_genre_ids = [torch.tensor(genre_list, dtype=torch.long) for genre_list in movie_genre_ids]
    movie_genre_ids = torch.nn.utils.rnn.pad_sequence(movie_genre_ids, batch_first=True, padding_value=0)

    with torch.no_grad(): 
        predictions = model2(user_ids, movie_ids, tag_ids, movie_genre_ids).cpu().numpy()
    # =====================================================================
    
    # Calculate RMSE
    error1 = rmse(test_data, reconstructed_data1)
    error2 = rmse(ratings, predictions)

    # Compute Item Popularity
    item_popularity = data.groupby('movieId')['userId'].count().to_dict()
    total_users = data['userId'].nunique()

    # Generate RS1 recommendations (Top-N for each user)
    recommendations1 = np.argsort(reconstructed_data1, axis=1)[:, -10:]  # Top-10 recommendations
    recommendations1 = [[test_data.columns[i] for i in user_recs] for user_recs in recommendations1]

     # =================== Generate RS2 recommendations (Top-N for each user) =====================
    recommendations2 = []
    for user_id in test_dl_data['userId'].unique():
        # Get unseen movies for the user
        unseen_movies = test_dl_data[test_dl_data['userId'] == user_id]['movieId'].values
        if len(unseen_movies) == 0:
            recommendations2.append([])  # No recommendations if the user has seen everything
            continue

        # Prepare tensors for model prediction
        user_ids = torch.LongTensor([user_id] * len(unseen_movies))
        movie_ids = torch.LongTensor(unseen_movies)

        tag_ids = []
        for movie in unseen_movies:
            movie_tags = tags[tags['movieId'] == int(movie)]['tag'].values
            if len(movie_tags) > 0:
                tag_ids.append([tag2id.get(tag, 0) for tag in movie_tags])
            else:
                tag_ids.append([0])  # Default to unknown tag

        tag_ids = [torch.tensor(tags, dtype=torch.long) for tags in tag_ids] 
        tag_ids = torch.nn.utils.rnn.pad_sequence(tag_ids, batch_first=True, padding_value=0)

        # Process movie genres
        movie_genre_ids = []
        for movie_id in unseen_movies:
            movie_genres = movies[movies['movieId'] == int(movie_id)]['genres'].values
            if len(movie_genres) > 0:
                movie_genre_ids.append([genre2id.get(genre, 0) for genre in movie_genres])
            else:
                movie_genre_ids.append([0])  # Default to unknown tag

        movie_genre_ids = [torch.tensor(genre_list, dtype=torch.long) for genre_list in movie_genre_ids]
        movie_genre_ids = torch.nn.utils.rnn.pad_sequence(movie_genre_ids, batch_first=True, padding_value=0)

        # Get predicted ratings
        with torch.no_grad():
            predicted_ratings = model2(user_ids, movie_ids, tag_ids, movie_genre_ids).cpu().numpy()

        # Select the top 10 recommendations for the user
        top_indices = np.argsort(predicted_ratings)[-10:][::-1]  # Sort in descending order
        top_movies = [unseen_movies[i] for i in top_indices]

        recommendations2.append(top_movies)
    # =======================================================================================================


    # Compute Novelty
    novelty1 = compute_novelty(recommendations1, item_popularity, total_users)
    alternativeNovelty1 = compute_diversity_aware_novelty(recommendations1, item_popularity, total_users, movies)
    
    novelty2 = compute_novelty(recommendations2, item_popularity, total_users)
    alternativeNovelty2 = compute_diversity_aware_novelty(recommendations2, item_popularity, total_users, movies)

    return error1, novelty1,alternativeNovelty1, error2, novelty2, alternativeNovelty2


dataframes = {}
dataframes = make_databases('movielens_data/ml-latest-small')

print("EVALUATING MODEL.....")
error1, novelty1,alternativeNovelty1,error2,novelty2,alternativeNovelty2= evaluate_model(dataframes['ratings'],dataframes['movies'], dataframes['tags'])
print("EVAULATION COMPLETE")
print(f'\nRMSE score for rs1: {error1}')
print(f'Novelty score for rs1: {novelty1}')
print(f'Diversity Aware Novelty score rs1: {alternativeNovelty1}')
print(f'\nRMSE score for rs2: {error2}')
print(f'Novelty score for rs2: {novelty2}')
print(f'Diversity Aware Novelty score rs2: {alternativeNovelty2}')
