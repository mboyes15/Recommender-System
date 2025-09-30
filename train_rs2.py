from data_manager import download_data, extract_data, make_databases
import pickle
import os
import optuna
import numpy as np
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

class RecommenderNN(nn.Module):
    def __init__(self, num_users, num_movies, num_tags, num_genres,embedding_dim=50):
        super(RecommenderNN, self).__init__()
        self.user_embedding = nn.Embedding(num_users+1, embedding_dim)
        self.movie_embedding = nn.Embedding(num_movies+1, embedding_dim)
        self.tag_embedding = nn.Embedding(num_tags + 1, embedding_dim)
        self.genre_embedding = nn.Embedding(num_genres + 1, embedding_dim)

        self.fc = nn.Sequential(
            nn.Linear(embedding_dim * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, user_ids, movie_ids, tag_ids, genre_ids):
        user_embeds = self.user_embedding(user_ids)
        movie_embeds = self.movie_embedding(movie_ids)

        # Compute movie tag, genre embeddings by averaging embeddings
        tag_embeds = self.tag_embedding(tag_ids).mean(dim=1)
        genre_embeds = self.genre_embedding(genre_ids).mean(dim=1)

        combined = torch.cat([user_embeds, movie_embeds, tag_embeds, genre_embeds], dim=1)
        rating_pred = self.fc(combined)
        return rating_pred.squeeze()
    
def prepare_data(data, tag_data, tag2id,genre_data,genre2id, embedding_dim=50):
    """
    Manipulates data to produce the form required for the neural network
    
    Args:
        data (pd.DataFrame): Ratings dataset.
        tag_data (pd.DataFrame): Tags dataset.
        tag2id (dictionary): Unique tags and ids
        genre_data (pd.DataFrame): Movies dataset.
        genre2id (dictionary): Unique genres and ids
    
    Returns:
        tensors: user_ids, movie_ids, ratings, movie_tag_ids, movie_genre_ids for embeddings
    """
    user_ids = torch.tensor(data['userId'].values - 1, dtype=torch.long)
    movie_ids = torch.tensor(data['movieId'].values - 1, dtype=torch.long)
    ratings = torch.tensor(data['rating'].values, dtype=torch.float32)

    # ===== Compute movie tag embeddings =====
    movie_tag_ids = []
    for movie_id in data['movieId'].values:
        tags = tag_data.get(movie_id, [])
        tag_ids = [tag2id[tag] for tag in tags if tag in tag2id]
        if len(tag_ids) == 0:
            tag_ids = [0] # Default tag ID if no tags
            
        movie_tag_ids.append(tag_ids)

    movie_tag_ids = [torch.tensor(tag_list, dtype=torch.long) for tag_list in movie_tag_ids]
    movie_tag_ids = torch.nn.utils.rnn.pad_sequence(movie_tag_ids, batch_first=True, padding_value=0)
    # ========================================

    # ===== Compute movie genre embeddings =====
    movie_genre_ids = []
    for movie_id in data['movieId'].values:
        genres = genre_data.get(movie_id, [])
        genre_ids = [genre2id[genre] for genre in genres if genre in genre2id]
        if not genre_ids:
            genre_ids = [0]  # Default genre ID if no genres
        movie_genre_ids.append(genre_ids)

    movie_genre_ids = [torch.tensor(genre_list, dtype=torch.long) for genre_list in movie_genre_ids]
    movie_genre_ids = torch.nn.utils.rnn.pad_sequence(movie_genre_ids, batch_first=True, padding_value=0)
    # =======================================

    return user_ids, movie_ids, ratings, movie_tag_ids, movie_genre_ids

def process_genres(movies_df):
    ''' Processes genres into unique IDs
     returns
        genre_data (pd.DataFrame): Movies dataset.
        genre2id (dictionary): Unique genres and ids '''
    genre2id = {}
    movie_genres = defaultdict(list)
    unique_genres = set()

    for _, row in movies_df.iterrows():
        genres = row['genres'].split('|')
        for genre in genres:
            unique_genres.add(genre)
    # creates a dictionary which maps each unique genre to an id
    genre2id = {genre: idx for idx, genre in enumerate(unique_genres, start=1)}

    for _, row in movies_df.iterrows():
        movie_genres[row['movieId']] = [genre2id[genre] for genre in row['genres'].split('|')]

    return movie_genres, genre2id

def process_tags(tag_df):
    ''' Processes tags into unique IDs
     returns
        movie_tags (pd.DataFrame): tags dataset.
        tag2id (dictionary): Unique tags and ids '''
    tag2id = {tag: idx for idx, tag in enumerate(tag_df['tag'].unique(), start=1)}
    
    movie_tags = defaultdict(list)
    for _, row in tag_df.iterrows():
        movie_tags[row['movieId']].append(row['tag'])
    
    return movie_tags, tag2id

def evaluate_recommender2(data, tags, movies, epochs=40,lambda_decay=0.0001, lr=0.015, embedding_dim=50):
    """
    Trains the model on the training data saves it for later evaluation
    
    Args:
        data (pd.DataFrame): Ratings dataset.
        tags (pd.DataFrame): Tags dataset.
        movies (pd.DataFrame): Movies dataset.

    """
    tag_data, tag2id = process_tags(tags)
    genre_data,genre2id = process_genres(movies)

    # calculate number of embeddings required
    num_users = data['userId'].max()
    max_movie_id = movies['movieId'].max()
    num_movies=max_movie_id + 1
    num_tags = len(tag2id)+1
    num_genres = len(genre2id)+1

    model = RecommenderNN(num_users, num_movies, num_tags,num_genres, embedding_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
     # Normalize timestamps
    current_time = data['timestamp'].max()
    data['relative_time'] = (current_time - data['timestamp'])  # Higher values = older ratings

    # Compute time weights using exponential decay
    data['time_weight'] = np.exp(-lambda_decay * data['relative_time'])

    user_ids, movie_ids, ratings, tag_ids,genre_ids = prepare_data(data, tag_data, tag2id,genre_data,genre2id, embedding_dim)
    time_weights = torch.tensor(data['time_weight'].values, dtype=torch.float32)

    loss_history = []  # Store loss values for plotting

    # ========= train model ============
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        predictions = model(user_ids, movie_ids, tag_ids, genre_ids)
        loss = criterion(predictions, ratings)
        weighted_loss = (loss * time_weights).mean()  # Apply weights

        weighted_loss.backward()
        optimizer.step()

        loss_history.append(weighted_loss.item())
        print(f"Epoch {epoch+1}/{epochs}, Loss: {weighted_loss.item()}")

    # Plot the loss function
    plt.plot(range(1, epochs+1), loss_history, marker='o', linestyle='-')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Over Epochs")
    plt.grid()
    plt.show()

    # Save the model
    with open("recommender2.pkl", "wb") as f:
        pickle.dump(model, f)

def train_recommender2(data, tag_data,movies, tag2id,genre_data,genre2id, epochs=40, lambda_decay=0.0001, lr=0.015, embedding_dim=50):
    """
    Trains and saves the model for recommender system 2
    
    Args:
        data (pd.DataFrame): Ratings dataset.
        tag_data (pd.DataFrame): Tags dataset.
        movies (pd.DataFrame): Movies dataset
        tag2id (dictionary): Unique tags and ids
        genre_data (pd.DataFrame): Movies dataset.
        genre2id (dictionary): Unique genres and ids
    
    """

    # calculate number of embeddings required
    num_users = data['userId'].max()
    max_movie_id = movies['movieId'].max() 
    num_movies=max_movie_id + 1
    num_tags = len(tag2id)+1
    num_genres = len(genre2id)+1

    model = RecommenderNN(num_users, num_movies, num_tags,num_genres, embedding_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

     # Normalize timestamps
    current_time = data['timestamp'].max()
    data['relative_time'] = (current_time - data['timestamp'])  # Higher values = older ratings

    # Compute time weights using exponential decay
    data['time_weight'] = np.exp(-lambda_decay * data['relative_time'])

    user_ids, movie_ids, ratings, tag_ids, genre_ids = prepare_data(data, tag_data, tag2id,genre_data,genre2id, embedding_dim)
    time_weights = torch.tensor(data['time_weight'].values, dtype=torch.float32)

    # ============= Train Model =========================
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        predictions = model(user_ids, movie_ids, tag_ids,genre_ids)
        # Compute time-weighted loss
        loss = criterion(predictions, ratings)
        weighted_loss = (loss * time_weights).mean() 
        weighted_loss.backward()
        optimizer.step()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {weighted_loss.item()}")
    # ====================================================
    # Save the model
    with open("recommender2.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Model saved as recommender2.pkl")
    
def optimize_hyperparameters(data, tag_data, movies, tag2id, genre_data, genre2id, num_trials=20):
    study = optuna.create_study(direction="minimize")  # We want to minimize loss
    study.optimize(lambda trial: train_recommender2_optuna(trial, data, tag_data, movies, tag2id, genre_data, genre2id), 
                   n_trials=num_trials)

    print("\nBest Hyperparameters Found:")
    print(study.best_params)
    print(f"Best Loss: {study.best_value:.4f}")

    return study.best_params

def train_recommender2_optuna(trial, data, tag_data, movies, tag2id, genre_data, genre2id):
    """Trains the recommender system with hyperparameters suggested by Optuna."""
    
    # Suggest hyperparameters
    epochs = trial.suggest_categorical("epochs", [20, 40, 60])  
    lambda_decay = trial.suggest_float("lambda_decay", 0.00001, 0.001, log=True)
    lr = trial.suggest_categorical("lr", [0.01, 0.015, 0.02])
    embedding_dim = trial.suggest_categorical("embedding_dim", [32, 50, 64, 128])

    num_users = data['userId'].max()
    max_movie_id = movies['movieId'].max()
    num_movies = max_movie_id + 1
    num_tags = len(tag2id) + 1
    num_genres = len(genre2id) + 1

    model = RecommenderNN(num_users, num_movies, num_tags, num_genres, embedding_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Normalize timestamps
    current_time = data['timestamp'].max()
    data['relative_time'] = (current_time - data['timestamp'])  
    data['time_weight'] = np.exp(-lambda_decay * data['relative_time'])  

    user_ids, movie_ids, ratings, tag_ids, genre_ids = prepare_data(data, tag_data, tag2id, genre_data, genre2id, embedding_dim)
    time_weights = torch.tensor(data['time_weight'].values, dtype=torch.float32)

    loss_history = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        predictions = model(user_ids, movie_ids, tag_ids, genre_ids)
        loss = criterion(predictions, ratings)
        weighted_loss = (loss * time_weights).mean()
        
        weighted_loss.backward()
        optimizer.step()

        loss_history.append(weighted_loss.item())

    return loss_history[-1]  # Return last epoch loss as optimization target

if __name__ == "__main__":

    dataset_location = 'movielens_data/ml-latest-small'
    dataframes ={}
    if os.path.isdir(dataset_location):
        print ("Dataset has already been downloaded...")
    else:
        output_file = download_data()
        extract_data(output_file)
        
    dataframes = make_databases(dataset_location)

    tag_data, tag2id = process_tags(dataframes['tags'])
    genre_data, genre2id = process_genres(dataframes['movies'])

    train_recommender2(dataframes['ratings'], tag_data, dataframes['movies'], tag2id, genre_data, genre2id)

    # Run hyperparameter optimization
    # best_hyperparams = optimize_hyperparameters(dataframes['ratings'], tag_data, dataframes['movies'], tag2id, genre_data, genre2id, num_trials=20)
    # print(best_hyperparams)
