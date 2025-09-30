import seaborn as sns
import pandas as pd
from data_manager import make_databases
import matplotlib.pyplot as plt
import numpy as np


def plot_ratings_per_user(ratings):
    user_counts = ratings['userId'].value_counts()
    plt.figure(figsize=(10, 5))
    sns.histplot(user_counts, bins=50, kde=True)
    plt.xlabel("Number of Ratings per User")
    plt.ylabel("Count of Users")
    plt.title("Distribution of Ratings per User")
    plt.show()

def plot_ratings_distribution(ratings):
    plt.figure(figsize=(8, 4))
    sns.countplot(x=ratings['rating'], palette='viridis')
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.title("Distribution of Ratings")
    plt.show()

def plot_movies_per_genre(movies):
    genre_counts = movies['genres'].str.split('|').explode().value_counts()
    plt.figure(figsize=(12, 5))
    sns.barplot(x=genre_counts.index, y=genre_counts.values, palette='coolwarm')
    plt.xticks(rotation=45)
    plt.xlabel("Genre")
    plt.ylabel("Count of Movies")
    plt.title("Number of Movies per Genre")
    plt.show()

def plot_ratings_over_time(ratings):
    """Plot the number of ratings over time."""
    ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s')  # Convert timestamp to datetime
    ratings['year'] = ratings['timestamp'].dt.year  # Extract year

    plt.figure(figsize=(10, 5))
    sns.histplot(ratings['year'], bins=30, kde=True, color="blue")
    plt.xlabel("Year")
    plt.ylabel("Count of Ratings")
    plt.title("Number of Ratings Over Time")
    plt.show()

dataframes = {}
dataframes = make_databases('movielens_data/ml-latest-small')

plot_ratings_per_user(dataframes['ratings'])
plot_ratings_distribution(dataframes["ratings"])
plot_movies_per_genre(dataframes['movies'])
plot_ratings_over_time(dataframes['ratings'])


print(f'Maximum user id: {min(dataframes['ratings']['userId'])}')

# Metrics data
metrics = ["RMSE", "Novelty Score", "Diversity-Aware Novelty"]
rs1_scores = [0.3721, 1.9168, 3.9368]  # RS1 values
rs2_scores = [1.6454, 3.6157, 7.5691]  # RS2 values

x = np.arange(len(metrics))  # X-axis positions

# Create bar plot
plt.figure(figsize=(8, 5))
bar_width = 0.35

plt.bar(x - bar_width/2, rs1_scores, bar_width, label="RS1", color="blue")
plt.bar(x + bar_width/2, rs2_scores, bar_width, label="RS2", color="orange")

# Labels and title
plt.xticks(x, metrics)
plt.ylabel("Score")
plt.title("Comparison of RS1 and RS2 Performance")
plt.legend()
plt.show()