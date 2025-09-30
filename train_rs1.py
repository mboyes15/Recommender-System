from data_manager import download_data, extract_data, make_databases
from sklearn.decomposition import TruncatedSVD
import pickle
import os
def train_recommender1(data):
    ''''Trains and saves the model for recommender system 1'''
    user_item_matrix = pivot_data(data)
    model = SVD_creation(user_item_matrix)
    with open("recommender1.pkl", "wb") as f:
        pickle.dump((model), f)  # Save both model and mean ratings
    
    print("Model trained and saved as recommender1.pkl")

def evaluate_recommender1(user_item_matrix):
    ''' Trains the model on the training data saves it for later evaluation '''
    model = SVD_creation(user_item_matrix)
    with open("recommender1.pkl", "wb") as f:
        pickle.dump(model, f)
    
def pivot_data(data):
    '''Creates the user item matrix from the review data'''
    user_item_matrix = data.pivot(index='userId', columns='movieId', values='rating')
    user_item_matrix = user_item_matrix.fillna(0)

    return user_item_matrix

def SVD_creation(user_item_matrix):
    ''' applies SVD to the user-item matrix'''
    svd = TruncatedSVD(n_components=100)  # Now you have more than 4 features
    model = svd.fit(user_item_matrix)
    return model
if __name__ == "__main__":
    dataset_location = 'movielens_data/ml-latest-small'
    dataframes ={}
    if os.path.isdir(dataset_location):
        print ("Dataset has already been downloaded...")
    else:

        output_file = download_data()
        extract_data(output_file)
        

    dataframes = make_databases(dataset_location)
    train_recommender1(dataframes['ratings'])
