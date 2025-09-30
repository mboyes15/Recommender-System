import pandas as pd
import os

import requests
import zipfile


def download_data():
    '''downloads the dataset as a zip file'''
    dataset_url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    output_file = "ml-latest-small.zip"

    # Download the dataset
    response = requests.get(dataset_url, stream=True)
    if response.status_code == 200:
        with open(output_file, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024):
                f.write(chunk)
        print("Download complete:", output_file)
        return output_file
    else:
        print("Failed to download dataset. Status code:", response.status_code)
        return False
    
def extract_data(output_file):
    ''' Unzips the dataset file '''
    with zipfile.ZipFile(output_file, 'r') as zip_ref:
        zip_ref.extractall("movielens_data")
        print("Extraction complete!")
    return True 

def make_databases(output_file):
    '''Converts the csv files to dataframes using pandas '''
    dataframes = {}
    for file in os.listdir(output_file):
        if file.endswith(".csv"):
            file_path = os.path.join(output_file, file)
            # Use file name as table name
            table_name = file.replace(".csv", "") 
            df = pd.read_csv(file_path) 
            # Only extracting useful users so that there are <100,000 cases
            if 'userId' in df.columns:
                user_counts = df['userId'].value_counts()
                valid_users = user_counts[user_counts >= 25].index  # Get users with 25+ ratings
                df = df[df['userId'].isin(valid_users)] 

            dataframes[table_name] = df
    print(len(dataframes['ratings']))
    return dataframes






