import pickle 
import pandas as pd 
from data_manager import make_databases
from rec1 import load_model, get_user_recommendations
from rec2 import get_user_rec_dl
from train_rs2 import RecommenderNN

dataframes = make_databases('movielens_data/ml-latest-small')
print("=====WELCOME TO RECOMMENDER SYSTEM=====")
user_input = input("\nEnter your user ID (1-610) (or type 'quit' to exit): ")
while True:
        
        if user_input.lower() == 'quit':
            print("Exiting the recommender system. Goodbye!")
            break
        
        try:
            user_id = int(user_input)
            print("\nSelect a recommender model (1-2) (or type 'quit' to exit): ")
            print("1. Collaborative Filtering:")
            print("2. Deep Learning Collaborative Filtering:")

            model_choice = input("Enter 1 or 2: ")
            if model_choice == '1':
                model = load_model("recommender1.pkl")
            elif model_choice == '2':
                model = load_model("recommender2.pkl")
            elif model_choice == 'quit':
                print("\nExiting the recommender system. Goodbye!")
                break 
            else:
                print("Invalid choice. Please select 1 or 2.")
                continue

            if model == None:
                print("Exiting the recommender system. Goodbye!")
                break   
            if model_choice == '1':
                recommendations, genre_recommendations, favorite_genre = get_user_recommendations(user_id, model, dataframes['ratings'],dataframes['movies'])
            else:
                recommendations, genre_recommendations, favorite_genre = get_user_rec_dl(user_id, model, dataframes['ratings'], dataframes['movies'], dataframes['tags'])
            if recommendations:
                print("\nHere are your top 10 recommended movies:")
                for title, rating in recommendations:
                    print(f"- {title} (Predicted Rating: {rating:.2f})")
            if genre_recommendations:
                print(f"\nTop 5 movies from {favorite_genre}, (your favorite genre):")
                for title, rating in genre_recommendations:
                    if rating is not None:
                        print(f"- {title} (Predicted Rating: {rating:.2f})")
                    else:
                        print(f"- {title} (No rating available)")
            print("\nExiting the recommender system. Goodbye!")
            break 
        except ValueError:
            print("Invalid input. Please enter a valid user ID.")
   


