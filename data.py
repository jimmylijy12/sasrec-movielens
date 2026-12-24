import pandas as pd


def load_ratings(path):
    """Load MovieLens-1M ratings into a DataFrame."""
    #pandas function to read the ratings.dat file and store it in a DataFrame
    ratings = pd.read_csv(
        path,
        sep="::",
        engine="python",
        header=None,
        names=["user_id", "movie_id", "rating", "timestamp"]
    )
    
    ratings = ratings.sort_values(["user_id", "timestamp"])
    return ratings


if __name__ == "__main__":
    ratings = load_ratings("data/ml-1m/ratings.dat")
    print(ratings.head(10))
    print(len(ratings))
    print("Users:", ratings["user_id"].nunique())
    print("Films:", ratings["movie_id"].nunique())