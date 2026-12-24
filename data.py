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

def build_sequences(ratings):
    return ratings.groupby("user_id")["movie_id"].apply(list)

def split_sequence(films):
    """split one person's films into training, validation and test."""
    train = films[:-2]
    val = films[-2]
    test = films[-1]
    return train, val, test

def split_all(sequences):
    train = {}
    val = {}
    test = {}
    for user, films in sequences.items():
        train[user], val[user], test[user] = split_sequence(films)
    return train, val, test

if __name__ == "__main__":
    ratings = load_ratings("data/ml-1m/ratings.dat")
    print(ratings.head(10))
    print(len(ratings))
    print("Users:", ratings["user_id"].nunique())
    print("Films:", ratings["movie_id"].nunique())
    sequences = build_sequences(ratings)
    print("Number of lists:", len(sequences))
    print("Person 1:", sequences[1])
    train, val, test = split_all(sequences)
    print("Training films in total:", sum(len(films) for films in train.values()))
    print("People in the test:", len(test))
    print("Person 1's test film:", test[1])
    