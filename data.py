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

def number_films(ratings):
    """Return the number of unique films in the ratings DataFrame."""
    films = sorted(ratings["movie_id"].unique())
    
    film_numbers = {}
    number = 1
    for film in films:
        film_numbers[film] = number
        number += 1

    return film_numbers

def pad(films, length):
    """Pad a list of films with zeros to a given length."""
    films = films[-length:]
    zeros = [0] * (length - len(films))
    return zeros + films

def make_pair(films, length):
    """Make a pair of (input, target) from a list of films."""
    inputs = pad(films[:-1], length)
    targets = pad(films[1:], length)
    return inputs, targets

if __name__ == "__main__":
    ratings = load_ratings("data/ml-1m/ratings.dat")
    print(ratings.head(10))
    print(len(ratings))
    film_numbers = number_films(ratings)
    print("Films numbered:", len(film_numbers))
    print("Film 3186 is now number:", film_numbers[3186])