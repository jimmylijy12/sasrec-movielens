import torch
from torch import nn

from data import load_ratings, build_sequences, number_films, split_all
from model import SASRec
from evaluate import evaluate


ratings = load_ratings("data/ml-1m/ratings.dat")
sequences = build_sequences(ratings)
train, val, test = split_all(sequences)
film_numbers = number_films(ratings)

model = SASRec(num_films=len(film_numbers), size=50, length=50)
model.load_state_dict(torch.load("sasrec_gate.pt"))

# start the testing
model.eval()
print("Validation check:")
evaluate(model, train, val, film_numbers)

# combine train and val
histories = {}
for user, film in val.items():
    histories[user] = train[user] + [film]

print("Test check:")
evaluate(model, histories, test, film_numbers)


