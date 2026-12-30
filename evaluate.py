from collections import Counter
import math
import torch
from torch import nn

from data import load_ratings, build_sequences, number_films, split_all
from model import SASRec     

def evaluate(model, histories, answers, film_numbers):
    hits = 0
    points = 0

    with torch.no_grad():
        for user, answer in answers.items():
            numbered = []
            for film in histories[user]:
                numbered.append(film_numbers[film])

            scores = model(torch.tensor(numbered[-50:]))[-1]
            scores[numbered] = float("-inf")
            scores[0] = float("-inf")
            top10 = scores.topk(10).indices.tolist()

            answer = film_numbers[answer]
            if answer in top10:
                hits += 1
                place = top10.index(answer) + 1
                points += 1 / math.log2(place + 1)
        
    print("Hits:", hits)
    print("HR@10:", hits / len(answers))
    print("NDCG@10:", points / len(answers))
    return hits / len(answers), points / len(answers)


if __name__ == "__main__":
    ratings = load_ratings("data/ml-1m/ratings.dat")
    sequences = build_sequences(ratings)
    train, val, test = split_all(sequences)
    film_numbers = number_films(ratings)

    model = SASRec(num_films=len(film_numbers), size=50, length=50)
    model.load_state_dict(torch.load("sasrec.pt"))
    evaluate(model, train, val, film_numbers)