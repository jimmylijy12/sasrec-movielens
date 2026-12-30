from collections import Counter
import math

from data import load_ratings, build_sequences, split_all

ratings = load_ratings("data/ml-1m/ratings.dat")
sequences = build_sequences(ratings)
train, val, test = split_all(sequences)

counts = Counter()
for films in train.values():
    counts.update(films)

popular = [film for film, count in counts.most_common()]

hits = 0
points = 0
for user, film in test.items():
    seen = set(train[user] + [val[user]])
    top10 = []
    for candidate in popular:
        if candidate not in seen:
            top10.append(candidate)
        if len(top10) == 10:
            break
    if film in top10:
        hits += 1
        place = top10.index(film) + 1
        points += 1 / math.log2(place + 1)

print("Hits:", hits)
print("HR@10:", hits / len(test))
print("NDCG@10:", points / len(test))