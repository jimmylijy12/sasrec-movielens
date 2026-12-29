import torch

names = ["horror 1", "horror 2", "horror 3", "Toy Story", "A Bug's Life", "Aladdin", "war"]
table = torch.tensor([
    [-0.7, 0.9], [-0.6, 0.8], [-0.65, 0.85],
    [0.9, 0.1], [0.8, 0.2], [0.9, 0.2], [0.1, -0.5],
])

watched = [0, 3, 4]        # horror 1, Toy Story, A Bug's Life

# 1. understand the person, using watched movies
result = table[watched]
attention = torch.softmax(result @ result.T, dim=1)
output = attention @ result
summary = output[-1]

# 2. compare with every movie, but only show the unwatched ones
film_scores = table @ summary
for i in range(len(names)):
    if i not in watched:
        print(names[i], round(film_scores[i].item(), 2))