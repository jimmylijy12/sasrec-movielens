import torch
from torch import nn

from data import load_ratings, build_sequences, split_all, number_films, make_pair
from model import SASRec
from evaluate import evaluate

ratings = load_ratings("data/ml-1m/ratings.dat")
sequences = build_sequences(ratings)
train, val, test = split_all(sequences)
film_numbers = number_films(ratings)

model = SASRec(num_films=len(film_numbers), size=50, length=50)
loss = nn.CrossEntropyLoss()
optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
best = 0
bad_epochs = 0

for epoch in range(30):
    model.train()
    count = 0
    total = 0

    for user, films in train.items():
        count += 1
        numbered = []
        for film in films:
            numbered.append(film_numbers[film])

        inputs, targets = make_pair(numbered, length=min(50, len(numbered) - 1))
        inputs = torch.tensor(inputs)
        targets = torch.tensor(targets)

        output = model(inputs)
        loss_value = loss(output, targets)
        loss_value.backward()
        optimiser.step()
        optimiser.zero_grad()
        total += loss_value.item()
        
        if count % 1000 == 0:
            print("People:", count, "Average loss:", total / 1000)
            total = 0
    model.eval()
    HR, NDCG = evaluate(model, train, val, film_numbers)
    print("Gate:", model.gate.item())
    if HR > best:
        best = HR
        bad_epochs = 0
        torch.save(model.state_dict(), "sasrec_gate.pt")
    else:
        bad_epochs += 1
        if bad_epochs >= 3:
            print("Early stopping")
            break

print("Predicted:", model(inputs).argmax(dim=1))
print("Actual:   ", targets)
accuracy = (model(inputs).argmax(dim=1) == targets).float().mean()
print("Accuracy:", accuracy.item())
print("Best HR:", best)