import torch
from torch import nn

class SASRec(nn.Module):
    def __init__(self, num_films, size, length):
        super().__init__()
        self.film_table = nn.Embedding(num_films + 1, size, padding_idx=0)
        self.position_table = nn.Embedding(length, size)
        self.make_query = nn.Linear(size, size)
        self.make_key = nn.Linear(size, size)
        self.make_value = nn.Linear(size, size)
        nn.init.normal_(self.film_table.weight, std=0.02)
        nn.init.normal_(self.position_table.weight, std=0.02)
        self.linear1 = nn.Linear(size, size)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(size, size)
        self.dropout = nn.Dropout(0.2)
        self.gate = nn.Parameter(torch.zeros(1))
    
    def forward(self, films):
        positions = torch.arange(len(films))
        result = self.film_table(films) + self.position_table(positions)
        result = self.dropout(result)
        query = self.make_query(result)
        key = self.make_key(result)
        value = self.make_value(result)
        scores = query @ key.T
        
        later = torch.triu(torch.ones(len(films), len(films)), diagonal=1).bool()
        scores = scores.masked_fill(later, float("-inf"))
        
        attention = torch.softmax(scores / query.shape[1] ** 0.5, dim=-1)
        output = attention @ value + self.gate * result

        improved = self.linear1(output)
        improved = self.relu(improved)
        improved = self.linear2(improved)
        improved = self.dropout(improved)
        
        output = output + improved
        return output @ self.film_table.weight.T
    
    

if __name__ == "__main__":
    model = SASRec(num_films=3706, size=50, length=50)
    print(model(torch.tensor([5, 6, 7])).shape)