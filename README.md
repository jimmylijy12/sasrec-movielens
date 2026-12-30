# SASRec on MovieLens-1M

A small transformer-style recommender, built from scratch in PyTorch. Given the movies someone has watched, in order, it scores all 3,706 movies and recommends the 10 they are most likely to watch next.

It is a simplified version of SASRec ([Kang and McAuley, 2018](https://arxiv.org/abs/1808.09781)). I built it one part at a time and measured what each part added.

## Results

Scores on the test set, which I used only once, after all the design decisions were made:

| Model | HR@10 | NDCG@10 |
|---|---|---|
| Popularity baseline | 0.0369 | 0.0180 |
| **This model** | **0.2533** | **0.1417** |

- **HR@10**: how often the movie the person really watched next is in the top 10.
- **NDCG@10**: the same, but a higher place in the top 10 earns more.

Each movie is ranked against the whole catalogue, leaving out movies the person has already seen. The original paper ranks against 100 random movies, which is much easier, so its scores can't be compared with these.

## How it works

1. Each movie is turned into 50 learned numbers (an embedding), plus 50 for its position in the history.
2. Self-attention blends the history into one description of the person. A mask stops it looking at later movies.
3. A feed-forward layer looks for patterns in that description.
4. The description is compared with every movie's embedding to give each one a score.

The model has about 200,000 weights and is trained with cross-entropy loss and Adam.

**Data split:** for each person, the last movie is the test answer, the second last is the validation answer, and the rest are for training.

## What each part added

I changed one thing at a time and compared the best validation scores:

| Model | HR@10 | NDCG@10 |
|---|---|---|
| Popularity baseline | 0.0427 | 0.0206 |
| One attention layer | 0.2245 | 0.1217 |
| + smaller starting weights | 0.2475 | 0.1374 |
| + feed-forward layer | 0.2540 | 0.1382 |
| + dropout (0.2) | 0.2636 | 0.1431 |
| + residual connection around attention | 0.2745 | 0.1498 |
| + learned gate on that residual | 0.2805 | 0.1517 |

## Two questions I tested

**Does a residual connection matter in a model this small?**
I doubted it, so I removed the one around the feed-forward layer. The best score was about the same (HR@10 of 0.260 against 0.264), but it took 22 epochs to get there instead of 12. Here it helped the speed of training more than the final score.

**Should the most recent movie always count for more?**
The residual around attention adds the current movie's embedding to the description in full. I didn't want to assume that was right, so I multiplied it by a gate: a single learned weight, starting at 0. The gate rose to 0.65 and then fell to 0.26, so the model used some of the current movie, but less than the full amount. The gated model scored highest, but it also trained for longer (30 epochs against 17), so I can't say that the gate itself caused the improvement.

## Limits

- Each version was trained once, so small differences between them could be chance.
- The model uses one attention block and the last 50 movies. The paper uses two blocks, layer normalisation and the last 200 movies for this dataset.
- It trains on one person at a time, without batching, which is slow.
- MovieLens records when people rated movies, which isn't always when they watched them.

**Next:** when someone watches something out of character, does the model still know who they are?

## Running it

1. Install the packages: `pip install torch pandas`
2. Download [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) and unzip it so that `data/ml-1m/ratings.dat` exists.
3. Run:

```
python baseline.py    # popularity baseline, on the test set
python train.py       # trains the model and saves the best epoch
python test.py        # scores the saved model on validation and test
```

| File | What it does |
|---|---|
| `data.py` | loads the ratings, builds each person's history and splits it |
| `baseline.py` | popularity baseline |
| `model.py` | the model |
| `train.py` | training loop with early stopping |
| `evaluate.py` | HR@10 and NDCG@10 |
| `test.py` | final test score |
