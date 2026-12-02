# tic-tac-toe

A small neural network that learns to play tic-tac-toe by playing against itself (reinforcement learning, no dataset).

## How it works

- the board is 9 numbers: 1 - X, -1 - O, 0 - empty
- MLP 9 -> 18 -> 18 -> 9 gives a value for every square, the bot picks the best free one
- while training, the model plays both sides. With probability 0.2 it makes a random move, so it tries new things
- after the game every move gets a target: +1 for the winner, -1 for the loser, 0 for a draw,
  discounted for earlier moves (the first moves affect the result less than the last ones)

## Usage

```
pip install torch
python main.py
```

`1` - train (100 x 100 games), `2` - play against it. You are O, squares are numbered 1-9:

```text
1 2 3
4 5 6
7 8 9
```
