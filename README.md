# Simple Linear Regression from Scratch

The simplest possible example of machine learning: a program that looks
at some data, and *learns* a straight-line rule that fits it — without
using any machine learning library. Every calculation is written out in
plain Python so you can trace exactly what "learning" means here.

## The problem

`data.csv` contains 10 made-up students, each with:

- `hours_studied` — how many hours they studied
- `exam_score` — the mark they got

| hours_studied | exam_score |
|---|---|
| 1 | 52 |
| 2 | 55 |
| 3 | 61 |
| ... | ... |
| 10 | 90 |

The goal: teach the computer to predict a student's exam score from
their study hours, **without hardcoding the relationship ourselves**.
Instead, the program figures it out from the data.

## The model: a straight line

We assume exam score and hours studied are roughly related by a straight
line:

```
exam_score = m * hours_studied + b
```

- `m` (the **slope**) — how many extra points one more hour of study is
  worth
- `b` (the **intercept**) — the baseline score at zero hours studied

"Training" the model just means **finding good values for `m` and
`b`**. That's it — that's the entire machine learning part. There's no
magic, just search.

## How the computer finds `m` and `b`: gradient descent

1. **Start dumb.** The program starts with `m = 0` and `b = 0` — a flat
   line predicting a score of 0 for everyone. This is obviously wrong.

2. **Measure how wrong it is.** For every student, compare the line's
   prediction to their real score, square the difference (so it's
   always positive and big mistakes count more), and average all of
   those squared differences. This single number is called the **mean
   squared error**. The whole aim of training is to make this number as
   small as possible.

3. **Work out which direction reduces the error.** Calculus gives us a
   direct way to answer "if I nudge `m` up slightly, does the error get
   better or worse? What about `b`?" This is called the **gradient**,
   and it's calculated in `gradient_descent_step()` in
   `linear_regression.py`.

4. **Take a small step in that direction.** Adjust `m` and `b` a little
   bit — how big a step is controlled by the `learning_rate`. Too big
   and it overshoots; too small and it takes forever.

5. **Repeat.** Steps 2-4 happen once per "epoch". The code runs 1,000
   epochs. Each time, the line gets a little more accurate. You can
   watch this happen in the printed output — the `mean_squared_error`
   value keeps shrinking as `m` and `b` settle toward their best
   values.

6. **Done.** After 1,000 epochs, the model has learned something close
   to `exam_score ≈ 4.3 * hours_studied + 46.8`, and can predict a score
   for an hours value it has never seen before (the script tries 6.5
   hours as an example).

This is, in essence, exactly what larger machine learning models do —
neural networks included. They start with (effectively) random
parameters, measure how wrong their predictions are with some error
function, calculate a gradient, and take a step to reduce the error.
The difference is scale: instead of 2 parameters (`m` and `b`) trained
on 10 data points, a large model might have billions of parameters
trained on billions of data points. The core loop — **predict, measure
error, compute gradient, adjust, repeat** — is identical.

## Project structure

```
simple-ml-example/
├── README.md              This file
├── requirements.txt        Python dependencies (none required)
├── .gitignore
├── data.csv                 The training data (10 students)
└── linear_regression.py    The model, training loop, and a runnable demo
```

## Setup and running instructions

### 1. Prerequisites

You only need Python 3 installed (no other libraries). Check you have
it by running:

```bash
python3 --version
```

If that fails, install Python 3 from https://www.python.org/downloads/
first.

### 2. Get the code

If you're cloning this from a Git repository:

```bash
git clone <your-repo-url>
cd simple-ml-example
```

If you were given the folder directly, just open a terminal in it.

### 3. (Optional) Create a virtual environment

Not required for this project since it has no external dependencies,
but it's good practice:

```bash
python3 -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

This will effectively do nothing here, since the project uses only
Python's built-in `csv` module — that's the point of the exercise. The
file is included anyway because it's standard practice for any Python
project.

### 5. Run it

```bash
python3 linear_regression.py
```

You should see output like:

```
Training a simple linear regression model from scratch...

Epoch     1: m=8.4880, b=1.4160, mean_squared_error=664.4707
Epoch   100: m=8.5717, b=17.3269, mean_squared_error=195.1550
...
Epoch  1000: m=4.3405, b=46.7840, mean_squared_error=0.5750

Training complete.
Learned relationship: exam_score = 4.34 * hours_studied + 46.78

Try it on a value that was NOT in the training data:
  Predicted exam score for 6.5 hours studied: 75.00
```

### 6. Experiment (optional, but useful for understanding)

Open `linear_regression.py` and try:

- Changing `learning_rate` in the `train(...)` call at the bottom of
  the file (try `0.001` or `0.05`) and see how it affects how quickly
  (or whether) the error shrinks.
- Changing `epochs` to a smaller number like `10` and see how much
  worse the final prediction is — this shows the model mid-training,
  before it's had time to learn.
- Editing `data.csv` to add your own rows and re-running the script.
- Changing `test_hours` near the bottom to predict a score for a
  different number of hours.

## Why this counts as "machine learning"

It's easy to mistake this for just fitting a line, but the defining
feature of machine learning is that **the parameters are learned from
data through an iterative optimisation process, rather than being set
by hand**. Nobody told the program that `m` should be about 4.3 — it
discovered that by repeatedly checking its own error and correcting
itself. That loop of predict → measure error → adjust → repeat is the
foundation that far more complex models (decision trees, neural
networks, large language models) are built on top of.
