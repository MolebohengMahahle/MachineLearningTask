#!/usr/bin/env python3
"""
linear_regression.py
---------------------
A from-scratch implementation of simple linear regression, trained using
gradient descent. No machine learning libraries (e.g. scikit-learn) are
used here on purpose -- the whole point of this file is that you can read
every line and see exactly what "learning" means in this context.

The model learns the relationship:

    exam_score = m * hours_studied + b

by repeatedly adjusting m (slope) and b (intercept) to reduce the error
between its predictions and the real exam scores in data.csv.
"""

import csv


def load_data(path):
    """Read hours_studied and exam_score columns from a CSV file."""
    x_values = []
    y_values = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x_values.append(float(row["hours_studied"]))
            y_values.append(float(row["exam_score"]))
    return x_values, y_values


def predict(x, m, b):
    """The model itself: a straight line, y = m*x + b."""
    return m * x + b


def mean_squared_error(x_values, y_values, m, b):
    """
    A single number that tells us how wrong the current line is.
    For each point, we measure the gap between the real value and the
    model's prediction, square it (so positive and negative errors don't
    cancel out, and big errors are punished more), then average all of
    those squared gaps together.
    """
    total_error = 0.0
    n = len(x_values)
    for x, y_actual in zip(x_values, y_values):
        y_predicted = predict(x, m, b)
        total_error += (y_actual - y_predicted) ** 2
    return total_error / n


def gradient_descent_step(x_values, y_values, m, b, learning_rate):
    """
    One step of learning.

    Calculus tells us the *direction* to move m and b in order to reduce
    the mean squared error fastest -- this is the "gradient". We nudge m
    and b a small amount (controlled by learning_rate) in that direction.
    Do this enough times and the line settles into the best fit for the
    data.
    """
    n = len(x_values)
    m_gradient = 0.0
    b_gradient = 0.0

    for x, y_actual in zip(x_values, y_values):
        y_predicted = predict(x, m, b)
        error = y_predicted - y_actual
        m_gradient += (2 / n) * error * x
        b_gradient += (2 / n) * error

    new_m = m - learning_rate * m_gradient
    new_b = b - learning_rate * b_gradient
    return new_m, new_b


def train(x_values, y_values, learning_rate=0.01, epochs=1000, log_every=100):
    """
    Train the model by repeatedly applying gradient descent steps.
    One full pass over the data is called an "epoch".
    """
    m, b = 0.0, 0.0  # start with a flat, useless line: exam_score = 0

    for epoch in range(1, epochs + 1):
        m, b = gradient_descent_step(x_values, y_values, m, b, learning_rate)

        if epoch % log_every == 0 or epoch == 1:
            error = mean_squared_error(x_values, y_values, m, b)
            print(f"Epoch {epoch:>5}: m={m:.4f}, b={b:.4f}, mean_squared_error={error:.4f}")

    return m, b


if __name__ == "__main__":
    x_values, y_values = load_data("data.csv")

    print("Training a simple linear regression model from scratch...\n")
    m, b = train(x_values, y_values, learning_rate=0.01, epochs=1000, log_every=100)

    print("\nTraining complete.")
    print(f"Learned relationship: exam_score = {m:.2f} * hours_studied + {b:.2f}\n")

    print("Try it on a value that was NOT in the training data:")
    test_hours = 6.5
    prediction = predict(test_hours, m, b)
    print(f"  Predicted exam score for {test_hours} hours studied: {prediction:.2f}")
