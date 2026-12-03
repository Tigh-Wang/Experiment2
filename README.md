# Project 2 · Classifier visualization

This project uses Matplotlib to show what fitted classifiers predict on the Iris dataset. `main.py` prepares the data, fits the models and calls the four plotting functions and the saved-state replay in `tasks.py`.

The four task links below open the original pages from the lecture. Iris is included with scikit-learn.

| Section | Lecture pages                                  |
| --- |------------------------------------------------|
| Task #1 · Compare classifiers | 15–21                                          |
| Task #2 · Draw a 3D boundary | 22–24                                          |
| Task #3 · Draw 3D probabilities | 25; page 26 shows an optional overlay          |
| Task #4 · Explain an extension | 27–29; page 26 gives another extension example |
| Checks and submission | 30                                             |

## Project files

| Path | Purpose |
| --- | --- |
| `main.py` | Load Iris, split and scale the data, fit the models, and save the figures and animation. |
| `tasks.py` | Draw the 2D regions, species probabilities, 3D decision plane, 3D probes, and saved-state frames. |
| `data/learning_states.npz` | Saved weights and biases for epochs 0–300. |
| `data/learning_history.csv` | Training and validation accuracy at each saved epoch. |
| `requirements.txt` | Python dependencies for running the project. |
| `task-sources/` | Original lecture instructions for Tasks 1–4. |

## Run the project

From the directory containing `main.py` and `requirements.txt`, run:

```bash
python -m pip install -r requirements.txt
python main.py --completed
```

A successful run prints `Unfinished plotting calls: 0` and writes six PNG files and `learning_replay.gif` to `outputs/`. To choose another directory, pass `--out PATH`. Iris is bundled with scikit-learn. Keep both course data files in `data/` beside `main.py` to generate the replay.

## Task #1

Compare **at least two classifiers** for three species using two features. The starter supplies logistic regression and random forest. Keep the same training/validation split, feature coordinates and plotting limits when comparing them.

The inputs are petal length `x₃` and petal width `x₄`, in centimeters. `X[:, 0]` contains petal length and `X[:, 1]` contains petal width. The supplied stratified split uses 105 training rows and 45 validation rows. The scaler is fitted to the training rows and reused for validation and probe coordinates.

Complete these functions in `tasks.py`.

- `plot_regions(ax, xx, yy, region, X, y)` draws the predicted class regions and the observed flowers.
- `plot_probabilities(axes, xx, yy, probabilities, class_names)` draws one probability panel per species, with a common 0–1 scale and meaningful colorbars.

With the supplied pair of classifiers, the outputs are `outputs/logistic_regions.png`, `outputs/logistic_probabilities.png`, `outputs/forest_regions.png` and `outputs/forest_probabilities.png`. Compare both the visible prediction patterns and the validation results. Match probability columns to species using the model's class order.

[Lecture · slides 15–21](task-sources/Task-1.pdf) · [Open tasks.py](tasks.py)

## Task #2

Draw a 3D view of the binary classifier's decision boundary. Complete `plot_boundary_3d(ax, model, X, y)` with the observed flowers and the plane where `P(virginica) = 0.5`.

The feature order is sepal width `x₂`, petal length `x₃`, then petal width `x₄`, all in centimeters. The supplied binary model uses versicolor and virginica and is fitted to all 100 non-setosa flowers in raw units. Explain its geometry with these same three feature axes. Describe these outputs as views of the fitted model’s geometry.

The output is `outputs/boundary_3d.png`.

[Lecture · slides 22–24](task-sources/Task-2.pdf) · [Open tasks.py](tasks.py)

## Task #3

Show how the same binary classifier's probability changes throughout the three-feature space. Complete `plot_probability_3d(ax, model, X, y)`.

A colored 3D probe grid is one valid approach. Color each probe by a named species probability, label all three feature axes and use a fixed 0–1 probability scale. Probability slices may accompany the required 3D view. The binary model's `classes_` is `[1, 2]`, corresponding to versicolor and virginica, so read its probability columns in that order.

The output is `outputs/probability_3d.png`. Page 26 demonstrates an optional overlay combining the decision plane and probability probes.

[Lecture · slide 25](task-sources/Task-3.pdf) · [Open tasks.py](tasks.py) · [Read the supplied model and data pipeline](main.py)

## Task #4

Add an explained extension that helps the reader answer a question about the classifier. Examples include combining the 3D boundary and probability view, or replaying saved classifier states as an animation.

`draw_frame(ax, state, grid, shape, X, y)` is an optional hook for a saved-state extension. Choose the functions and output filenames appropriate to your own extension. Include its output and explain what you implemented and what it makes visible.

Include your extension output alongside the six core figures and identify your contribution in the report.

For a saved-state replay, use the [saved weights and biases](data/learning_states.npz) and [accuracy history](data/learning_history.csv). Each of the 301 rows in the history records one epoch. At epoch `e`, `weights[e]` has shape `(2, 3)` and `biases[e]` has shape `(3,)`. The states take standardized petal measurements in the order `[petal length, petal width]`. Use the scaler fitted on the supplied training split.

[Lecture · slides 27–29](task-sources/Task-4.pdf) · [Open tasks.py](tasks.py)

## Results

The 2D classifiers use the same 105 training flowers and 45 held-out validation flowers. Both correctly classify all 15 validation setosa flowers. Logistic regression scores **41/45 (91.1%)**, and random forest scores **43/45 (95.6%)**. The logistic regression plots show smooth probability transitions and straight separating lines. The forest plots show blocks and steps because the trees split on individual features. The two models both label the measured versicolor flower at petal length 5.0 cm and petal width 1.7 cm as virginica. The maps help locate this error near the overlap of the two species.

The 3D figures show the fitted geometry for the 100 versicolor and virginica flowers. The translucent surface represents the points where the logistic regression score is zero and both species have probability 0.5. In the probability view, small grid points are synthetic probes and their color gives the fitted virginica probability. Circles and triangles show the measured flowers.

Task 4 generates `outputs/learning_replay.gif`. Each frame uses one saved weight matrix and bias vector to predict species across the same petal measurement grid with the original training scaler. A cursor aligns the displayed epoch with the training and validation accuracy curves. The early frames show the regions moving quickly while the measured samples stay in place. By epoch 300, the saved model reaches 97.1% training accuracy and 91.1% validation accuracy.

## Report and submission

Submit your implementation (upload a whole project to GitHub), the figures for Tasks #1–3 (shown in report), the output for Task #4 and a report connecting your explanations to those figures.

A strong report (<=8 pages) explains the axes, units and colors, states the evaluation setup, compares the classifiers, discusses an overlap or error, explains the 3D views and identifies the student's contribution. A synthetic probe is a chosen model input. The 3D model uses all 100 binary samples for fitting, while the 2D comparison evaluates the held-out 45 flowers.

Assessment remains **code 30 + report 70**.
