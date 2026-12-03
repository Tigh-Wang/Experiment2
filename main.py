"""Fit the Iris classifiers and save the figures and saved-state replay."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.ticker import PercentFormatter
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame, plot_boundary_3d, plot_probabilities, plot_probability_3d, plot_regions


def save_learning_replay(path, grid, shape, X, y, scaler):
    data_dir = Path(__file__).resolve().parent / "data"
    with np.load(data_dir / "learning_states.npz") as states:
        weights, biases = states["weights"], states["biases"]
    epochs, train_accuracy, val_accuracy = np.loadtxt(
        data_dir / "learning_history.csv", delimiter=",", skiprows=1, unpack=True,
    )

    fig, (region_ax, accuracy_ax) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    accuracy_ax.plot(epochs, train_accuracy, label="Training", color="#2876A5")
    accuracy_ax.plot(epochs, val_accuracy, label="Validation", color="#C66814")
    cursor = accuracy_ax.axvline(0, color="#59636C", linestyle="--", linewidth=1)
    current_train, = accuracy_ax.plot([], [], "o", color="#2876A5", markersize=5)
    current_val, = accuracy_ax.plot([], [], "o", color="#C66814", markersize=5)
    accuracy_ax.set(
        title="Accuracy across saved states", xlabel="Epoch", ylabel="Accuracy",
        xlim=(epochs[0] - 4, epochs[-1] + 4), ylim=(0, 1.02),
    )
    accuracy_ax.yaxis.set_major_formatter(PercentFormatter(1))
    accuracy_ax.grid(axis="y", alpha=0.25)
    accuracy_ax.legend(loc="lower right")

    def update(epoch):
        draw_frame(region_ax, (weights[epoch], biases[epoch]), grid, shape, X, y, scaler=scaler)
        region_ax.set_title(f"Decision regions · Epoch {epoch}")
        cursor.set_xdata([epoch, epoch])
        current_train.set_data([epoch], [train_accuracy[epoch]])
        current_val.set_data([epoch], [val_accuracy[epoch]])

    # Use denser sampling early in training and always include the final saved state.
    early_epochs = np.arange(min(21, len(weights)))
    later_epochs = np.arange(25, len(weights), 5)
    frames = np.unique(np.concatenate((early_epochs, later_epochs, [len(weights) - 1])))
    animation = FuncAnimation(fig, update, frames=frames)
    try:
        animation.save(path, writer=PillowWriter(fps=8), dpi=100)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--completed", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42,
    )
    scaler = StandardScaler().fit(X[train])
    X_train = scaler.transform(X[train])
    X_val = scaler.transform(X[val])
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    scaled_grid = scaler.transform(grid)

    models = [
        ("logistic", "Logistic regression", LogisticRegression(max_iter=500)),
        ("forest", "Random forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
    jobs = []
    for name, title, model in models:
        model.fit(X_train, y[train])
        probability = model.predict_proba(scaled_grid)
        region = model.classes_[probability.argmax(axis=1)].reshape(xx.shape)
        layers = probability.reshape(*xx.shape, -1)
        class_names = iris.target_names[model.classes_]
        print(name, "validation accuracy", model.score(X_val, y[val]))

        jobs.extend([
            (f"{name}_regions", f"{title} · Decision regions", "2d",
             lambda ax, r=region: plot_regions(ax, xx, yy, r, X, y)),
            (f"{name}_probabilities", f"{title} · Class probabilities", "panels",
             lambda axes, p=layers, names=class_names: plot_probabilities(axes, xx, yy, p, names)),
        ])

    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    jobs.extend([
        ("boundary_3d", None, "3d", lambda ax: plot_boundary_3d(ax, model3, X3, y3)),
        ("probability_3d", None, "3d", lambda ax: plot_probability_3d(ax, model3, X3, y3)),
    ])

    unfinished = 0
    for name, title, kind, draw in jobs:
        if kind == "panels":
            fig, ax = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
            fig.suptitle(title)
        elif kind == "3d":
            fig = plt.figure(figsize=(9, 6), layout="constrained")
            ax = fig.add_subplot(projection="3d", computed_zorder=False)
        else:
            fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
            ax.set_title(title)
        try:
            draw(ax)
            fig.savefig(args.out / f"{name}.png", dpi=160)
            print("SAVED", name)
        except NotImplementedError as exc:
            unfinished += 1
            print("TODO", exc)
        finally:
            plt.close(fig)

    replay_path = args.out / "learning_replay.gif"
    save_learning_replay(replay_path, grid, xx.shape, X, y, scaler)
    print("SAVED", replay_path.name)
    print("Unfinished plotting calls:", unfinished)
    raise SystemExit(1 if args.completed and unfinished else 0)


if __name__ == "__main__":
    main()
