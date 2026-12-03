"""Plot the fitted Iris models without fitting or changing their parameters."""

import numpy as np
from matplotlib.colors import Normalize, to_rgba
from matplotlib.patches import Patch


SPECIES = ("setosa", "versicolor", "virginica")
SPECIES_COLORS = ("#2876A5", "#C66814", "#80499C")
PROBABILITY_LEVELS = np.linspace(0, 1, 11)


# Task #1: 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    ax.contourf(
        xx, yy, region, levels=np.arange(len(SPECIES) + 1) - 0.5,
        colors=[to_rgba(color, 0.22) for color in SPECIES_COLORS],
    )
    for label, (species, color) in enumerate(zip(SPECIES, SPECIES_COLORS)):
        points = X[y == label]
        ax.scatter(
            points[:, 0], points[:, 1], color=color, edgecolors="white",
            linewidths=0.6, s=32, label=species, zorder=3,
        )
    ax.set(
        xlabel="Petal length (cm)", ylabel="Petal width (cm)",
        xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),
    )
    ax.legend(loc="upper left", title="Observed species")


# Task #1: one probability map per species
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    for column, (ax, species) in enumerate(zip(np.ravel(axes), class_names)):
        contours = ax.contourf(
            xx, yy, probabilities[..., column], levels=PROBABILITY_LEVELS,
            cmap="viridis", vmin=0, vmax=1,
        )
        ax.set(
            title=species.capitalize(), xlabel="Petal length (cm)",
            ylabel="Petal width (cm)", xlim=(xx.min(), xx.max()),
            ylim=(yy.min(), yy.max()),
        )
        ax.figure.colorbar(
            contours, ax=ax, ticks=PROBABILITY_LEVELS[::2], label=f"P({species})",
        )


def _set_3d_axes(ax, X):
    lower = X.min(axis=0)
    upper = X.max(axis=0)
    padding = 0.06 * (upper - lower)
    lower, upper = lower - padding, upper + padding
    ax.set(
        xlabel="Sepal width (cm)", ylabel="Petal length (cm)", zlabel="Petal width (cm)",
        xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
        zlim=(lower[2], upper[2]),
    )
    ax.view_init(elev=24, azim=-55)
    return lower, upper


def _plot_observed_3d(ax, X, y):
    for label, marker in ((1, "o"), (2, "^")):
        ax.scatter(
            *X[y == label].T, color=SPECIES_COLORS[label], marker=marker,
            edgecolors="white", linewidths=0.7, s=34, depthshade=False,
            label=SPECIES[label], zorder=3,
        )


# Task #2: binary decision plane
def plot_boundary_3d(ax, model, X, y):
    lower, upper = _set_3d_axes(ax, X)
    weights = model.coef_[0]

    # Solve w @ x + b = 0 along the axis with the largest absolute weight.
    solved = np.argmax(np.abs(weights))
    first, second = [axis for axis in range(3) if axis != solved]
    plane = [None] * 3
    plane[first], plane[second] = np.meshgrid(
        np.linspace(lower[first], upper[first], 51),
        np.linspace(lower[second], upper[second], 51),
    )
    values = -(
        weights[first] * plane[first] + weights[second] * plane[second] + model.intercept_[0]
    ) / weights[solved]
    plane[solved] = np.where((lower[solved] <= values) & (values <= upper[solved]), values, np.nan)

    plane_color = "#56717E"
    ax.plot_surface(*plane, color=plane_color, alpha=0.36, shade=False, zorder=1)
    _plot_observed_3d(ax, X, y)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor=plane_color, alpha=0.36, label="P(virginica) = 0.5"))
    ax.legend(handles=handles, loc="upper left")
    ax.set_title("Binary logistic regression · Decision plane")


# Task #3: a 3D grid of synthetic probes
def plot_probability_3d(ax, model, X, y):
    lower, upper = _set_3d_axes(ax, X)
    axes = [np.linspace(start, end, n) for start, end, n in zip(lower, upper, (11, 15, 11))]
    mesh = np.meshgrid(*axes, indexing="ij")
    probes = np.column_stack([coordinate.ravel() for coordinate in mesh])
    virginica_column = np.flatnonzero(model.classes_ == 2)[0]
    probability = model.predict_proba(probes)[:, virginica_column]
    points = ax.scatter(
        *probes.T, c=probability, cmap="viridis", norm=Normalize(0, 1),
        s=7, edgecolors="none", depthshade=False, zorder=1,
    )
    ax.figure.colorbar(points, ax=ax, ticks=PROBABILITY_LEVELS[::2],
                       shrink=0.68, pad=0.12, label="P(virginica)")
    _plot_observed_3d(ax, X, y)
    ax.legend(loc="upper left", title="Observed species")
    ax.set_title("Binary logistic regression · 3D probability probes")


# Task #4: replay a saved linear classifier
def draw_frame(ax, state, grid, shape, X, y, *, scaler=None):
    """Draw a saved (weights, bias) pair on the petal measurement grid."""
    weights, bias = state
    inputs = scaler.transform(grid) if scaler is not None else grid
    region = (inputs @ weights + bias).argmax(axis=1).reshape(shape)
    xx, yy = grid.T.reshape(2, *shape)
    ax.clear()
    plot_regions(ax, xx, yy, region, X, y)
