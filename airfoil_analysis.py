"""
Airfoil self-noise: exploratory analysis and regression
=======================================================
Analyses the NASA airfoil self-noise wind-tunnel dataset (NACA 0012 blade
sections tested in an anechoic wind tunnel at various speeds and angles of
attack), available from the UCI Machine Learning Repository:

    https://archive.ics.uci.edu/dataset/291/airfoil+self+noise

Download the file `airfoil_self_noise.dat` and place it in the same folder
as this script (or pass its path as the first argument).

Columns (tab-separated, no header)
----------------------------------
 1  frequency                        [Hz]
 2  angle of attack                  [deg]
 3  chord length                     [m]
 4  free-stream velocity             [m/s]
 5  suction-side displacement thickness [m]
 6  scaled sound pressure level      [dB]   <- target

What the script does
--------------------
1. Loads and checks the data
2. Summarises variables and plots correlations
3. Fits the physical velocity scaling SPL ~ a + b*log10(U) and compares
   the fitted exponent with the classical trailing-edge-noise U^5 law
   (b = 50 dB per decade of velocity)
4. Compares a linear model and a random forest with cross-validation

Run:  python airfoil_analysis.py [path/to/airfoil_self_noise.dat]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLUMNS = ["frequency_Hz", "angle_of_attack_deg", "chord_m",
           "velocity_m_s", "suction_thickness_m", "SPL_dB"]
TARGET = "SPL_dB"


def load(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    if df.isna().any().any():
        raise ValueError("Dataset contains missing values")
    if df.shape[1] != 6:
        raise ValueError(f"Expected 6 columns, found {df.shape[1]}")
    return df


def plot_overview(df):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.ravel(), COLUMNS):
        ax.hist(df[col], bins=30, color="#4C72B0", edgecolor="white")
        ax.set_xlabel(col)
        ax.set_ylabel("count")
    fig.suptitle("Distributions of measured variables")
    fig.tight_layout()
    fig.savefig("fig1_distributions.png", dpi=200)
    plt.close(fig)

    corr = df.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(COLUMNS)), COLUMNS, rotation=45, ha="right")
    ax.set_yticks(range(len(COLUMNS)), COLUMNS)
    for i in range(len(COLUMNS)):
        for j in range(len(COLUMNS)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    fig.savefig("fig2_correlation.png", dpi=200)
    plt.close(fig)
    return corr


def velocity_scaling(df):
    """Fit SPL = a + b*log10(U) and report the exponent."""
    x = np.log10(df["velocity_m_s"])
    res = stats.linregress(x, df[TARGET])

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.scatter(df["velocity_m_s"], df[TARGET], s=8, alpha=0.4, label="Measurements")
    u = np.linspace(df["velocity_m_s"].min(), df["velocity_m_s"].max(), 200)
    ax.plot(u, res.intercept + res.slope * np.log10(u), "r-",
            label=f"Fit: slope = {res.slope:.1f} dB/decade")
    ax.set(xlabel="Free-stream velocity [m/s]", ylabel="Scaled SPL [dB]",
           title="Sound pressure level vs free-stream velocity")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig3_velocity_scaling.png", dpi=200)
    plt.close(fig)
    return res


def compare_models(df):
    X, y = df[COLUMNS[:-1]], df[TARGET]
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    models = {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1),
    }
    out = {}
    for name, model in models.items():
        r2 = cross_val_score(model, X, y, cv=cv, scoring="r2")
        rmse = -cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
        out[name] = (r2.mean(), r2.std(), rmse.mean())

    rf = models["Random forest"].fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=COLUMNS[:-1]).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot.barh(ax=ax, color="#55A868")
    ax.set(xlabel="Importance", title="Random forest feature importance")
    fig.tight_layout()
    fig.savefig("fig4_feature_importance.png", dpi=200)
    plt.close(fig)
    return out, imp


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("airfoil_self_noise.dat")
    if not path.exists():
        sys.exit(f"File not found: {path}\nDownload it from "
                 "https://archive.ics.uci.edu/dataset/291/airfoil+self+noise")

    df = load(path)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns\n")
    print(df.describe().round(3).to_string(), "\n")

    corr = plot_overview(df)
    print("Correlation of each variable with SPL:")
    print(corr[TARGET].drop(TARGET).round(3).to_string(), "\n")

    res = velocity_scaling(df)
    print(f"Velocity scaling: SPL = {res.intercept:.1f} + {res.slope:.1f} * log10(U)  "
          f"(R^2 = {res.rvalue**2:.3f})")
    print("Classical trailing-edge-noise scaling (U^5) would give 50 dB/decade.\n")

    results, imp = compare_models(df)
    print("5-fold cross-validation:")
    for name, (r2, r2sd, rmse) in results.items():
        print(f"  {name:<18} R^2 = {r2:.3f} +/- {r2sd:.3f}   RMSE = {rmse:.2f} dB")
    print("\nRandom forest feature importance:")
    print(imp.sort_values(ascending=False).round(3).to_string())
    print("\nFigures saved: fig1-fig4 (.png)")


if __name__ == "__main__":
    main()
