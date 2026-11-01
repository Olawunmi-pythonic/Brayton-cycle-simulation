# Airfoil Self-Noise: Wind-Tunnel Data Analysis

Exploratory analysis and regression on the NASA airfoil self-noise dataset
(NACA 0012 sections tested in an anechoic wind tunnel), from the UCI repository:
https://archive.ics.uci.edu/dataset/291/airfoil+self+noise

## Setup
1. Download `airfoil_self_noise.dat` from the link above into this folder.
2. Install dependencies and run:

       pip install numpy pandas scipy scikit-learn matplotlib
       python airfoil_analysis.py

## What it does
- Checks and summarises the data, plots distributions and a correlation matrix
- Fits SPL = a + b*log10(U) and compares the fitted slope with the classical
  trailing-edge-noise U^5 law (50 dB per decade)
- Compares linear regression and random forest with 5-fold cross-validation
- Reports feature importance

## Results
Add your own results here after running it on the real dataset (fitted slope,
R^2, RMSE, most important variables) and a sentence on what they mean physically.
