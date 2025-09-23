import matplotlib.pyplot as plt
import seaborn as sns

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_xg_comparison(y_true, y_pred, figsize=(8, 6)):
    """
    Plot StatsBomb xG and predicted xG for each shot with different colors.

    Parameters
    ----------
    y_true : pd.Series or array-like
        StatsBomb xG values.
    y_pred : pd.Series or array-like
        Predicted xG values.
    figsize : tuple, default (8,6)
        Figure size.
    """
    plt.figure(figsize=figsize)
    
    # Prepare a DataFrame for easier plotting
    df = pd.DataFrame({
        "StatsBomb xG": y_true,
        "Predicted xG": y_pred
    })
    
    # Scatterplot for StatsBomb xG
    sns.scatterplot(x=df.index, y="StatsBomb xG", data=df, color="blue", label="StatsBomb xG", alpha=0.6)
    # Scatterplot for Predicted xG
    sns.scatterplot(x=df.index, y="Predicted xG", data=df, color="orange", label="Predicted xG", alpha=0.6)

    plt.xlabel("Shot index", fontsize=12)
    plt.ylabel("xG value", fontsize=12)
    plt.title("StatsBomb xG vs Predicted xG", fontsize=14, fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.show()