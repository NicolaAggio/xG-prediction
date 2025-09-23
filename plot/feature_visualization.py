import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from itertools import combinations

def plot_categorical_distribution(data, column, figsize=(8, 6)):
    counts = data[column].value_counts()

    plt.figure(figsize=figsize)
    counts.plot(kind='bar', color='blue', edgecolor='black')
    plt.title(f"Distribution of '{column}'", fontsize=14, fontweight='bold')
    plt.xlabel(column, fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

def plot_multiple_categorical_distributions(data, columns, n_cols=2, figsize=(12, 8)):
    """
    Plot bar charts of categorical distributions for multiple columns in one figure.
    
    Parameters
    ----------
    data : pd.DataFrame
        The DataFrame containing the categorical columns.
    columns : list of str
        List of column names to plot.
    n_cols : int, default=2
        Number of charts per row.
    figsize : tuple
        Overall size of the figure.
    """
    n_features = len(columns)
    n_rows = -(-n_features // n_cols)  # ceiling division
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, constrained_layout=True)
    axes = axes.flatten()  # flatten in case of multiple rows
    
    for i, col in enumerate(columns):
        if col in ['is_goal', 'shot_first_time', 'has_key_pass', 'shot_open_goal', 'is_open_play', 'under_pressure', 'shot_follows_dribble']:
            mapped_feature = data[col].map({0: 'No', 1: 'Yes'})
            counts = mapped_feature.value_counts()
        else:
            counts = data[col].value_counts()
        counts.plot(kind="bar", color="blue", edgecolor="black", ax=axes[i])
        
        axes[i].set_title(f"'{col}'", fontsize=12, fontweight="bold")
        axes[i].set_xlabel(col, fontsize=10)
        axes[i].set_ylabel("Count", fontsize=10)
        axes[i].tick_params(axis='x', rotation=45)
    
    # Hide unused subplots if columns < n_rows * n_cols
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])
    
    plt.show()

def plot_response_distribution(y, figsize=(8, 6)):
    """
    Plot the distribution of a categorical response variable stored in a pandas Series.
    
    Parameters
    ----------
    y : pd.Series
        The response variable (categorical, e.g., 0/1 or class labels).
    figsize : tuple
        Size of the figure.
    """
    y_mapped = y.map({0: 'No', 1: 'Yes'})
    counts = y_mapped.value_counts()

    plt.figure(figsize=figsize)
    counts.plot(kind='bar', color='blue', edgecolor='black')
    plt.title("Distribution of 'is_goal'", fontsize=14, fontweight='bold')
    plt.xlabel("is_goal", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

def plot_categorical_vs_response(df, feature_col, mode='proportion', figsize=(10,6)):
    """
    Plot the relationship between a categorical feature and a binary response variable.
    Shows the proportion of positive outcomes per category.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the feature and response.
    feature_col : str
        Column name of the categorical feature.
    response_col : str
        Column name of the binary response variable (0/1 or bool).
    figsize : tuple
        Figure size.
    """
    if mode == 'proportion':
        # Compute counts per category for each response value
        counts = pd.crosstab(df[feature_col], df['is_goal'])
        
        # Convert to proportions
        proportions = counts.div(counts.sum(axis=1), axis=0)
        
        # Plot stacked bar chart
        proportions.plot(kind='bar', stacked=True, color=['red','green'], figsize=figsize, edgecolor='black')
        
        plt.title(f"Proportion of goals by {feature_col}", fontsize=14, fontweight='bold')
        plt.ylabel("Proportion", fontsize=12)
        plt.xlabel(feature_col, fontsize=12)
        plt.ylim(0,1)
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='is_goal', labels=['Non-goal','Goal'])
        plt.tight_layout()
        plt.show()

    elif mode == 'count':
        pd.crosstab(df[feature_col], df['is_goal']).plot(
            kind='bar', stacked=True, figsize=figsize, color=['red','green']
        )
        plt.title(f"Relationship between {feature_col} and 'is_goal'", fontsize=14, fontweight='bold')
        plt.ylabel("Count")
        plt.show()

def plot_multiple_categorical_vs_response(df, feature_cols, mode='proportion', response_col='is_goal',
                                          n_cols=2, figsize=(14, 10)):
    """
    Plot the relationship between multiple categorical features and a binary response variable.
    Each feature gets its own subplot.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the features and response.
    feature_cols : list of str
        List of categorical feature column names.
    mode : str, {'proportion','count'}, default='proportion'
        If 'proportion', plots the proportion of outcomes.
        If 'count', plots stacked counts.
    response_col : str, default='is_goal'
        Column name of the binary response variable (0/1 or bool).
    n_cols : int, default=2
        Number of plots per row.
    figsize : tuple
        Overall figure size.
    """
    n_features = len(feature_cols)
    n_rows = -(-n_features // n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, constrained_layout=True)
    axes = axes.flatten()

    for i, feature_col in enumerate(feature_cols):
        ax = axes[i]
        
        if mode == 'proportion':
            counts = pd.crosstab(df[feature_col], df[response_col])
            proportions = counts.div(counts.sum(axis=1), axis=0)
            proportions.plot(kind='bar', stacked=True, color=['lightblue','blue'], edgecolor='black', ax=ax)
            
            ax.set_ylabel("Proportion")
            ax.set_ylim(0, 1)
            ax.legend(title=response_col, labels=['Non-goal','Goal'])
            
        elif mode == 'count':
            pd.crosstab(df[feature_col], df[response_col]).plot(
                kind='bar', stacked=True, color=['lightblue','blue'], edgecolor='black', ax=ax
            )
            ax.set_ylabel("Count")
        
        ax.set_title(f"{feature_col} vs {response_col}", fontsize=12, fontweight='bold')
        ax.set_xlabel(feature_col)
        ax.tick_params(axis='x', rotation=45)

    # Remove extra empty axes
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])

    plt.show()

def plot_multiple_numerical_vs_response(df, feature_cols, response_col='is_goal',
                                        n_cols=2, figsize=(10, 6)):
    """
    Plot the relationship between multiple numerical features and a categorical response variable.
    Each feature gets its own subplot with a boxplot.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the features and response.
    feature_cols : list of str
        List of numerical feature column names.
    response_col : str, default='is_goal'
        Column name of the categorical response variable (binary or multiclass).
    n_cols : int, default=2
        Number of plots per row.
    figsize : tuple
        Overall figure size.
    """
    unique_classes = sorted(df[response_col].dropna().unique())
    if len(unique_classes) > 2:
        raise ValueError("Color scheme ['lightblue','blue'] only supports binary response variable")
    palette = {unique_classes[0]: "lightblue", unique_classes[1]: "blue"}

    n_features = len(feature_cols)
    n_rows = -(-n_features // n_cols)  

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, constrained_layout=True)
    axes = axes.flatten()

    for i, feature_col in enumerate(feature_cols):
        ax = axes[i]
        sns.boxplot(data=df, x=response_col, y=feature_col, ax=ax, palette=palette, hue=response_col, legend=False, showfliers=True)

        ax.set_title(f"{feature_col} vs {response_col}", fontsize=12, fontweight='bold')
        ax.set_xlabel(response_col)
        ax.set_ylabel(feature_col)

    # Remove extra empty axes
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.show()

def plot_categorical_heatmap(df, cat1, cat2, normalize=False, figsize=(8,6), cmap="Blues"):
    """
    Plot a heatmap of the relationship between two categorical variables.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the two categorical variables.
    cat1 : str
        Name of the first categorical variable (rows).
    cat2 : str
        Name of the second categorical variable (columns).
    normalize : bool, default False
        If True, normalize counts row-wise to show proportions.
    figsize : tuple
        Size of the figure.
    cmap : str
        Colormap for the heatmap.
    """
    # Compute contingency table
    counts = pd.crosstab(df[cat1], df[cat2])
        
    plt.figure(figsize=figsize)
    sns.heatmap(counts, annot=True, fmt=".2f" if normalize else "d", cmap=cmap, cbar=True)
    
    plt.title(f"Heatmap of {cat1} vs {cat2}", fontsize=14, fontweight='bold')
    plt.xlabel(cat2, fontsize=12)
    plt.ylabel(cat1, fontsize=12)
    plt.tight_layout()
    plt.show()

def plot_multiple_categorical_heatmaps(df, columns, mode="count", n_cols=2, figsize=(14, 10), cmap="Blues"):
    """
    Plot heatmaps of relationships between all pairs of categorical variables in 'columns'.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the categorical variables.
    columns : list of str
        List of categorical variables to compare.
    mode : {"count", "proportion"}, default "count"
        If "count", show raw counts.
        If "proportion", normalize counts row-wise to show proportions.
    n_cols : int, default=2
        Number of charts per row.
    figsize : tuple
        Overall size of the figure.
    cmap : str
        Colormap for the heatmap.
    """
    pairs = list(combinations(columns, 2))  
    n_plots = len(pairs)
    n_rows = -(-n_plots // n_cols)  # ceil division
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, constrained_layout=True)
    axes = axes.flatten()
    
    for i, (cat1, cat2) in enumerate(pairs):
        counts = pd.crosstab(df[cat1], df[cat2])
        
        if mode == "proportion":
            counts = counts.div(counts.sum(axis=1), axis=0)
            fmt, title_mode = ".2f", "Proportion"
        else:
            fmt, title_mode = "d", "Count"
        
        sns.heatmap(counts, annot=True, fmt=fmt,
                    cmap=cmap, cbar=True, ax=axes[i])
        
        axes[i].set_title(f"{title_mode}: {cat1} vs {cat2}", fontsize=12, fontweight='bold')
        axes[i].set_xlabel(cat2, fontsize=10)
        axes[i].set_ylabel(cat1, fontsize=10)
    
    # Hide unused axes
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])
    
    plt.show()

def plot_categorical_heatmaps_vs_feature(df, feature, other_features, mode="count",
                                         n_cols=2, figsize=(14, 10), cmap="Blues"):
    """
    Plot heatmaps of the relationship between one categorical feature and 
    a list of other categorical features.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the categorical variables.
    feature : str
        The main categorical feature to compare.
    other_features : list of str
        List of categorical features to compare against `feature`.
    mode : {"count", "proportion"}, default "count"
        If "count", show raw counts.
        If "proportion", normalize counts row-wise to show proportions.
    n_cols : int, default=2
        Number of charts per row.
    figsize : tuple
        Overall size of the figure.
    cmap : str
        Colormap for the heatmap.
    """
    n_plots = len(other_features)
    n_rows = -(-n_plots // n_cols)  # ceil division

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, constrained_layout=True)
    axes = axes.flatten()

    for i, cat in enumerate(other_features):
        counts = pd.crosstab(df[feature], df[cat])

        if mode == "proportion":
            counts = counts.div(counts.sum(axis=1), axis=0)
            fmt, title_mode = ".2f", "Proportion"
        else:
            fmt, title_mode = "d", "Count"

        sns.heatmap(counts, annot=True, fmt=fmt,
                    cmap=cmap, cbar=True, ax=axes[i])

        axes[i].set_title(f"{title_mode}: {feature} vs {cat}", fontsize=12, fontweight='bold')
        axes[i].set_xlabel(cat, fontsize=10)
        axes[i].set_ylabel(feature, fontsize=10)

    # Hide unused axes
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])

    plt.show()

def plot_numerical_distribution(data, column, bins=40, figsize=(10, 6)):
    """
    Plot the distribution of a numerical feature as a histogram.

    Parameters
    ----------
    data : pandas.DataFrame
        The dataframe containing your data.
    column : str
        Name of the numerical column to plot.
    bins : int, optional
        Number of bins for the histogram (default 20).
    figsize : tuple, optional
        Size of the matplotlib figure.
    """
    plt.figure(figsize=figsize)
    plt.hist(data[column].dropna(), bins=bins, color='blue', edgecolor='black')
    plt.title(f"Distribution of '{column}'", fontsize=14)
    plt.xlabel(column, fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.tight_layout()
    plt.show()

def plot_multiple_numerical_distribution(data, columns, bins=40, n_cols=2, figsize=(14, 8)):
    """
    Plot the distribution of multiple numerical features as histograms.

    Parameters
    ----------
    data : pandas.DataFrame
        The dataframe containing your data.
    columns : list of str
        List of numerical columns to plot.
    bins : int, optional
        Number of bins for the histogram (default 40).
    n_cols : int, optional
        Number of plots per row (default 2).
    figsize : tuple, optional
        Overall figure size.
    """
    n_features = len(columns)
    n_rows = -(-n_features // n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, constrained_layout=True)
    axes = axes.flatten()

    for i, col in enumerate(columns):
        axes[i].hist(data[col].dropna(), bins=bins, color='blue', edgecolor='black')
        axes[i].set_title(f"Distribution of '{col}'", fontsize=12, fontweight="bold")
        axes[i].set_xlabel(col, fontsize=10)
        axes[i].set_ylabel("Count", fontsize=10)

    # Remove unused axes
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.show()

def plot_scatter(df, x_col, y_col, figsize=(8,6)):
    """
    Plot the relationship between two numerical variables using a scatter plot.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe containing your data.
    x_col : str
        Column name for the x-axis variable.
    y_col : str
        Column name for the y-axis variable.
    figsize : tuple, optional
        Size of the matplotlib figure.
    add_regression : bool, default False
        If True, add a regression line to the scatter plot.
    """
    plt.figure(figsize=figsize)
    sns.scatterplot(x=df[x_col], y=df[y_col], alpha=0.8, edgecolor=None)
    
    plt.title(f"{x_col} vs {y_col}", fontsize=14, fontweight='bold')
    plt.xlabel(x_col, fontsize=12)
    plt.ylabel(y_col, fontsize=12)
    plt.tight_layout()
    plt.show()

def plot_correlation_matrix(df, method="pearson", figsize=(12, 8), cmap="coolwarm", annot=True):
    """
    Plot a correlation matrix for all numerical variables in the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    method : str, default 'pearson'
        Correlation method: {'pearson', 'spearman', 'kendall'}.
    figsize : tuple, default (12, 8)
        Size of the matplotlib figure.
    cmap : str, default 'coolwarm'
        Colormap for the heatmap.
    annot : bool, default True
        Whether to annotate the heatmap with correlation values.
    """
    corr = df.corr(method=method)

    plt.figure(figsize=figsize)
    sns.heatmap(
        corr, vmin=-1, vmax=1, cmap=cmap, annot=annot, fmt=".2f",
        square=True, cbar_kws={"shrink": 0.8}
    )
    plt.title(f"Correlation Matrix ({method.capitalize()})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()