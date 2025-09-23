import matplotlib.pyplot as plt

def plot_minutes_played_histogram(player_minutes, bins=30):
    plt.figure(figsize=(10, 6))
    plt.hist(list(player_minutes.values()), bins=bins, color='skyblue', edgecolor='black')
    plt.title('Distribution of Minutes Played by Players')
    plt.xlabel('Minutes Played')
    plt.ylabel('Number of Players')
    plt.grid(axis='y', alpha=0.75)
    plt.show()

def pca():
    # Select only numeric features for PCA
    numeric_features = players_features_p90.select_dtypes(include=['int64', 'float64'])

    # 1. Standardize features (important for PCA)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(numeric_features)

    # 2. Apply PCA
    pca = PCA(n_components=None)  
    X_pca = pca.fit_transform(X_scaled)

    # 3. Explained variance ratio
    explained_var = pca.explained_variance_ratio_
    cumulative_var = explained_var.cumsum()

    # Show explained variance plot
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(explained_var) + 1), cumulative_var, marker='o')
    plt.xlabel('Number of Principal Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('PCA - Explained Variance')
    plt.grid(True)
    plt.show()

    # 4. If you want to reduce to, say, 2 components
    pca = PCA(n_components=2)  
    X_pca = pca.fit_transform(X_scaled)
    df_pca = players_features_p90.copy()
    df_pca['PC1'] = X_pca[:, 0]
    df_pca['PC2'] = X_pca[:, 1]

    plt.figure(figsize=(12, 9))
    # Plot observations (players)
    plt.scatter(df_pca['PC1'], df_pca['PC2'], alpha=0.6)

    # Plot feature vectors (loadings)
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)

    for i, feature in enumerate(numeric_features.columns):
        plt.arrow(0, 0,  # start at origin
                loadings[i, 0], loadings[i, 1],
                color='r', alpha=0.7, head_width=0.05)
        plt.text(loadings[i, 0]*1.15, loadings[i, 1]*1.15,
                feature, color='r', ha='center', va='center')

    # Labels
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title("PCA Biplot")
    plt.grid(True)

    plt.show()

    for i in range(pca.n_components_):
        plt.figure(figsize=(10,5))
        pc_loadings = pca.components_[i]
        features = numeric_features.columns
        
        # Barplot
        plt.bar(features, pc_loadings)
        plt.xticks(rotation=90)
        plt.ylabel("Contribution")
        plt.title(f"Variable contributions to PC{i+1} ({pca.explained_variance_ratio_[i]*100:.1f}% variance)")
        plt.show()