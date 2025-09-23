import matplotlib.pyplot as plt

def plot_minutes_played_histogram(player_minutes, bins=30):
    plt.figure(figsize=(10, 6))
    plt.hist(list(player_minutes.values()), bins=bins, color='skyblue', edgecolor='black')
    plt.title('Distribution of Minutes Played by Players')
    plt.xlabel('Minutes Played')
    plt.ylabel('Number of Players')
    plt.grid(axis='y', alpha=0.75)
    plt.show()