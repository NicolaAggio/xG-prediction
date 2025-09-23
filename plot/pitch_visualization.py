import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from mplsoccer import Pitch

def plot_freeze_frame(freeze_frame, shooter_location, pitch_length=120, pitch_width=80):
    """
    Plot a freeze frame with player info (name, position, teammate flag),
    highlighting the shooter explicitly.

    Parameters
    ----------
    freeze_frame : array-like of dicts
        Each element must contain:
        - 'location' (np.array): [x, y]
        - 'player' (dict): with at least 'name'
        - 'position' (dict): with at least 'name'
        - 'teammate' (bool): True if on shooter's team
    shooter_location : array-like
        [x, y] coordinates of the shooter (to highlight)
    pitch_length : int, optional
        Length of the pitch (default 120).
    pitch_width : int, optional
        Width of the pitch (default 80).
    """
    # Create pitch
    pitch = Pitch(pitch_type='statsbomb',
                  pitch_length=pitch_length, pitch_width=pitch_width,
                  line_color='black')
    
    fig, ax = pitch.draw(figsize=(12, 8))
    
    shooter_x, shooter_y = shooter_location

    ax.scatter(shooter_x,
               shooter_y,
               c='red',
               s=150)

    for player in freeze_frame:
        x, y = player['location']
        name = player['player']['name']
        position_name = player['position']['name']
        teammate = player['teammate']

        # Colors: teammates = blue, opponents = black
        color = 'blue' if teammate else 'black'
        size = 150
        # Highlight goalkeepers with square marker
        marker = 's' if 'keeper' in position_name.lower() else 'o'
        
        ax.scatter(x, y, c=color, s=size, marker=marker,
                   edgecolors='white', linewidths=1.5, zorder=5)
            
    plt.show()

def plot_shot(x, y, pitch_length=120, pitch_width=80, annotation=False):
    """
    Plot a single shot on a football pitch using mplsoccer.
    
    Parameters
    ----------
    x : float
        X-coordinate of the shot (0 to pitch_length).
    y : float
        Y-coordinate of the shot (0 to pitch_width).
    pitch_length : int, optional
        Length of the pitch (default is 120).
    pitch_width : int, optional
        Width of the pitch (default is 80).
    """
    pitch = Pitch(pitch_type='statsbomb',  
                  pitch_length=pitch_length, pitch_width=pitch_width,
                  line_color='black')
    
    _, ax = pitch.draw(figsize=(12, 8))
    
    ax.scatter(x, y, c='red', edgecolors='black', zorder=5)

    if annotation:
        ax.text(x + 2, y + 2, f"({x:.1f}, {y:.1f})", fontsize=10, color='black')
    
    plt.show()

def plot_all_shots(data, pitch_length=120, pitch_width=80):
    """
    Plot all shots on a football pitch using mplsoccer.
    
    Parameters
    ----------
    data : pandas.DataFrame
        Must have a 'location' column, where each row is [x, y].
    pitch_length : int, optional
        Length of the pitch (default is 120).
    pitch_width : int, optional
        Width of the pitch (default is 80).
    """
    pitch = Pitch(pitch_type='statsbomb', 
                  pitch_length=pitch_length, pitch_width=pitch_width,
                  line_color='black')
    
    _, ax = pitch.draw(figsize=(12, 8))
    
    xs = [loc[0] for loc in data['location']]
    ys = [loc[1] for loc in data['location']]
    
    ax.scatter(xs, ys, c='red', edgecolors='black', zorder=5)
    
    plt.show()

def plot_shot_heatmap(shots_df, bins=(50, 34), pitch_length=120, pitch_width=80):
    """
    Plot a heatmap of shot locations using mplsoccer.
    
    Parameters
    ----------
    shots_df : pandas.DataFrame
        DataFrame containing shot locations.
    bins : tuple of int
        Number of bins along pitch length and width (resolution of the heatmap).
    pitch_length, pitch_width : int
        Dimensions of the pitch (default StatsBomb dimensions: 120 x 80).
    """
    shots_df[['x', 'y']] = pd.DataFrame(shots_df['location'].tolist(), index=shots_df.index)
    
    # Create the pitch
    pitch = Pitch(pitch_type='statsbomb',
                  pitch_length=pitch_length, pitch_width=pitch_width,
                  line_color='black')
    
    _, ax = pitch.draw(figsize=(10, 7))
    
    # Compute bin statistics (counts)
    bin_stat = pitch.bin_statistic(shots_df['x'], shots_df['y'],
                                   statistic='count', bins=bins)
    
    # Plot heatmap on pitch
    pitch.heatmap(bin_stat, ax=ax, cmap='Reds', alpha=0.9)
    pitch.draw(ax = ax)
    
    plt.title("Shot Location Heatmap", fontsize=16)
    plt.show()

def plot_goal_heatmap(shots_df, location_col='location', goal_col='is_goal', 
                      bins=(50, 34), pitch_length=120, pitch_width=80):
    """
    Plot a heatmap of GOAL locations stored as arrays [x, y], with smaller bins.
    
    Parameters
    ----------
    shots_df : pandas.DataFrame
        DataFrame containing shot locations and goal indicator.
    location_col : str
        Column name containing [x, y] locations.
    goal_col : str
        Column name indicating goals (0 or 1).
    bins : tuple of int
        Number of bins along pitch length and width (higher numbers = smaller bins).
    pitch_length, pitch_width : int
        Dimensions of the pitch (default StatsBomb dimensions: 120 x 80).
    """
    # Filter only goals
    goals_df = shots_df[shots_df[goal_col] == 1].copy()
    if goals_df.empty:
        print("No goals to plot.")
        return
    
    # Split array into separate columns
    goals_df[['x', 'y']] = pd.DataFrame(goals_df[location_col].tolist(), index=goals_df.index)
    
    # Create pitch
    pitch = Pitch(pitch_type='statsbomb',
                  pitch_length=pitch_length, pitch_width=pitch_width,
                  line_color='black')
    
    fig, ax = pitch.draw(figsize=(10, 7))
    
    # Compute bin statistics (counts)
    bin_stat = pitch.bin_statistic(goals_df['x'], goals_df['y'],
                                   statistic='count', bins=bins)
    
    # Plot heatmap on pitch
    pitch.heatmap(bin_stat, ax=ax, cmap='Reds', alpha=0.9)
    pitch.draw(ax = ax)
    
    plt.title("Goal Location Heatmap", fontsize=16)
    plt.show()

def plot_scoring_probability_heatmap(shots_df, location_col='location', goal_col='is_goal', 
                                     bins=(50, 34), pitch_length=120, pitch_width=80):
    """
    Plot a heatmap showing scoring probability (goals/shots) at different pitch locations.
    
    Parameters
    ----------
    shots_df : pandas.DataFrame
        DataFrame containing shot locations and goal indicator.
    location_col : str
        Column name containing [x, y] locations.
    goal_col : str
        Column name indicating goals (0 or 1).
    bins : tuple of int
        Number of bins along pitch length and width (higher numbers = smaller bins).
    pitch_length, pitch_width : int
        Dimensions of the pitch (default StatsBomb dimensions: 120 x 80).
    """
    # Split array into separate columns
    shots_df[['x', 'y']] = pd.DataFrame(shots_df[location_col].tolist(), index=shots_df.index)

    # Create pitch
    pitch = Pitch(pitch_type='statsbomb',
                  pitch_length=pitch_length, pitch_width=pitch_width,
                  line_color='black')
    
    _, ax = pitch.draw(figsize=(10, 7))
    
    # Bin all shots
    shots_stat = pitch.bin_statistic(shots_df['x'], shots_df['y'], 
                                     statistic='count', bins=bins)
    
    # Bin only goals
    goals_df = shots_df[shots_df[goal_col] == 1]
    goals_stat = pitch.bin_statistic(goals_df['x'], goals_df['y'], 
                                     statistic='count', bins=bins)
    
    # Compute scoring probability safely (avoid division by zero)
    with np.errstate(divide='ignore', invalid='ignore'):
        prob_stat = np.divide(goals_stat['statistic'], shots_stat['statistic'])
        prob_stat = np.nan_to_num(prob_stat, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Store result back into a bin_statistic object for plotting
    prob_map = shots_stat
    prob_map['statistic'] = prob_stat
    
    # Plot heatmap of scoring probability
    pitch.heatmap(prob_map, ax=ax, cmap='Reds', edgecolors=None, vmin=0, vmax=1, alpha=0.9)
    pitch.draw(ax = ax)

    plt.title("Scoring Probability Heatmap (Goals/Shots)", fontsize=16)
    plt.show()

def plot_xg_heatmap(shots_df, location_col='location', xg_col='shot_statsbomb_xg',
                    bins=(50, 34), pitch_length=120, pitch_width=80):
    """
    Plot a heatmap showing the sum of xG at different pitch locations.
    
    Parameters
    ----------
    shots_df : pandas.DataFrame
        DataFrame containing shot locations and xG values.
    location_col : str
        Column name containing [x, y] locations.
    xg_col : str
        Column name containing the xG values.
    bins : tuple of int
        Number of bins along pitch length and width (higher numbers = smaller bins).
    pitch_length, pitch_width : int
        Dimensions of the pitch (default StatsBomb dimensions: 120 x 80).
    """
    if shots_df.empty:
        print("No shots to plot.")
        return

    # Split array into separate columns
    shots_df[['x', 'y']] = pd.DataFrame(shots_df[location_col].tolist(), index=shots_df.index)

    # Create pitch
    pitch = Pitch(pitch_type='statsbomb',
                  pitch_length=pitch_length, pitch_width=pitch_width,
                  line_color='black')
    
    _, ax = pitch.draw(figsize=(10, 7))
    
    # Bin statistic: sum of xG values per bin
    xg_stat = pitch.bin_statistic(shots_df['x'], shots_df['y'],
                                  values=shots_df[xg_col],
                                  statistic='sum', bins=bins)
    
    # Plot heatmap
    pitch.heatmap(xg_stat, ax=ax, cmap='Reds', edgecolors=None, alpha=0.9)
    pitch.draw(ax = ax)

    plt.title("xG Heatmap (Sum of xG per Location)", fontsize=16)
    plt.show()