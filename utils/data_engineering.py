import numpy as np
import pandas as pd
from global_variables import *

def split_by_type(df):
    """
    Splits the DataFrame into penalty and non-penalty shots.

    Parameters
    -----------
    df : pd.DataFrame
        DataFrame containing shot data with a 'shot_type' column.

    Returns
    --------
    penalty_df : pd.DataFrame
        DataFrame containing only penalty shots.
    non_penalty_df : pd.DataFrame
        DataFrame containing only non-penalty shots.
    """
    penalty_df = df[df['shot_type'] == 'Penalty'].copy()
    non_penalty_df = df[df['shot_type'] != 'Penalty'].copy()
    
    return penalty_df, non_penalty_df

def compute_distance_angle_shot(x, y):
    """
    Compute the distance and angle of a shot from the goal.

    Parameters
    -----------
    x : float
        x-coordinate of the shot location.
    y : float
        y-coordinate of the shot location.
    
    Returns
    --------
    distance : float
        Euclidean distance from the shot location to the goal center (in meters).
    angle : float
        Angle of the shot to the goal (in degrees).
    """
    distance = np.sqrt((GOAL_X - x)**2 + (GOAL_Y - y)**2)
    
    left_post_angle = np.arctan2(GOAL_Y_TOP - y, GOAL_X - x)
    right_post_angle = np.arctan2(GOAL_Y_BOTTOM - y, GOAL_X - x)
    angle = np.abs(left_post_angle - right_post_angle)
    angle = np.degrees(angle)  

    return distance, angle

def add_distance_angle_columns(df):
    """
    Adds distance and shot angle columns to the DataFrame.

    Parameters
    -----------
    df : pd.DataFrame
        DataFrame containing shot data with a 'location' column.

    Returns
    --------
    df : pd.DataFrame
        DataFrame with added 'distance' and 'shot_angle' columns.
    """
    df = df.copy()
    df['distance'], df['shot_angle'] = zip(*df.apply(
        lambda row: compute_distance_angle_shot(row['location'][0], row['location'][1]),
        axis=1
    ))
    return df

def ohe(df, feature, drop_original=True):
    """
    One-hot encodes a categorical feature in the DataFrame.

    Parameters
    -----------
    df : pd.DataFrame
        DataFrame containing the feature to be encoded.
    feature : str
        The name of the categorical feature to be one-hot encoded.
    drop_original : bool, optional
        Whether to drop the original feature column after encoding. Default is True.

    Returns
    --------
    df_encoded : pd.DataFrame
        DataFrame with the one-hot encoded feature.
    """
    dummies = pd.get_dummies(df[feature], prefix=feature, dtype=int)
    dummies.columns = dummies.columns.str.replace(" ", "_")
    df_encoded = pd.concat([df, dummies], axis=1)
    
    if drop_original:
        df_encoded = df_encoded.drop(columns=[feature])

    return df_encoded

def is_point_in_triangle(p, a, b, c):
    """
    Checks if a point is inside a triangle defined by three points.

    Parameters
    -----------
    p : np.array
        The point to check (2D coordinates).
    a, b, c : np.array
        The vertices of the triangle (2D coordinates).

    Returns
    --------
    bool
        True if the point is inside the triangle, False otherwise.
    """
    v0 = c - a
    v1 = b - a
    v2 = p - a

    dot00 = v0.dot(v0)
    dot01 = v0.dot(v1)
    dot02 = v0.dot(v2)
    dot11 = v1.dot(v1)
    dot12 = v1.dot(v2)

    denom = dot00 * dot11 - dot01 * dot01
    if denom == 0:  
        return False

    inv_denom = 1 / denom
    u = (dot11 * dot02 - dot01 * dot12) * inv_denom
    v = (dot00 * dot12 - dot01 * dot02) * inv_denom

    return (u >= 0) and (v >= 0) and (u + v <= 1)

def count_opponents_between_shot_and_goal(row):
    """
    Counts the number of opponents between the shot location and the goal.

    Parameters
    -----------
    row : pd.Series
        A row from the DataFrame containing 'location' and 'shot_freeze_frame'.
    
    Returns
    --------
    int
        The number of opponents between the shot location and the goal.
    """
    shot_loc = row['location']
    
    a = shot_loc
    b = np.array((GOAL_X, GOAL_Y_TOP))
    c = np.array((GOAL_X, GOAL_Y_BOTTOM))

    count = 0
    for player in row['shot_freeze_frame']:
        if player['teammate']:
            continue  
        p = np.array(player['location'])
        if is_point_in_triangle(p, a, b, c):
            count += 1
    return count

def compute_time_period(row):
    """
    Computes the time period of the shot based on the match period and minute.

    Parameters
    -----------
    row : pd.Series
        A row from the DataFrame containing 'period' and 'minute'.

    Returns
    --------
    int
        The time period of the shot.
    """
    p, m = row['period'], row['minute']
    
    if p == 1:  
        if m <= 15:
            return TIME_PERIOD_MAPPING[1]
        elif m <= 30:
            return TIME_PERIOD_MAPPING[2]
        else:
            return TIME_PERIOD_MAPPING[3]
    
    
    elif p == 2:  
        if m <= 60:
            return TIME_PERIOD_MAPPING[4]
        elif m <= 75:
            return TIME_PERIOD_MAPPING[5]
        else:
            return TIME_PERIOD_MAPPING[6]
    
    
    elif p in [3, 4]:  
        return TIME_PERIOD_MAPPING[7]
    
    
    elif p == 5:  
        return TIME_PERIOD_MAPPING[8]

def feature_engineering_penalty(df:pd.DataFrame):
    """
    Feature engineering for penalty shots.

    Parameters
    -----------
    df : pd.DataFrame
        DataFrame containing penalty shot data.

    Returns
    --------
    df : pd.DataFrame
        DataFrame with engineered features for penalty shots.
    """
    # Rename 'position' into 'role' and group by role
    df = df.rename(columns={'position': 'role'})
    df['role'] = df['role'].map(ROLE_MAPPING)
    
    df['time_period'] = df.apply(compute_time_period, axis=1)

    # Encoding response variable
    df = df.rename(columns={'shot_outcome': 'is_goal'})
    df['is_goal'] = (df['is_goal'] == 'Goal').astype(int)

    df = df[['shot_body_part','is_goal', 'role', 'shot_statsbomb_xg', 'time_period']].copy()

    return df

def feature_engineering_shots(df):
    """
    Feature engineering for shots.

    Parameters
    -----------
    df : pd.DataFrame
        DataFrame containing shot data.

    Returns
    --------
    df : pd.DataFrame
        DataFrame with engineered features for shots.
    """
    # Add distance and shot angle
    df = add_distance_angle_columns(df)

    # Group 'play_pattern'
    df['play_pattern'] = df['play_pattern'].map(PLAY_PATTERN_MAPPING)

    # Rename 'position' into 'role' and group by role
    df = df.rename(columns={'position': 'role'})
    df['role'] = df['role'].map(ROLE_MAPPING)

    # Encoding of 'shot_first_time', 'shot_open_goal', 'under_pressure', 'shot_follows_dribble' and 'shot_key_pass_id'
    df['shot_first_time'] = df['shot_first_time'].astype('boolean').fillna(False).astype(int)
    df['shot_open_goal'] = df['shot_open_goal'].astype('boolean').fillna(False).astype(int)
    df['under_pressure'] = df['under_pressure'].astype('boolean').fillna(False).astype(int)
    df['shot_follows_dribble'] = df['shot_follows_dribble'].astype('boolean').fillna(False).astype(int)
    df = df.rename(columns={'shot_key_pass_id': 'has_key_pass'})
    df['has_key_pass'] = df['has_key_pass'].notna().astype(int)

    # Rename and encoding 'shot_outcome'
    df = df.rename(columns={'shot_outcome': 'is_goal'})
    df['is_goal'] = (df['is_goal'] == 'Goal').astype(int)

    # Group and encoding 'shot_type'
    df = df.rename(columns={'shot_type': 'is_open_play'})
    df['is_open_play'] = (df['is_open_play'] == 'Open Play').astype(int)

    # Add 'n_blocking_opponents' feature
    df['n_blocking_opponents'] = df.apply(count_opponents_between_shot_and_goal, axis=1)

    # Remove minute and period
    if 'minute' in df.columns and 'period' in df.columns:
        df.drop(labels = ['minute', 'period'], axis = 1, inplace = True)

    return df