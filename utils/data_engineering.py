import numpy as np
import pandas as pd
from global_variables import *

def split_by_type(df):
    penalty_df = df[df['shot_type'] == 'Penalty'].copy()
    non_penalty_df = df[df['shot_type'] != 'Penalty'].copy()
    
    return penalty_df, non_penalty_df

def compute_distance_angle_shot(x, y):
    # Distance: Euclidean distance to the goal center (meters)
    distance = np.sqrt((GOAL_X - x)**2 + (GOAL_Y - y)**2)
    
    # Shot angle (degrees)
    left_post_angle = np.arctan2(GOAL_Y_TOP - y, GOAL_X - x)
    right_post_angle = np.arctan2(GOAL_Y_BOTTOM - y, GOAL_X - x)
    angle = np.abs(left_post_angle - right_post_angle)
    angle = np.degrees(angle)  

    return distance, angle

def add_distance_angle_columns(df):
    df = df.copy()
    df['distance'], df['shot_angle'] = zip(*df.apply(
        lambda row: compute_distance_angle_shot(row['location'][0], row['location'][1]),
        axis=1
    ))
    return df

def ohe(df, feature, drop_original=True):
    dummies = pd.get_dummies(df[feature], prefix=feature, dtype=int)
    dummies.columns = dummies.columns.str.replace(" ", "_")
    df_encoded = pd.concat([df, dummies], axis=1)
    
    if drop_original:
        df_encoded = df_encoded.drop(columns=[feature])

    return df_encoded

def is_point_in_triangle(p, a, b, c):
    v0 = c - a
    v1 = b - a
    v2 = p - a

    dot00 = v0.dot(v0)
    dot01 = v0.dot(v1)
    dot02 = v0.dot(v2)
    dot11 = v1.dot(v1)
    dot12 = v1.dot(v2)

    denom = dot00 * dot11 - dot01 * dot01
    if denom == 0:  # Degenerate triangle (all points collinear)
        return False

    inv_denom = 1 / denom
    u = (dot11 * dot02 - dot01 * dot12) * inv_denom
    v = (dot00 * dot12 - dot01 * dot02) * inv_denom

    return (u >= 0) and (v >= 0) and (u + v <= 1)

def count_opponents_between_shot_and_goal(row):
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
    p, m = row['period'], row['minute']
    # first half
    if p == 1:  
        if m <= 15:
            return TIME_PERIOD_MAPPING[1]
        elif m <= 30:
            return TIME_PERIOD_MAPPING[2]
        else:
            return TIME_PERIOD_MAPPING[3]
    
    # second half
    elif p == 2:  
        if m <= 60:
            return TIME_PERIOD_MAPPING[4]
        elif m <= 75:
            return TIME_PERIOD_MAPPING[5]
        else:
            return TIME_PERIOD_MAPPING[6]
    
    # extra time 
    elif p in [3, 4]:  
        return TIME_PERIOD_MAPPING[7]
    
    # penalty shootout
    elif p == 5:  
        return TIME_PERIOD_MAPPING[8]

def feature_engineering_penalty(df:pd.DataFrame):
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