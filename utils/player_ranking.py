import pandas as pd
import sys
import os
import pickle
import numpy as np
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from global_variables import *

def create_mapping(folder, output_path):
    """
    Create a mapping between teams, roles, and players from event data.
    The mapping is saved as a pickle file.

    Parameters
    ----------
    folder : Path
        Path to the folder containing event parquet files.
    output_path : str
        Path to save the output pickle file.

    Returns
    -------
    dict
        A dictionary mapping teams to roles and players.
    """
    mapping_team_players = {}
    
    files = list(folder.glob("*.parquet"))

    for parquet in tqdm(files, desc="Creating player mapping..."):
        events_df = pd.read_parquet(parquet)
        
        first_team = events_df.iloc[0]['team']
        if first_team in TROPHIES_2015_2016.keys() and first_team not in mapping_team_players.keys():
            mapping_team_players[first_team] = {}

        second_team = events_df.iloc[1]['team']
        if second_team in TROPHIES_2015_2016.keys() and second_team not in mapping_team_players.keys():
            mapping_team_players[second_team] = {}

        for idx, event in events_df.iterrows():
            if event['player'] is not None:
                if event['type'] == 'Substitution':
                    player = event['substitution_replacement']

                position = event['position']
                if position not in ROLE_MAPPING.keys():
                    print(f"Position {position} not found in ROLE_MAPPING, skipping...")
                    continue
                role = ROLE_MAPPING[position]
                player = event['player']

                if events_df.iloc[idx]['team'] == first_team and first_team in TROPHIES_2015_2016.keys():
                    if role not in mapping_team_players[first_team].keys():
                        mapping_team_players[first_team][role] = list()
                    mapping_team_players[first_team][role] = list(set(mapping_team_players[first_team][role] + [player]))
                    # mapping_team_players[first_team].add(event['player'])

                elif events_df.iloc[idx]['team'] == second_team and second_team in TROPHIES_2015_2016.keys():
                    if role not in mapping_team_players[second_team].keys():
                        mapping_team_players[second_team][role] = list()
                    mapping_team_players[second_team][role] = list(set(mapping_team_players[second_team][role] + [player]))
                    # mapping_team_players[second_team].add(event['player'])
    
    with open(output_path, 'wb') as f:
        pickle.dump(mapping_team_players, f)
    
    print("Mapping created and saved to", output_path)
    return mapping_team_players

def is_player_in_starting_11(player_name, event):
    """
    Check if a player is in the starting 11 for a given event.

    Parameters
    ----------
    player_name : str
        Name of the player to check.
    event : pd.Series
        A row from the events DataFrame. 
    
    Returns
    -------
    bool
        True if the player is in the starting 11, False otherwise.
    """
    for player in event['tactics']['lineup']:
        if player_name == player['player']['name']:
            return True
    return False

def get_time_sub_out(player_name, events_df):
    """
    Get the minute a player was substituted out.

    Parameters
    ----------
    player_name : str
        Name of the player to check.
    events_df : pd.DataFrame
        DataFrame containing event data.

    Returns
    -------
    int or None
        Minute the player was substituted out, or None if not substituted.
    """
    for _, event in events_df.iterrows():
        if event['type'] == 'Substitution' and event['player'] == player_name:
            return event['minute']
    return None

def get_time_sub_in(player_name, events_df):
    """
    Get the minute a player was substituted in.

    Parameters
    ----------
    player_name : str
        Name of the player to check.
    events_df : pd.DataFrame
        DataFrame containing event data.
    
    Returns
    -------
    int or None
        Minute the player was substituted in, or None if not substituted.
    """
    for _, event in events_df.iterrows():
        if event['type'] == 'Substitution' and event['substitution_replacement'] == player_name:
            return event['minute']
    return None

def get_minutes_played_match(player_name, events_df):
    """
    Get the total minutes played by a player in a match.

    Parameters
    ----------
    player_name : str
        Name of the player to check.
    events_df : pd.DataFrame
        DataFrame containing event data.

    Returns
    -------
    int
        Total minutes played by the player in the match.
    """
    starting_11 = is_player_in_starting_11(player_name, events_df.iloc[0]) or is_player_in_starting_11(player_name, events_df.iloc[1])
    time_sub_out = get_time_sub_out(player_name, events_df)    
    time_sub_in = get_time_sub_in(player_name, events_df)

    if starting_11:
        minutes_played = time_sub_out if time_sub_out != None else 90
    else:
        minutes_played = 90 - time_sub_in if time_sub_in != None else 0

    return minutes_played

def mapping_player_minutes(folder, mapping_team_role_players, output_path="data/player_ranking/player_minutes.pkl"):
    """
    Map player minutes for each team and role.

    Parameters
    ----------
    folder : Path
        Path to the folder containing event parquet files.
    mapping_team_role_players : dict
        Mapping of teams to roles and players.
    output_path : str
        Path to save the output pickle file.

    Returns
    -------
    dict
        A dictionary mapping teams to roles, players, and their total minutes played.
    """
    player_minutes = {}

    files = list(folder.glob("*.parquet"))

    for parquet in tqdm(files, desc="Creating player minutes mapping..."):
        events_df = pd.read_parquet(parquet)

        first_team = events_df.iloc[0]['team']
        second_team = events_df.iloc[1]['team']

        if first_team in TROPHIES_2015_2016.keys():
            if first_team not in player_minutes.keys():
                player_minutes[first_team] = {}

            for role in mapping_team_role_players[first_team].keys():
                if role not in player_minutes[first_team].keys():
                    player_minutes[first_team][role] = {}

                for player in mapping_team_role_players[first_team][role]:
                    if player not in player_minutes[first_team][role].keys():
                        player_minutes[first_team][role][player] = 0
                    player_minutes[first_team][role][player] += get_minutes_played_match(player, events_df)

        if second_team in TROPHIES_2015_2016.keys():
            if second_team not in player_minutes.keys():
                player_minutes[second_team] = {}
            
            for role in mapping_team_role_players[second_team].keys():
                if role not in player_minutes[second_team].keys():
                    player_minutes[second_team][role] = {}

                for player in mapping_team_role_players[second_team][role]:
                    if player not in player_minutes[second_team][role].keys():
                        player_minutes[second_team][role][player] = 0
                    player_minutes[second_team][role][player] += get_minutes_played_match(player, events_df)
        
    with open(output_path, 'wb') as f:
        pickle.dump(player_minutes, f)

    print("Player minutes mapping created and saved to", output_path)

    return player_minutes

def filter_players_by_minutes(player_minutes, min_minutes=1800):
    """
    Filter players by minimum minutes played.

    Parameters
    ----------
    player_minutes : dict
        A dictionary mapping teams to roles, players, and their total minutes played.
    min_minutes : int
        Minimum minutes played to filter players.

    Returns
    -------
    dict
        A dictionary of players who have played at least min_minutes.
    """
    flat_dict = {
        player: minutes
        for team_dict in player_minutes.values()
        for role_dict in team_dict.values()
        for player, minutes in role_dict.items()
    }
    filtered_players = {player: minutes for player, minutes in flat_dict.items() if minutes >= min_minutes}
    
    with open(f"data/player_ranking/player_minutes_filtered_{min_minutes}.pkl", 'wb') as f:
        pickle.dump(filtered_players, f)

    print(f"Filtered players saved to data/player_ranking/player_minutes_filtered_{min_minutes}.pkl")
    
    return filtered_players

def most_played_role(player_minutes):
    """
    Get the most played role for each player based on their minutes played.

    Parameters
    ----------
    player_minutes : dict
        A dictionary mapping teams to roles, players, and their total minutes played.
    
    Returns
    -------
    dict
        A dictionary mapping teams to players and their most played role.
    """
    team_player_roles = {}

    for team, roles in player_minutes.items():
        team_dict = {}
        player_role_minutes = {}

        for role, players in roles.items():
            for player, minutes in players.items():
                if player not in player_role_minutes:
                    player_role_minutes[player] = {}
                player_role_minutes[player][role] = player_role_minutes[player].get(role, 0) + minutes

        for player, role_minutes in player_role_minutes.items():
            best_role = max(role_minutes, key=role_minutes.get)
            team_dict[player] = best_role

        team_player_roles[team] = team_dict

    return team_player_roles

def is_in_last_third(location):
    """
    Check if the location is in the last third of the pitch.

    Parameters
    ----------
    location : list or tuple
        A list or tuple representing the (x, y) coordinates on the pitch.

    Returns
    -------
    bool
        True if the location is in the last third, False otherwise.
    """
    if location[0] >= 80:
        return True
    return False

def compute_clean_sheets(player_name, folder):
    """
    Compute the number of clean sheets for a given player.

    Parameters
    ----------
    player_name : str
        Name of the player to check.
    folder : Path
        Path to the folder containing event parquet files.

    Returns
    -------
    int
        Number of clean sheets for the player.
    """
    files = list(folder.glob("*.parquet"))
    clean_sheets = 0

    for parquet in files:
        events_df = pd.read_parquet(parquet)
        for idx, team in enumerate([events_df.iloc[0]['team'], events_df.iloc[1]['team']]):
            is_goalkeeper = False

            for player in events_df.iloc[idx]['tactics']['lineup']:
                if player_name == player['player']['name'] and player['position']['name'] == 'Goalkeeper':
                    is_goalkeeper = True
                    break

            if is_goalkeeper:
                goals_conceded = 0
                for _, event in events_df.iterrows():
                    if event['type'] == 'Shot' and event['shot_outcome'] == 'Goal' and event['team'] != team:
                        goals_conceded += 1
                if goals_conceded == 0:
                    clean_sheets += 1
    return clean_sheets

def feature_creation(players, folder, output_path="data/player_ranking/dataset.pkl"):
    """
    Create features for each player based on their performance data.

    Parameters
    ----------
    players : dict
        A dictionary of players with their minutes played.
    folder : Path
        Path to the folder containing event parquet files.
    output_path : str
        Path to save the output parquet file.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing features for each player.
    """
    player_features = {player: {
        'Minutes played' : players[player],
        'Duels won' : 0,
        'Yellow Cards' : 0,
        'Red Cards' : 0,
        'Offensive fouls conceded' : 0,
        'Penalty fouls conceded' : 0,
        'Defensive fouls won' : 0,
        'Penalty fouls won' : 0,
        'Offensive recoveries' : 0,
        'Save blocks' : 0,
        'Interceptions' : 0,
        'Progressive carries' : 0,
        'Dribbles completed' : 0,
        'Shots saved' : 0,
        'Shots on target faced' : 0,
        'Penalties saved' : 0,
        'Penalties faced' : 0,
        'Goals conceded' : 0,
        'Progressive passes' : 0,
        'Assists' : 0,
        'Key passes' : 0,
        'Shots attempted' : 0,
        'Goals' : 0,
        'xG' : 0,
    } for player in players.keys()}

    files = list(folder.glob("*.parquet"))

    for parquet in tqdm(files, desc="Creating player features..."):
        events_df = pd.read_parquet(parquet)

        for _, event in events_df.iterrows():
            player_name = event['player']
            location = event['location']

            if player_name in players.keys():
                if event['type'] == 'Duel':
                    if event['duel_outcome'] == 'Won' or event['duel_outcome'] == 'Success' or event['duel_outcome'] == 'Success In Play':
                        player_features[player_name]['Duels won'] += 1

                elif event['type'] == 'Bad Behaviour':
                    if event['bad_behaviour_card'] == 'Yellow Card':
                        player_features[player_name]['Yellow Cards'] += 1

                    elif event['bad_behaviour_card'] == 'Red Card' or event['bad_behaviour_card'] == 'Second Yellow':
                        player_features[player_name]['Red Cards'] += 1

                elif event['type'] == 'Foul Committed':
                    if 'foul_committed_offensive' in list(event.index):
                        if event['foul_committed_offensive'] is not None:
                            player_features[player_name]['Offensive fouls conceded'] += 1

                    if 'foul_committed_penalty' in list(event.index):
                        if event['foul_committed_penalty'] is not None:
                            player_features[player_name]['Penalty fouls conceded'] += 1

                    if 'foul_committed_card' in list(event.index):
                        if event['foul_committed_card'] == 'Yellow Card':
                            player_features[player_name]['Yellow Cards'] += 1
                        
                        elif event['foul_committed_card'] == 'Red Card' or event['foul_committed_card'] == 'Second Yellow':
                            player_features[player_name]['Red Cards'] += 1
                
                elif event['type'] == 'Foul Won':
                    if 'foul_won_defensive' in list(event.index):
                        if event['foul_won_defensive'] is not None:
                            player_features[player_name]['Defensive fouls won'] += 1

                    if 'foul_won_penalty' in list(event.index):
                        if event['foul_won_penalty'] is not None:
                            player_features[player_name]['Penalty fouls won'] += 1

                elif event['type'] == 'Ball Recovery':
                    if 'ball_recovery_offensive' in list(event.index):
                        if event['ball_recovery_offensive'] is not None:
                            player_features[player_name]['Offensive recoveries'] += 1

                elif event['type'] == 'Block':
                    if 'block_save_block' in list(event.index):
                        if event['block_save_block'] is not None:
                            player_features[player_name]['Save blocks'] += 1

                elif event['type'] == 'Interception':
                    if event['interception_outcome'] == 'Success' or event['interception_outcome'] == 'Success In Play' or event['interception_outcome'] == 'Won':
                        player_features[player_name]['Interceptions'] += 1

                elif event['type'] == 'Carry':
                    x_start = location[0]

                    if is_in_last_third(location):
                        x_end = event['carry_end_location'][0]

                        if (x_end - x_start) >= 5.0:
                            player_features[player_name]['Progressive carries'] += 1
                    else:
                        x_end = event['carry_end_location'][0]

                        if (x_end - x_start) >= 10.0:
                            player_features[player_name]['Progressive carries'] += 1

                elif event['type'] == 'Dribble':
                    if event['dribble_outcome'] == 'Complete':
                        player_features[player_name]['Dribbles completed'] += 1

                elif event['type'] == 'Goal Keeper':
                    if event['goalkeeper_type'] == 'Goal Conceded':
                        player_features[player_name]['Goals conceded'] += 1
                        player_features[player_name]['Shots on target faced'] += 1

                    if event['goalkeeper_type'] == 'Penalty Saved':
                        player_features[player_name]['Penalties saved'] += 1
                        player_features[player_name]['Penalties faced'] += 1

                    if event['goalkeeper_type'] == 'Penalty Conceded':
                        player_features[player_name]['Goals conceded'] += 1
                        player_features[player_name]['Penalties faced'] += 1

                    if event['goalkeeper_type'] == 'Shot Saved':
                        player_features[player_name]['Shots saved'] += 1
                        player_features[player_name]['Shots on target faced'] += 1

                elif event['type'] == 'Pass':
                    x_start = location[0]
                    x_end = event['pass_end_location'][0]

                    if x_start < 60 and x_end < 60:
                        if (x_end - x_start) >= 30.0:
                            player_features[player_name]['Progressive passes'] += 1
                    elif x_start < 60 and x_end >= 60:
                        if (x_end - x_start) >= 15.0:
                            player_features[player_name]['Progressive passes'] += 1
                    elif x_start >= 60 and x_end >= 60:
                        if (x_end - x_start) >= 10.0:
                            player_features[player_name]['Progressive passes'] += 1
                    if 'pass_goal_assist' in list(event.index):
                        if event['pass_goal_assist'] is not None:
                            player_features[player_name]['Assists'] += 1
                    if 'pass_shot_assist' in list(event.index):
                        if event['pass_shot_assist'] is not None:
                            player_features[player_name]['Key passes'] += 1

                elif event['type'] == 'Shot':
                    player_features[player_name]['Shots attempted'] += 1
                    player_features[player_name]['xG'] += event['shot_statsbomb_xg']
                    if event['shot_outcome'] == 'Goal':
                        player_features[player_name]['Goals'] += 1

    players_features = pd.DataFrame.from_dict(player_features, orient='index')
    players_features.index.name = "Player"
    players_features.to_parquet(output_path, index=True)
    print("Player features saved to", output_path)

    return players_features

def transform_features(df):
    """
    Transform features into per 90 minutes metrics and create additional metrics.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing player features.

    Returns
    -------
    pd.DataFrame
        DataFrame containing transformed player features.
    """
    df = df.copy()
    df.index.name = "Player"   

    for feature in df.columns:
        if feature != 'Minutes played' and feature != 'Shots on target faced' and feature != 'Penalties faced' and feature != 'Clean sheets' and feature != 'Shots attempted':
            df[feature] = df[feature] / df['Minutes played'] * 90


    df['Save percentage'] = df['Shots saved'] / df['Shots on target faced']
    df['Penalty save percentage'] = df['Penalties saved'] / df['Penalties faced']
    df['Clean sheet percentage'] = df['Clean sheets'] / (df['Minutes played'] / 90)

    df['xG per shot'] = df['xG'] / df['Shots attempted']
    df['Goals per shot'] = df['Goals'] / df['Shots attempted']
    df['Goals - xG'] = df['Goals'] - df['xG']

    df.fillna(0, inplace=True)
    df.drop(columns=['Minutes played', 'Shots on target faced', 'Penalties faced', 'Shots attempted', 'Clean sheets'], inplace=True)

    df.index.name = "Player"

    return df