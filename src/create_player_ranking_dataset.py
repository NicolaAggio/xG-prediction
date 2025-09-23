import pandas as pd
import argparse
import logging
import warnings
import os
import glob
import sys
from datetime import datetime
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from global_variables import *

def create_player_ranking_dataset(args):
    warnings.filterwarnings("ignore", category=NoAuthWarning)
    logging.basicConfig(filename=f'logs/create_player_ranking_dataset_{datetime.now()}',
                        level=logging.INFO)

    logger = logging.getLogger('CreatePlayerRankingDataset')

    competitions_df = sb.competitions()

    for _, row in tqdm(competitions_df.iterrows(), desc = "Processing competitions.."):
        competition_id = row['competition_id']
        season_id = row['season_id']
        competition_name = row['competition_name']

        # Filter only for the competitions and seasons we are interested in, i.e. Top-5 European leagues and season 2015-2016
        if season_id != SEASON_ID or competition_id not in COMPETITION_IDS:
            continue

        if not os.path.exists(f"{args.output_folder}/player_ranking/matches"):
            os.makedirs(f"{args.output_folder}/player_ranking/matches")

        matches = sb.matches(competition_id, season_id)

        for match_id in tqdm(matches['match_id'], desc = f"Processing matches of {competition_name}.."):
            match = matches[matches['match_id'] == match_id]
            home_team = match['home_team'].values[0]
            away_team = match['away_team'].values[0]
            
            # Filter only the matches where at least one of the two teams won a trophy in the 2015-2016 season
            if home_team not in list(TROPHIES_2015_2016.keys()) and away_team not in list(TROPHIES_2015_2016.keys()):
                continue
            
            match_output = f"{args.output_folder}/player_ranking/matches/{match_id}.parquet"

            events_df = sb.events(match_id)
            events_df.to_parquet(match_output, index=False)

    logger.info(f"Saved player ranking dataset into {args.output_folder} folder!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_folder', type=str, default="data")
    
    args = parser.parse_args()
    create_player_ranking_dataset(args)