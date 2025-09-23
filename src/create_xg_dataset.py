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

def create_xg_dataset(args):
    warnings.filterwarnings("ignore", category=NoAuthWarning)
    logging.basicConfig(filename=f'logs/create_xg_dataset_{datetime.now()}',
                        level=logging.INFO)

    logger = logging.getLogger('CreateXGDataset')

    competitions_df = sb.competitions()

    for _, row in tqdm(competitions_df.iterrows(), desc = "Processing competitions.."):
        competition_id = row['competition_id']
        season_id = row['season_id']
        competition_name = row['competition_name']

        matches = sb.matches(competition_id, season_id)

        for match_id in tqdm(matches['match_id'], desc = f"Processing matches of {competition_name}.."):
            match_output = f"{args.output_folder}/matches/shots_{match_id}.parquet"
            
            events_df = sb.events(match_id)

            # DataFrame of all the shots of a match
            shots_df = events_df[events_df['type'] == 'Shot'].reset_index(drop=True)
            
            # Path to the 360 file
            threesixty_path = f"{args.threesixty_folder}/{match_id}.json"

            if os.path.exists(threesixty_path):
                # DataFrame of all the 360 frames collected by StatsBomb
                match_360_df = pd.read_json(threesixty_path)

                # merging the two DataFrames
                shots_and_360 = pd.merge(left=shots_df,
                                        right=match_360_df,
                                        left_on='id',
                                        right_on='event_uuid',
                                        how='left')
            else:
                shots_and_360 = shots_df.copy()

            if not shots_and_360.empty:
                shots_and_360.to_parquet(match_output, index=False)

    if not os.path.exists(f"{args.output_folder}"):
        os.makedirs(f"{args.output_folder}")

    if not os.path.exists(f"{args.output_folder}/matches"):
        os.makedirs(f"{args.output_folder}")

    # DataFrame of all the shots and 360 frames, if present, from StatsBomb open data 
    files = glob.glob(f"{args.output_folder}/matches/shots_*.parquet")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    
    df.to_parquet(f"{args.output_folder}/shots.parquet", index=False)

    logger.info(f"Saved shots.parquet file into {args.output_folder} folder!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--threesixty_folder', type=str, default="/Users/nicolaaggio/Desktop/parma/statsbomb/data/three-sixty")
    parser.add_argument('--output_folder', type=str, default="data")
    
    args = parser.parse_args()
    create_xg_dataset(args)