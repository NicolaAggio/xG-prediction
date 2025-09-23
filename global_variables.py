DATA_DIRECTORY = 'data'
DF_DIRECTORY = 'data/df'
TRAIN_DIRECTORY = 'data/train'
VALID_DIRECTORY = 'data/valid'
TEST_DIRECTORY = 'data/test'

ARRAY_FEATURES = ['location','related_events','shot_end_location','shot_freeze_frame','visible_area','freeze_frame']
NUMERICAL_FEATURES = ['shot_statsbomb_xg']

CATEGORICAL_FEATURES = ['play_pattern', 
                        'position', 
                        'shot_body_part', 
                        'shot_first_time', 
                        'shot_open_goal', 
                        'shot_outcome', 
                        'shot_technique',
                        'shot_type', 
                        'under_pressure']

GOAL_X, GOAL_Y = 120.0, 40.0
GOAL_Y_TOP, GOAL_Y_BOTTOM = 36.0, 44.0

ROLE_MAPPING = {
    "Goalkeeper": "GK",

    # Defenders
    "Right Back": "Defender",
    "Right Center Back": "Defender",
    "Center Back": "Defender",
    "Left Center Back": "Defender",
    "Left Back": "Defender",
    "Right Wing Back": "Defender",
    "Left Wing Back": "Defender",

    # Midfielders
    "Right Defensive Midfield": "Midfielder",
    "Center Defensive Midfield": "Midfielder",
    "Left Defensive Midfield": "Midfielder",
    "Right Midfield": "Midfielder",
    "Right Center Midfield": "Midfielder",
    "Center Midfield": "Midfielder",
    "Left Center Midfield": "Midfielder",
    "Left Midfield": "Midfielder",
    "Right Attacking Midfield": "Midfielder",
    "Center Attacking Midfield": "Midfielder",
    "Left Attacking Midfield": "Midfielder",

    # Wings
    "Right Wing": "Wing",
    "Left Wing": "Wing",

    # Strikers
    "Center Forward": "Striker",
    "Right Center Forward": "Striker",
    "Striker": "Striker",
    "Left Center Forward": "Striker",
    "Secondary Striker": "Striker"
}

PLAY_PATTERN_MAPPING = {
    'Regular Play': 'Regular',
    'From Counter': 'Counter',
    'From Corner': 'SetPiece',
    'From Free Kick': 'SetPiece',
    'From Throw In': 'Other',
    'From Goal Kick': 'Other',
    'From Keeper': 'Other',
    'From Kick Off': 'Other',
    'Other': 'Other'
}

TIME_PERIOD_MAPPING = {
    1 : '0-15',
    2 : '15-30',
    3 : '30-45',
    4 : '45-60',
    5 : '60-75',
    6 : '75-90',
    7 : 'Extra Time',
    8 : 'Penalty Shootout'
}

TIME_PERIOD_MAPPING_INV = {v: k for k,v in TIME_PERIOD_MAPPING.items()}

COMPETITION_IDS = [12, 11, 2, 9, 7]
SEASON_ID = 27

TROPHIES_2015_2016 = {
    # Premier League (England)
    "Leicester City": ["Premier League"],
    "Manchester United": ["FA Cup"],
    "Manchester City": ["League Cup (EFL Cup)"],
    "Chelsea": ["Community Shield"],

    # La Liga (Spain)
    "Barcelona": ["La Liga", "Copa del Rey", "UEFA Super Cup", "FIFA Club World Cup"],
    "Real Madrid": ["UEFA Champions League"],
    "Sevilla": ["UEFA Europa League"],

    # Serie A (Italy)
    "Juventus": ["Serie A", "Coppa Italia"],

    # Bundesliga (Germany)
    "Bayern Munich": ["Bundesliga", "DFB-Pokal"],
    "Borussia Dortmund": ["DFL-Supercup"],

    # Ligue 1 (France)
    "Paris Saint-Germain": ["Ligue 1", "Coupe de France", "Coupe de la Ligue", "Trophée des Champions"]
}

TROPHY_TYPE = {
    # National leagues
    "Premier League": "National",
    "La Liga": "National",
    "Serie A": "National",
    "Bundesliga": "National",
    "Ligue 1": "National",

    # National cups
    "FA Cup": "National",
    "Coppa Italia": "National",
    "DFB-Pokal": "National",
    "Coupe de France": "National",

    # League cups
    "League Cup (EFL Cup)": "National",
    "Coupe de la Ligue": "National",

    # National super cups
    "Community Shield": "National",
    "DFL-Supercup": "National",
    "Trophée des Champions": "National",

    # International trophies
    "UEFA Champions League": "International",
    "UEFA Europa League": "International",
    "UEFA Super Cup": "International",
    "FIFA Club World Cup": "International"
}