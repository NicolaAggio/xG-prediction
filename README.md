# Parma Calcio assignments

### Installation
```bash
# [OPTIONAL] Create venv
python -m venv .venv
source .venv/bin/activate

# [OPTIONAL] Create conda environment
conda create -n myenv python=3.11
conda activate myenv

# Install requirements
pip install -r requirements.txt 
```

### Download data

Using the following commands it is possible to download the datasets used in the project. The *statsbomb* folder containing the open data should be located in the root directory of the project.

```bash
python src/create_xg_dataset.py
python src/create_player_ranking_dataset.py
```

<details>
<summary><span style="font-weight: bold;">Command Line Arguments for create_xg_dataset.py</span></summary>

  ### --threesixty_folder
  Directory containing StatsBomb's 360 data.

  #### --output_folder
  Directory in which you want to save the dataset
</details>

<details>
<summary><span style="font-weight: bold;">Command Line Arguments for create_player_ranking_dataset.py</span></summary>

  #### --output_folder
  Directory in which you want to save the dataset
</details>

### Project structure
- *data* folder contains the data created from the processing of StatsBomb open data
- *logs* folder contains the logs generated from the creation of the datasets for the tasks
- *plot* folder contains the Python functions used for plotting 
- *src* folder contains the executable Python scripts for downloading the datasets
- *utils* folder contains useful Python functions
- *global_variables.py* contains the global variables of the project
- The Python notebooks can be executed for reproducing the whole analysis