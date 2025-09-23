import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import numpy as np
from global_variables import *
from .data_engineering import ohe
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, mean_squared_error

def feature_engineering_penalty(df:pd.DataFrame):
    # Mapping back time period
    df['time_period'] = df['time_period'].map(TIME_PERIOD_MAPPING_INV)

    # Encoding shooting foot
    df['is_right_foot'] = (df['shot_body_part'] == 'Right Foot').astype(int)

    # OHE of time period and role
    df = ohe(df, 'time_period')
    df = ohe(df, 'role')

    df = df[['is_right_foot', 'is_goal', 'shot_statsbomb_xg',
             'time_period_1', 'time_period_2', 'time_period_3', 'time_period_4', 'time_period_5', 'time_period_6', 'time_period_7', 'time_period_8',
             'role_Midfielder', 'role_Wing', 'role_Striker', 'role_Defender', 'role_GK']].copy()

    return df

def feature_engineering_shots(df):
    # OHE of categorical features: role, shot body part, shot technique
    for cat_feature in ['role', 'shot_body_part', 'shot_technique', 'play_pattern']:
        df = ohe(df, cat_feature)
    
    df.drop(labels = ['location', 'player_id', 'team_id'], axis = 1, inplace = True)

    return df

def inspect_summary(model):
    # summary
    print(model.summary)
    # AIC and BIC
    print("AIC:", model.aic)
    print("BIC:", model.bic_llf)

    # p-values of predictors (significance)
    #print("P-values:\n", model.pvalues)

    # coefficients with significance
    #results_table = model.summary2().tables[1]  # tidier table
    #print(results_table)

def compute_auc(y_pred, y_true):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    ix = np.argmax(tpr - fpr) + 1
    auc = roc_auc_score(y_true, y_pred)

    best_threshold = thresholds[ix]
    if best_threshold == np.inf:
        best_threshold = 1.0  
    best_sensitivity = tpr[ix]
    best_specificity = 1 - fpr[ix]

    print(f'Best Threshold={best_threshold:.3f}, Sensitivity={best_sensitivity:.3f}, Specificity={best_specificity:.3f}')

    return auc, tpr, fpr, best_threshold, best_sensitivity, best_specificity

def plot_roc(auc, tpr, fpr, label="Validation"):
    """
    Plots the 
    """
    plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0,1], [0,1], linestyle="--", color="gray") 
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve ({label})", fontweight='bold')
    plt.legend()
    plt.show()

def evaluate_model(y_pred, y_true, statsbomb_xg, label="Validation"):
    """
    Evalautes the model 
    """
    mse = mean_squared_error(y_pred, statsbomb_xg)
    print(f"MSE: {mse:.3f}")

    auc, tpr, fpr, best_threshold, best_sensitivity, best_specificity = compute_auc(y_pred, y_true)
    plot_roc(auc, tpr, fpr, label=label)

    return {
        "AUC" : auc,
        "Best Threshold" : best_threshold,
        "Specificity" : best_specificity,
        "Sensitivity" : best_sensitivity,
        "MSE" : mse
    }

def comparison_table(models, auc, best_sensitivity, best_specificity, mse):
    # create a unique Dataframe for all the models
    model_names = list(models.keys())
    comparison_df = pd.DataFrame({
        'Model': model_names,
        'Sensitivity': best_sensitivity,
        'Specificity': best_specificity,
        'AUC': auc,
        'MSE': mse
    })
    return comparison_df


    # comparison_df = pd.DataFrame({
    #     'Model': [model_name],
    #     'Sensitivity': [best_sensitivity],
    #     'Specificity': [best_specificity],
    #     'AUC': [auc],
    #     'MSE': [mse]
    # })
    # return comparison_df