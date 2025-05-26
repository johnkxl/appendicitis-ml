# 
# Script for cleaning and formatting the Regensburg Pediatric 
# Appendicitis Dataset for df_analyze
# 
# Author: John Kendall


import pandas as pd
import numpy as np

from argparse import ArgumentParser
from pandas import DataFrame
from pathlib import Path


US_FEATURES = ["US_Performed",
               "Appendix_on_US",
                "Appendix_Diameter",
                "Free_Fluids",
                "Appendix_Wall_Layers",
                "Target_Sign",
                "Perfusion",
                "Surrounding_Tissue_Reaction",
                "Pathological_Lymph_Nodes",
                "Lymph_Nodes_Location",
                "Bowel_Wall_Thickening",
                "Ileus",
                "Coprostasis",
                "Meteorism",
                "Enteritis",
                "Appendicolith",
                "Perforation",
                "Appendicular_Abscess",
                "Abscess_Location",
                "Conglomerate_of_Bowel_Loops",
                "Gynecological_Findings"
                ]


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()

    DATASET_PATH = args.df
    CSV_OUT_PATH = args.out

    without_us_features = args.without_us_images
    drop_list = args.drops

    df = pd.read_excel(DATASET_PATH)
    
    # df = update_feature_values(df)
    
    clean_dataset(df, without_us_features)
    
    drop_features(df, drop_list)

    df.to_csv(CSV_OUT_PATH, index=False)
    
    return 0


def make_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Script for cleaning and formatting the Regensburg Pediatric Appendicitis Dataset for df_analyze.")

    parser.add_argument(
        "--df",
        type=Path,
        required=True,
        help="Raw excel dataset (xlsx format)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path of output cleaned dataset (csv format)."
    )
    parser.add_argument(
        "--without-us-images",
        action="store_true",
        help="Flag to exclude US image features."
    )
    parser.add_argument(
        "--drops",
        nargs="*",
        help="Space-separated list of features to be dropped."
    )

    return parser


def clean_dataset(df: pd.DataFrame, without_us_features: bool) -> None:
    natural_language_features = [
        # These features are "Free-form text (in German)"
        "Lymph_Nodes_Location", 
        "Abscess_Location", 
        "Gynecological_Findings", 
        "Diagnosis_Presumptive"
    ]
    df.drop(columns=natural_language_features, inplace=True)
    # US_Number is a unique ID.
    # Length_of_Stay is only recorded at the end, so is no use for early predicitions
    df.drop(columns=["US_Number", "Length_of_Stay"], inplace=True)
    df.dropna(how='all', inplace=True) # drop all-null rows

    # Make it clear these concentrations have an ordinal property
    for feature in df.columns:
        if "urine" in feature.lower():
           df[feature] = df[feature].replace(["no", "+", "++", "+++"], ['0', '1', '2', '3'])
           df[feature] = df[feature].astype('Int64')

    # Combine management class labels in "surgical" and "non-surgical"
    if "Management" in df.columns:
        df['Management'] = df['Management'].where(df['Management'].isin(['conservative']) | pd.isna(df['Management']), 'surgical')

    # Drop us features if requested. (ones that were not dropped already)
    if without_us_features:
        to_drop = list(set(US_FEATURES) - set(natural_language_features))
        df.drop(columns=to_drop, inplace=True)

    return


def drop_features(df: pd.DataFrame, features_to_drop: list[str]) -> None: 
    if features_to_drop is None:
        return
    df_cols = set(df.columns)
    features_to_drop = set(features_to_drop)
    in_columns = features_to_drop & df_cols # Features requested to drop, that can be dropped
    not_in_cols = features_to_drop - in_columns # Features requested to be dropped, but already aren't in df

    if len(not_in_cols) > 0: 
        not_in_cols = list(not_in_cols)
        print(f"The labels {not_in_cols} do not match any feature names in the dataset.")
    # Drop features that can be dropped
    df.drop(columns=in_columns, inplace=True)
    print(f"{len(in_columns)}/{len(features_to_drop)} requested feautures were dropped from the dataset.")
    return


# This function was not used as it was found after all results were already obtained.
def update_feature_values(features: DataFrame) -> DataFrame:
    # https://github.com/i6092467/semi-supervised-multiview-cbm/blob/master/datasets/generate_app_data.py
    """
    Dichotomise features and replace missing ultrasonographic findings with negative results.

    @param features: pandas data frame with the pediatric appendicitis data
    @return: pandas data frame with dichotomised and partially imputed feature values
    """
    pd.set_option('future.no_silent_downcasting', True)

    features['Sex'] = features['Sex'].replace(['male', 'female', 'no'], [1, 0, np.nan])
    features['Peritonitis'] = features['Peritonitis'].replace(['generalized', 'local', 'no'], [1, 1, 0])
    features['Migratory_Pain'] = features['Migratory_Pain'].replace(['yes', 'no'], [1, 0])
    features['Lower_Right_Abd_Pain'] = features['Lower_Right_Abd_Pain'].replace(['yes', 'no'], [1, 0])
    features['Contralateral_Rebound_Tenderness'] = features['Contralateral_Rebound_Tenderness'].replace(
        ['yes', 'no'], [1, 0])
    features['Coughing_Pain'] = features['Coughing_Pain'].replace(['yes', 'no'], [1, 0])
    features['Psoas_Sign'] = features['Psoas_Sign'].replace(['yes', 'no'], [1, 0])
    features['Nausea'] = features['Nausea'].replace(['yes', 'no'], [1, 0])
    features['Loss_of_Appetite'] = features['Loss_of_Appetite'].replace(['yes', 'no'], [1, 0])
    features['Dysuria'] = features['Dysuria'].replace(['yes', 'no'], [1, 0])
    features['Stool'] = features['Stool'].replace(
        ['diarrhea', 'normal', 'constipation', 'constipation, diarrhea', 'no'],
        [1, 0, 1, 1, 0])
    features['Ketones_in_Urine'] = features['Ketones_in_Urine'].replace(['+', '++', '+++', 'no'], [1, 1, 1, 0])
    features['RBC_in_Urine'] = features['RBC_in_Urine'].replace(['+', '++', '+++', 'no'], [1, 1, 1, 0])
    features['WBC_in_Urine'] = features['WBC_in_Urine'].replace(['+', '++', '+++', 'no'], [1, 1, 1, 0])
    features['Appendix_on_US'] = features['Appendix_on_US'].replace(['yes', 'no'], [1, 0])
    features['Free_Fluids'] = features['Free_Fluids'].replace(['yes', 'no'], [1, 0])
    features['Appendix_Wall_Layers'] = features['Appendix_Wall_Layers'].replace(
        ['raised', 'partially raised', 'upset', 'intact', 'no'], [1, 1, 1, 0, 0])
    features['Target_Sign'] = features['Target_Sign'].replace(['yes', 'no'], [1, 0])
    features['Perfusion'] = features['Perfusion'].replace(['hyperperfused', 'hypoperfused', 'no', 'present'],
                                                            [1, 0, 0, 1])
    features['Perforation'] = features['Perforation'].replace(
        ['no', 'yes', 'not excluded', 'suspected'], [0, 1, np.nan, 1])
    features['Surrounding_Tissue_Reaction'] = features['Surrounding_Tissue_Reaction'].replace(['yes', 'no'], [1, 0])
    features['Pathological_Lymph_Nodes'] = features['Pathological_Lymph_Nodes'].replace(['yes', 'no'], [1, 0])
    features['Bowel_Wall_Thickening'] = features['Bowel_Wall_Thickening'].replace(['yes', 'no'], [1, 0])
    features['Ileus'] = features['Ileus'].replace(['yes', 'no'], [1, 0])
    features['Coprostasis'] = features['Coprostasis'].replace(['yes', 'no'], [1, 0])
    features['Meteorism'] = features['Meteorism'].replace(['yes', 'no'], [1, 0])
    features['Enteritis'] = features['Enteritis'].replace(['yes', 'no'], [1, 0])
    features['Appendicular_Abscess'] = features['Appendicular_Abscess'].replace(['yes', 'no', 'suspected'], [1, 0, 1])
    features['Conglomerate_of_Bowel_Loops'] = features['Conglomerate_of_Bowel_Loops'].replace(['yes', 'no'], [1, 0])
    features['Gynecological_Findings'] = \
        features['Gynecological_Findings'].replace(
        ['Ausschluss gyn. Ursache der Beschwerden', 'Ausschluss Ovarialtorsion', 'Ausschluss Ovarialzyste',
            'Ausschluss pathologischer Ovarialbefund',
            'In beiden Ovarien Zysten darstellbar, links Ovar mit regelrechter Perfusion, rechts etwas vergrößert, keine eindeutige Perfusion nachweisbar. Retrovesikal freie Flüssigkeit mit Binnenecho',
            'ja', 'kein Anhalt für eine gynäkologische Ursache der Beschwerden',
            'kein sicherer Ausschluss einer Ovarialtorsion, Appendizitis wahrscheinlicher', 'keine',
            'kleine Ovarzyste rechts', 'Ovar links vergrößert', 'Ovarialzyste', 'Ovarialzyste ', 'Ovarialzyste re.',
            'Ovarialzysten', 'unauffällig', 'V. a. Ovarialtorsion', 'Zyste Uterus', 'no'],
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, np.nan, 1, 1, 0])

    # For the US variables update NaN with negative findings
    features['Surrounding_Tissue_Reaction'] = features['Surrounding_Tissue_Reaction'].replace(np.nan, 0)
    features['Free_Fluids'] = features['Free_Fluids'].replace(np.nan, 0)
    features['Bowel_Wall_Thickening'] = features['Bowel_Wall_Thickening'].replace(np.nan, 0)
    features['Enteritis'] = features['Enteritis'].replace(np.nan, 0)
    features['Appendix_on_US'] = features['Appendix_on_US'].replace(np.nan, 0)
    features['Pathological_Lymph_Nodes'] = features['Pathological_Lymph_Nodes'].replace(np.nan, 0)
    features['Ileus'] = features['Ileus'].replace(np.nan, 0)
    features['Coprostasis'] = features['Coprostasis'].replace(np.nan, 0)
    features['Meteorism'] = features['Meteorism'].replace(np.nan, 0)
    features['Appendix_Wall_Layers'] = features['Appendix_Wall_Layers'].replace(np.nan, 0)
    features['Target_Sign'] = features['Target_Sign'].replace(np.nan, 0)
    features['Perforation'] = features['Perforation'].replace(np.nan, 0)
    features['Appendicular_Abscess'] = features['Appendicular_Abscess'].replace(np.nan, 0)
    features['Conglomerate_of_Bowel_Loops'] = features['Conglomerate_of_Bowel_Loops'].replace(np.nan, 0)
    features['Gynecological_Findings'] = features['Gynecological_Findings'].replace(np.nan, 0)

    return features


if __name__ == "__main__":
    main()
