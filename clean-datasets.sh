#!/usr/bin/env bash
# 
# Make the different dataset configurations for each target variable,
# with and without US image features.
# 
# Author: John Kendall

DF="app_data.xlsx"

TARGETS=("Diagnosis" "Severity" "Management")
opts=("with-us-images" "without-us-images")
out_dir="ds_configs"

# make out_dir if not exists
[[ -d "$out_dir" ]] || mkdir "$out_dir" 

for target in "${TARGETS[@]}"
do
    for option in "${opts[@]}"
    do
        out_df="${target}-${option}.csv"

        # build args dynamically
        args=(--df "$DF" --out "$out_dir/$out_df")

        if [[ "$option" == "without-us-images" ]]; then
            args+=(--without-us-images)
        fi

        # for predicting Diagnosis without any of the other targets
        # if [[ "$target" == "Diagnosis" ]]; then
        #     drops=("Management" "Severity")
        #     args+=(--drops "${drops[@]}")
        # fi

        echo "Running: python clean-tabular-dataset.py ${args[*]}"
        python clean-tabular-dataset.py "${args[@]}"
    done
done
