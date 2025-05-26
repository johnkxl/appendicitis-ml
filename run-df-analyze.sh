#!/usr/bin/env bash
# 
# Script for running all configurations of the Regensburg Pediatric 
# Appendicitis Dataset in df_analyze (now with GANDALF! -> may take TOO LONG)
# 
# Author: John Kendall

DATA_DIR=$1
DF_ANALYZE_PATH=$2

for df in "$DATA_DIR"/*
do
    if [ ! -e "$df" ]; then
        echo "Could not find: $df"
        exit 2
    fi
done

for df in "$DATA_DIR"/*
do
    base=$(basename $df) # get file name
    stem=$(echo "$base" | cut -d "." -f 1) # get filename before suffix 
    outname="$stem-results"
    # Target is the first substring, when stem is split on '-'
    target=$(echo "$stem" | cut -d "-" -f 1)

    echo df "$df"
    echo base "$base"
    echo stem "$stem"
    echo outname "$outname"
    echo target "$target"
    echo

    python "$DF_ANALYZE_PATH"/df-analyze.py \
        --df "$df" \
        --target "$target" \
        --mode classify \
        --classifiers knn lgbm rf lr sgd dummy gandalf \
        --regressors knn lgbm rf elastic sgd dummy gandalf \
        --feat-select filter embed wrap \
        --redundant-wrapper-selection \
        --embed-select lgbm linear \
        --wrapper-select step-up \
        --wrapper-model linear \
        --norm robust \
        --nan median \
        --filter-method assoc pred \
        --filter-assoc-cont-classify mut_info \
        --filter-assoc-cat-classify mut_info \
        --filter-assoc-cont-regress mut_info \
        --filter-assoc-cat-regress mut_info \
        --filter-pred-regress mae \
        --filter-pred-classify acc \
        --htune-trials 50 \
        --htune-cls-metric acc \
        --htune-reg-metric mae \
        --test-val-size 0.4 \
        --outdir "$outname" 
done