#!/bin/bash

export CUDA_VISIBLE_DEVICES=$1

PORT=3000

python LAC.py \
    --port $PORT \
    --model_name_or_path codellama/CodeLlama-7b-hf \
    --add_special_tokens True
