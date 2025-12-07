export CUDA_VISIBLE_DEVICES=$1

python train-critic-succ12-fail6.py \
    --model_name_or_path codellama/CodeLlama-7b-hf \
    --project critic-finetune-succ12-fail6-good-bad \
    --base_model_name codellama7b