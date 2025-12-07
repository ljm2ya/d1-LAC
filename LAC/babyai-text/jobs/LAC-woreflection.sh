export CUDA_VISIBLE_DEVICES=$1

python LAC-woreflection.py \
    --model_name_or_path codellama/CodeLlama-7b-hf \
    --task_type goto \
    --peft_model_path codellama7b-critic-finetune-succ12-fail6-good-bad/checkpoint-1000
