export CUDA_LAUNCH_BLOCKING=1
export WANDB_MODE=disabled
cd ../
DATASET=industrial
export CUDA_VISIBLE_DEVICES=5


BASE_MODEL=/mnt/data/user/lm_models/Qwen3-8B
OUTPUT_ROOT=/mnt/data/user/finetune_output/LLM_finetune
DATA_PATH=../data/BSQ
RESULTS_ROOT=${OUTPUT_ROOT}/result/${DATASET}_qwen3
OUTPUT_DIR=${OUTPUT_ROOT}/ckpt/${DATASET}_qwen3/
echo "Results will be saved to: ${RESULTS_ROOT}"
mkdir -p ${RESULTS_ROOT}
python lora_finetune.py \
   --base_model $BASE_MODEL \
   --dataset $DATASET \
   --data_path $DATA_PATH \
   --per_device_batch_size 8 \
   --learning_rate 1e-4 \
   --epochs 3 \
   --tasks seqrec \
   --train_prompt_sample_num 1 \
   --train_data_sample_num 0 \
   --index_file .index.json \
   --wandb_run_name test \
   --temperature 1.0 \
   --results_file ${RESULTS_ROOT} \
   --test_batch_size 16 \
   --num_beams 10 \
   --test_prompt_ids all \
   --train_stage1 True \
   --output_dir ${OUTPUT_DIR} \
   --stage2_epochs 1



BASE_MODEL=/mnt/data/user/lm_models/Llama3-8B
OUTPUT_ROOT=/mnt/data/user/finetune_output/LLM_finetune
DATA_PATH=../data/BSQ
RESULTS_ROOT=${OUTPUT_ROOT}/result/${DATASET}_llama3
OUTPUT_DIR=${OUTPUT_ROOT}/ckpt/${DATASET}_llama3/
echo "Results will be saved to: ${RESULTS_ROOT}"
mkdir -p ${RESULTS_ROOT}
python lora_finetune.py \
   --base_model $BASE_MODEL \
   --dataset $DATASET \
   --data_path $DATA_PATH \
   --per_device_batch_size 10 \
   --learning_rate 1e-4 \
   --epochs 3 \
   --tasks seqrec \
   --train_prompt_sample_num 1 \
   --train_data_sample_num 0 \
   --index_file .index.json \
   --wandb_run_name test \
   --temperature 1.0 \
   --results_file ${RESULTS_ROOT} \
   --test_batch_size 16 \
   --num_beams 10 \
   --test_prompt_ids all \
   --train_stage1 True \
   --output_dir ${OUTPUT_DIR} \
   --stage2_epochs 1