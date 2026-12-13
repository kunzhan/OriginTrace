# MODEL_PATH=PATH/Qwen2-VL-2B-Instruct \
# CUDA_VISIBLE_DEVICES=0 \
# bash run_mmmu_block_bypass.sh


# MODEL_PATH=PATH/Qwen2-VL-2B-Instruct \
# DATA_PATH=PATH/LMUData/MMMU_DEV_VAL.tsv \
# OUTPUT_DIR=PATH/qwen2vl_mmmu_layer_select/ \
# TOP_K=12 \
# CUDA_VISIBLE_DEVICES=1,2 \
# bash run_mmmu_block_bypass_no_layer0.sh   



# MODEL_PATH=PATH/Qwen2-VL-2B-Instruct \
# DATA_PATH=PATH/LMUData/MMMU_DEV_VAL.tsv \
# OUTPUT_DIR=PATH/qwen2vl_mmmu_layer/layer_select_block_fast2/ \
# TOP_K=12 \
# CUDA_VISIBLE_DEVICES=2,3 \
# bash run_mmmu_block_bypass_no_layer0.sh  --max-new-tokens 256 --task-field l2-category 



# MODEL_PATH=PATH/Qwen2-VL-2B-Instruct \
# DATA_PATH=PATH/LMUData/MMMU_DEV_VAL.tsv \
# OUTPUT_DIR=PATH/qwen2vl_mmmu_layer/layer_select_self_fast2/ \
# TOP_K=12 \
# CUDA_VISIBLE_DEVICES=2,3 \
# bash run_mmmu_attention_bypass_no_layer0.sh  --max-new-tokens 256 --task-field l2-category 




MODEL_PATH=PATH/Qwen3.5-4B/ \
DATA_PATH=PATH/LMUData/MMMU_DEV_VAL.tsv \
OUTPUT_DIR=PATH/qwen35_mmmu_layer/layer_select_block_fast/ \
TOP_K=12 \
CUDA_VISIBLE_DEVICES=4,5 \
bash run_mmmu_qwen35_block_bypass_no_layer0.sh  --max-new-tokens 256 --task-field l2-category 



MODEL_PATH=PATH/Qwen3.5-4B/ \
DATA_PATH=PATH/LMUData/MMMU_DEV_VAL.tsv \
OUTPUT_DIR=PATH/qwen35_mmmu_layer/layer_select_self_fast/ \
TOP_K=12 \
CUDA_VISIBLE_DEVICES=4,5 \
bash run_mmmu_qwen35_attention_bypass_no_layer0.sh  --max-new-tokens 256 --task-field l2-category 
