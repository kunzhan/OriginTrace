echo $1
export CUDA_VISIBLE_DEVICES=$1


python OriginTrace_Qwen2VL.py \
    --batch_size 1 \
    --num_samples 200 \
    --input_res 224\
    --epsilon 16\
    --steps 1000 \
    --alpha 1.0\
    --sparsity_ratio 0.3\
    --beta_weight 30.0\
    --nsamples 100\
    --beta 0.001\
    --eps1 0.0005\
    --lamb 1.0 \
    --prune_data_path  "PATH/prune_OriginTrace_wanda_qwen.json"\
    --model_path "PATH/Qwen2-VL-2B-Instruct/"\
    --data_json_path "PATH/special_merge1000.json"\
    --output "PATH" \
    --cle_data_path  "PATH/imagenet/random_img/"
