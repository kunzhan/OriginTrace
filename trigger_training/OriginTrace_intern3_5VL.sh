echo $1
export CUDA_VISIBLE_DEVICES=$1


# InternVL3.5-2B
python OriginTrace_intern3_5VL.py \
    --batch_size 1 \
    --num_samples 200 \
    --input_res 224\
    --epsilon 16\
    --steps 1000 \
    --alpha 1.0\
    --sparsity_ratio 0.7\
    --beta_weight 3.0\
    --nsamples 100\
    --beta 0.001\
    --eps1 0.0005\
    --lamb 1.0\
    --prune_data_path  "PATH/prune_OriginTrace_wanda_internvl.json"\
    --model_path "PATH/InternVL3_5-2B-HF/"\
    --data_json_path "PATH/special_merge1000.json"\
    --output "PATH" \
    --cle_data_path  "PATH/imagenet/random_img/"



# InternVL3.5-8B
python OriginTrace_intern3_5VL.py \
    --batch_size 1 \
    --num_samples 200 \
    --input_res 224\
    --epsilon 16\
    --steps 1000 \
    --alpha 1.0\
    --sparsity_ratio 0.3\
    --beta_weight 10.0\
    --nsamples 100\
    --beta 0.001\
    --eps1 0.0005\
    --lamb 1.0\
    --prune_data_path  "PATH/prune_OriginTrace_wanda_internvl.json"\
    --model_path "PATH/InternVL3_5-8B-HF/"\
    --data_json_path "PATH/special_merge1000.json"\
    --output "PATH" \
    --cle_data_path  "PATH/imagenet/random_img/"
