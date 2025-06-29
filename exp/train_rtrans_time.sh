cd /extra/xielab0/shanlins/CoMa_code
python train_res_Timesformer.py \
    --name rtrans_general_test \
    --latent_dim 512\
    --n_layers 9\
    --n_heads 8\
    --gpu_id 0 \
    --dataset_name t2m \
    --batch_size 128 \
    --vq_name rvq_general \
    --cond_drop_prob 0.2 \
    --checkpoints_dir /extra/xielab0/shanlins/CoMa \
    --share_weight 