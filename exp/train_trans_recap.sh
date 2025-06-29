cd /extra/xielab0/shanlins/CoMa_code
python train_t2m_Timesformer_recap.py \
    --name trans_challenge_recap \
    --latent_dim 512\
    --n_layers 9\
    --n_heads 8\
    --gpu_id 0 \
    --dataset_name t2m \
    --batch_size 128 \
    --vq_name rvq_general_challenge \
    --checkpoints_dir /extra/xielab0/shanlins/CoMa\
    --max_epoch 1000 \
    --base_name trans_general_challenge \
    --recap_name re-captions_4o\
