cd /extra/xielab0/shanlins/CoMa_code

python train_vq_multi.py \
    --name rvq_multi_challenge \
    --gpu_id 0 \
    --dataset_name t2m \
    --batch_size 256 \
    --num_quantizers 6 \
    --max_epoch 30 \
    --quantize_dropout_prob 0.2 \
    --gamma 0.05 \
    --lr 1e-4 \
    --code_dim 512\
    --nb_code 512\
    --commit 0.02\
    --checkpoints_dir /extra/xielab0/shanlins/CoMa\