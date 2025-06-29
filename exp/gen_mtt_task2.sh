cd /extra/xielab0/shanlins/CoMa_code/

python gen_mtt.py \
    --res_name rtrans_general_b_base \
    --dataset_name t2m \
    --name trans_general_simons \
    --checkpoints_dir /extra/xielab0/shanlins/CoMa \
    --gpu_id 1 \
    --cond_scale 4 \
    --time_steps 10 \
    --which_epoch latest.tar