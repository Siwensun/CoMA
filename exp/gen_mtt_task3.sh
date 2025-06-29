cd /extra/xielab0/shanlins/CoMa_code/

python gen_task_decomposition.py \
    --res_name rtrans_general_b_base \
    --dataset_name t2m \
    --name trans_general_simons \
    --checkpoints_dir /extra/xielab0/shanlins/CoMa \
    --gpu_id 0 \
    --cond_scale 4 \
    --time_steps 10 \
    --which_epoch latest.tar