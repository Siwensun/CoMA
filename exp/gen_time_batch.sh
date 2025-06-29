python gen_t2m_time_batch.py \
    --gpu_id 0 \
    --ext gen\
    --checkpoints_dir /extra/xielab0/shanlins/CoMa\
    --res_name rtrans_general_b_base\
    --name trans_general_simons \
    --which_epoch latest.tar\
    --text_path /extra/xielab0/shanlins/CoMa/results/rebuttal/4/prompt\
    --gen_dir /extra/xielab0/shanlins/CoMa/results/rebuttal/4
