cd /extra/xielab0/shanlins/CoMa_code
# is_final_round
python edit_t2m_time_single.py \
    --gpu_id 0 \
    --ext co_l_2nd \
    -msec 0.,1.0 \
    --dataset_name t2m \
    --text_prompt "a person extends the left arm to the side and the right arm upwards."\
    --checkpoints_dir /extra/xielab0/shanlins/CoMa \
    --res_name rtrans_general_b_base\
    --name trans_general_simons  \
    --which_epoch net_best_top1.tar\
    --source_motion /red/ruogu.fang/shanlinsun/data/CoMA/editing/co_l/raw/1.npy\
    --edit_part 1\
    --text_l_arm "a person rasies his left arm upwards and over his head."\
    --text_r_arm "a person rasies his left arm upwards and over his head."\
    --text_l_leg "a person rasies his left arm upwards and over his head." \
    --text_r_leg "a person rasies his left arm upwards and over his head." \
    --motion_length 0 \
    --vq_model net_best_fid.tar\