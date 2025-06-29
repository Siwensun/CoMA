cd /extra/xielab0/shanlins/CoMa_code
python edit_t2m_time.py \
    --gpu_id 0 \
    --ext abl \
    -msec 0.,1.0 \
    --text_prompt "a person spins on one foot with his right arm up and left arm forward"\
    --checkpoints_dir /extra/xielab0/shanlins/CoMa \
    --res_name rtrans_general_b_base\
    --name trans_general_simons\
    --edit_part 1 2\
    --motion_length 80 \
    --source_motion /extra/xielab0/shanlins/CoMa_code/generation/abl/joints/0/A_man_ran_forward.npy \
    --text_l_arm "a men kicks hard and fast" \
    --text_r_arm "a men kicks hard and fast" \
    --text_l_leg "a men kicks hard and fast" \
    --text_r_leg "a men kicks hard and fast" \
    # --res_name rtrans_multi\
    # --name trans_multi \
    #--use_res_model \
    # --res_name rtrans_general_b_base\
    # --name trans_general_simons\
    #a man raised his left hand to his chest
