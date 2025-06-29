cd ../
python gen_t2m_time.py \
    --gpu_id 0 \
    --ext abl \
    --checkpoints_dir /extra/xielab0/shanlins/CoMa \
    --res_name rtrans_general_b_base\
    --name trans_general_simons \
    --text_prompt "A man runs forward" "A man walks forward"\
    --motion_length 80 120
#/extra/xielab0/shanlins/CoMa_code/exp 