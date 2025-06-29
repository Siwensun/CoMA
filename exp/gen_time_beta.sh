cd /extra/xielab0/shanlins/CoMa_code
python gen_t2m_time_beta.py \
    --gpu_id 0 \
    --ext beta \
    --checkpoints_dir /extra/xielab0/shanlins/CoMa \
    --res_name rtrans_general_b_base\
    --name trans_general_simons \
    --text_prompt "a person stands." "a person punches forward with their right arm." "  "\
    --generate_part "[[2,3],[1],[0]]" \
    --motion_length 120