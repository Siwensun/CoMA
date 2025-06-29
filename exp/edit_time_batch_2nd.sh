cd /extra/xielab0/shanlins/CoMa_code
# is_final_round
python edit_t2m_time_3parts.py\
    --gpu_id 1\
    --ext edit_2\
    --source_dir /home/shanlins/motionfix/data/motionfix-dataset/motionfix-smpl/new_joint_vecs\
    --instruction_dir /extra/xielab0/shanlins/CoMa/results/motion-fix/edit_instruction\
    --final_dir /extra/xielab0/shanlins/CoMa/results/motion-fix/final\
    --edit_dir /extra/xielab0/shanlins/CoMa/results/motion-fix\
    -msec 0.,1.0 \
    --motion_length 0 \
    --dataset_name t2m \
    --checkpoints_dir /extra/xielab0/shanlins/CoMa \
    --res_name rtrans_general_b_base\
    --name trans_general_simons \
    --which_epoch latest.tar\
    --vq_model net_best_fid.tar\
    --is_final_round
