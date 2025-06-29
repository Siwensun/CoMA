cd /extra/xielab0/shanlins/CoMa_code
# is_final_round
python edit_t2m_time_batch.py \
    --gpu_id 0 \
    --ext sequential\
    --source_dir /red/ruogu.fang/shanlinsun/data/CoMA/generation/sequential/raw\
    --instruction_dir /red/ruogu.fang/shanlinsun/data/CoMA/generation/sequential/edit_instruction\
    --final_dir /red/ruogu.fang/shanlinsun/data/CoMA/editing/sequential_final\
    --edit_dir /red/ruogu.fang/shanlinsun/data/CoMA/editing\
    -msec 0.,1.0 \
    --dataset_name t2m \
    --checkpoints_dir /extra/xielab0/shanlins/CoMa \
    --res_name rtrans_general_b_base\
    --name trans_general_simons \
    --which_epoch net_best_top1.tar\
    --motion_length 0 \
    --vq_model net_best_fid.tar\
