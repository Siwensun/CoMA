cd /extra/xielab0/shanlins/CoMa_code
python blend_t2m_time_batch.py \
    --gpu_id 0 \
    --ext blend \
    --dataset_name t2m \
    --checkpoints_dir /extra/xielab0/shanlins/CoMa \
    --res_name rtrans_general_b_base\
    --name trans_general_simons \
    --which_epoch latest.tar\
    --source_dir /extra/xielab0/shanlins/CoMa/results/LLM/o3-mini/final/raw\
    --text_dir /extra/xielab0/shanlins/CoMa/results/LLM/o3-mini/prompt\
    --group_dir /extra/xielab0/shanlins/CoMa/results/LLM/o3-mini/group\
    --blend_dir /extra/xielab0/shanlins/CoMa/results/LLM/o3-mini/final\
    # --use_res_model \