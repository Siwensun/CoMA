cd /extra/xielab0/shanlins/CoMa_code
python eval_pipeline.py \
    --res_name rtrans_general_clg_rec\
    --dataset_name t2m \
    --name trans_group \
    --checkpoints_dir /extra/xielab0/shanlins/CoMa/ \
    --gpu_id 0 \
    --cond_scale 4 \
    --time_steps 10 \
    --ext evaluation \
    --recap_name re-captions_4o \
    --is_recap \