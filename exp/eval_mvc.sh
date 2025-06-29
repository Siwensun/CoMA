PRED_PATH=/extra/xielab0/shanlins/CoMa/results/caption/motionagent/pred.txt
GT_PATH=/extra/xielab0/shanlins/CoMa/results/caption/motionagent/gt_captions.txt
OUTPUT_PATH=/extra/xielab0/shanlins/CoMa/results/caption/motionagent

cd motion_reviewer


export OPENAI_API_KEY=""

python eval_mvc.py --pred_path $PRED_PATH  --gt_path $GT_PATH --output_path $OUTPUT_PATH