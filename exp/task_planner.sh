cd task_planner

TEXTS_PATH=/extra/xielab0/shanlins/CoMa/results/rebuttal/4/prompts.txt
TASK_DIR=/extra/xielab0/shanlins/CoMa/results/rebuttal/4

export OPENAI_API_KEY=""

python task_planner.py --texts_path $TEXTS_PATH --task_dir $TASK_DIR