CAPTION_DIR="/extra/xielab0/shanlins/CoMa/results/rebuttal/3/gen/caption"
VID_DIR="/extra/xielab0/shanlins/CoMa/results/rebuttal/3/gen/video"
PROMPT_DIR="/extra/xielab0/shanlins/CoMa/results/rebuttal/3/prompt"
INSTRUCTION_DIR="/extra/xielab0/shanlins/CoMa/results/rebuttal/3/gen/edit_instruction"
DEVICE="cuda:1"

cd motion_reviewer

python caption.py --caption_dir "$CAPTION_DIR" --vid_dir "$VID_DIR" --device "$DEVICE"

export OPENAI_API_KEY=""

python edit_suggestion_2nd.py --caption_dir "$CAPTION_DIR" --prompt_dir "$PROMPT_DIR" --instruction_dir "$INSTRUCTION_DIR"