
MOTION_DIR="/extra/xielab0/shanlins/CoMa/results/rebuttal/5/joints"
SAVE_DIR="/extra/xielab0/shanlins/CoMa/results/rebuttal/5/video"
TASK=0
DEVICE=0
GAP=1

START_MOTION=$((TASK * GAP)) # inclusive
END_MOTION=$((TASK * GAP + GAP)) # noninclusive


# Navigate to the appropriate directory
cd motion_reviewer/Render


echo "Starting rendering from $START_MOTION to $END_MOTION" 
/extra/xielab0/haoyum3/blender-2.93.18-linux-x64/blender --background --python render2video.py -- --cfg=./configs/render.yaml --dir="$MOTION_DIR" --mode=sequence --device="$DEVICE" --start="$START_MOTION" --end="$END_MOTION" --save_dir="$SAVE_DIR" --mesh
