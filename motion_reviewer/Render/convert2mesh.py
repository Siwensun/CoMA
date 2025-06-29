from visualize.render_mesh import render2mesh
import os
import time
mesh_dir = '/extra/xielab0/shanlins/code_base/videochat/data/test/mesh'
os.makedirs(mesh_dir,exist_ok=True)
joint_dir = '/extra/xielab0/shanlins/code_base/videochat/data/test/motion'
device = '0'

for i in os.listdir(joint_dir):
    print(i)
    start = time.time()
    path = os.path.join(joint_dir,i)
    data = render2mesh(path, outdir=mesh_dir, device_id=device)
    end = time.time()
    print(end-start,'s')