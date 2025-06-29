import numpy as np
import imageio
import os
import argparse
import trimesh
import pyrender
from tqdm import tqdm
from renderer import get_renderer
import matplotlib.pyplot as plt
from shapely import geometry
import time
import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'

def render_video(vertices,
                 faces,
                 key,
                 action,
                 renderer,
                 savepath,
                 cam_pose,
                 cams=(0.75, 0.75, 0, 0.1),
                 color=[0.11, 0.53, 0.8]):
    #  cams=(0.75, 0.75, 0, 0.10), color=[165.0/255,112/255,140/255]):
    # center the first frame
    
    imgs = []
    num_frame = vertices.shape[0]
    # for mesh in meshes:
    root = vertices[0][0]
    for i in tqdm(range(num_frame), desc=f"Visualize {key}, action {action}"):
        # prepare cams
        
        vertice = vertices[i]
        cur_root = vertice[0]
        diff_x = cur_root[0] - root[0]
        diff_y = cur_root[1] - root[1]
        root = cur_root
        cam_pose[0,3] += diff_x
        cam_pose[1,3] += diff_y
        face = faces[i]
        if i == 0:
            mesh = trimesh.Trimesh(vertices=vertice, faces=face)
            mesh.export('/extra/xielab0/shanlins/code_base/videochat/data/joint/video/data.obj')
        img = renderer.render(vertice,
                              face,
                              cam_pose=cam_pose)
        imgs.append(img)

    imgs = np.array(imgs)

    writer = imageio.get_writer(savepath, fps=30)
    for cimg in imgs:
        writer.append_data(cimg)
    writer.close()

def get_rotation(theta_x,theta_y,theta_z, x, y, z):
    came_pose = np.array([
    [1, 0, 0, 0],
    [0, 1,0,0],
    [0,0,1,0],
    [0, 0, 0, 1]
    ])
    trans = np.array(
        [
            [1,0,0,x],
            [0,1,0,y],
            [0,0,1,z],
            [0,0,0,1]
        ]
    )
    rotation_x = np.array([
    [1, 0, 0, 0],
    [0, np.cos(theta_x), -np.sin(theta_x), 0],
    [0, np.sin(theta_x), np.cos(theta_x), 0],
    [0, 0, 0, 1]
    ])
    rotation_y = np.array([
    [np.cos(theta_y), 0, np.sin(theta_y), 0],
    [0, 1, 0, 0],
    [-np.sin(theta_y), 0, np.cos(theta_y), 0],
    [0, 0, 0, 1]
    ])
    rotation_z = np.array([
    [np.cos(theta_z), -np.sin(theta_z), 0, 0],
    [np.sin(theta_z), np.cos(theta_z), 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
    ])
    came_pose = np.dot(trans,np.dot(rotation_z, np.dot(rotation_x, np.dot(rotation_y, came_pose))))
    return came_pose
  
def T(degree):
    return degree / 180 * np.pi   

def main():
    input_dir = '/extra/xielab0/shanlins/code_base/videochat/Render/data/joint'
    savefolder = '/extra/xielab0/shanlins/code_base/videochat/Render/data/results'
    os.makedirs(savefolder, exist_ok=True)

    width = 1024
    height = 1024
    for i in os.listdir(input_dir):
        if i.endswith('.npz'):
            start = time.time()
            key = i.split('.')[0]
            ve_path = os.path.join(input_dir,i)
            data = np.load(ve_path)
            vertices = data['vertices']
            
            vertices[..., 1] -= vertices[..., 1].min()
            minx, miny, minz = vertices.min(axis=(0, 1))
            maxx, maxy, maxz = vertices.max(axis=(0, 1))
            minx = minx - 0.5
            maxx = maxx + 0.5
            miny = miny - 0.5
            maxy = maxy + 0.5
            #vertices = vertices[..., [2, 0, 1]]
            faces = data['faces']
            floor = geometry.Polygon([[minx, miny], [minx, maxy], [maxx, maxy],
                                      [maxx, miny]])
            floor = trimesh.creation.extrude_polygon(floor, 1e-5)
            floor.visual.face_colors = [0, 0, 0, 0.4]
            floor_render = pyrender.Mesh.from_trimesh(floor, smooth=False)
            floor_pose = get_rotation(T(0),T(0),T(0),0,miny,0)

            root = vertices[0][0]
            d_x = 80 # 
            d_y = 0  # 
            d_z = 80
            theta_x = T(d_x) 
            theta_y = T(d_y)
            theta_z = T(d_z)
            x, y, z = root[0] + 3.6, root[1] -0.5, root[2] + 0.5
            came_pose = get_rotation(theta_x,theta_y,theta_z,x,y,z)
            
            
            renderer = get_renderer(width, height,floor=floor_render,floor_pose=floor_pose)

            action = '{:}_{:}_{:}'.format(d_x,d_y,d_z)

            path = os.path.join(savefolder,
                                    "action{}_{}.mp4".format(action, key))
            
            render_video(vertices,faces, key, action, renderer, path,came_pose)

            end = time.time()
            print(end-start,'s')
            
if __name__ == "__main__":
    main()
