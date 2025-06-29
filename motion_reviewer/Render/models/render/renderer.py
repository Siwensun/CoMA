"""
This script is borrowed from https://github.com/mkocabas/VIBE
 Adhere to their licence to use this script
 It has been modified
"""

import os
import math
import trimesh

import pyrender
import numpy as np
from pyrender.constants import RenderFlags
import pickle



class WeakPerspectiveCamera(pyrender.Camera):
    def __init__(self,
                 scale,
                 translation,
                 znear=pyrender.camera.DEFAULT_Z_NEAR,
                 zfar=None,
                 name=None):
        super(WeakPerspectiveCamera, self).__init__(
            znear=znear,
            zfar=zfar,
            name=name,
        )
        self.scale = scale
        self.translation = translation

    def get_projection_matrix(self, width=None, height=None):
        P = np.eye(4)
        P[0, 0] = self.scale[0]
        P[1, 1] = self.scale[1]
        P[0, 3] = self.translation[0] * self.scale[0]
        P[1, 3] = -self.translation[1] * self.scale[1]
        P[2, 2] = -1
        return P


class Renderer:
    def __init__(self, resolution=(224, 224), bg_color=[0, 0, 0, 0.5], orig_img=False, wireframe=False,floor=None,floor_pose=None):
        width, height = resolution
        self.background = np.zeros((height, width, 3))
        self.resolution = resolution
        

        self.orig_img = orig_img
        self.wireframe = wireframe
        self.renderer = pyrender.OffscreenRenderer(
            viewport_width=self.resolution[0],
            viewport_height=self.resolution[1],
            point_size=1.
        )
        # set the scene
        self.scene = pyrender.Scene(bg_color=bg_color, ambient_light=(0.4, 0.4, 0.4))
        
        light = pyrender.DirectionalLight(color=[1, 1, 1], intensity=350)
        self.floor = floor
        self.scene.add(self.floor, pose=floor_pose)
        light_pose = np.eye(4)
        light_pose[:3, 3] = np.array([0, -1, 1])
        self.scene.add(light, pose=light_pose)

        light_pose[:3, 3] = np.array([0, 1, 1])
        self.scene.add(light, pose=light_pose)
        
        light_pose[:3, 3] = np.array([1, 1, 2])
        self.scene.add(light, pose=light_pose)
        

    def render(self, vertices, faces,cam_pose=np.eye(4)):
        

        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0, aspectRatio=1.0)
        # right arm 0-2400, 14600-36000
        # left  arm 2400-4800, 36000-58000
        # right leg 4800-7200, 58000:79000
        # left leg 7200-9700, 79000:100000
        # head 9700-14600
        # trunk 100500:
        head_faces= faces[9700:14600]
        head_material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.1,
            alphaMode='OPAQUE',
            baseColorFactor=(0.3500, 0.0357, 0.0349, 1.1)  # Red color
        )
        mesh_head = trimesh.Trimesh(vertices=vertices, faces=head_faces)
        mesh_head = pyrender.Mesh.from_trimesh(mesh_head, material=head_material)
        mesh_node_head = self.scene.add(mesh_head, 'head_mesh')

        right_arm_faces= np.concatenate((faces[:2400],faces[14600:36000]))
        right_arm_material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.1,
            alphaMode='OPAQUE',
            baseColorFactor=(0.6500, 0.175, 0.0043, 1.1)  # Red color
        )
        mesh_right_arm = trimesh.Trimesh(vertices=vertices, faces=right_arm_faces)
        mesh_right_arm = pyrender.Mesh.from_trimesh(mesh_right_arm,            material=right_arm_material)
        mesh_node_right_arm = self.scene.add(mesh_right_arm, 'right_arm_mesh')


        left_arm_faces= np.concatenate((faces[2400:4800],faces[36000:58000]))
        left_arm_material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.1,
            alphaMode='OPAQUE',
            baseColorFactor=(0.0349, 0.3500, 0.0349, 1.1)  # Red color
        )
        mesh_left_arm = trimesh.Trimesh(vertices=vertices, faces=left_arm_faces)
        mesh_left_arm = pyrender.Mesh.from_trimesh(mesh_left_arm,          material=left_arm_material)
        mesh_node_left_arm = self.scene.add(mesh_left_arm, 'left_arm_mesh')


        right_leg_faces= np.concatenate((faces[4800:7200],faces[58000:79000]))
        right_leg_material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.1,
            alphaMode='OPAQUE',
            baseColorFactor=(0.018, 0.059, 0.600, 1.1)  # Red color
        )
        mesh_right_leg = trimesh.Trimesh(vertices=vertices, faces=right_leg_faces)
        mesh_right_leg = pyrender.Mesh.from_trimesh(mesh_right_leg,         material=right_leg_material)
        mesh_node_right_leg = self.scene.add(mesh_right_leg, 'right_leg_mesh')


        left_leg_faces= np.concatenate((faces[7200:9700],faces[79000:100500]))
        left_leg_material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.1,
            alphaMode='OPAQUE',
            baseColorFactor=(0.032, 0.325, 0.421, 1.1)  # Red color
        )
        mesh_left_leg = trimesh.Trimesh(vertices=vertices, faces=left_leg_faces)
        mesh_left_leg = pyrender.Mesh.from_trimesh(mesh_left_leg,       material=left_leg_material)
        mesh_node_left_leg =self.scene.add(mesh_left_leg, 'right_leg_mesh')



        trunk_faces= faces[100500:]
        trunk_material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.1,
            alphaMode='OPAQUE',
            baseColorFactor=(0.3, 0.3, 0.3, 1.1)  # Red color
        )
        mesh_trunk = trimesh.Trimesh(vertices=vertices, faces=trunk_faces)
        mesh_trunk = pyrender.Mesh.from_trimesh(mesh_trunk, material=trunk_material)
        mesh_node_trunk = self.scene.add(mesh_trunk, 'trunk_mesh')

        
        cam_node = self.scene.add(camera, pose=cam_pose)

        if self.wireframe:
            render_flags = RenderFlags.RGBA | RenderFlags.ALL_WIREFRAME
        else:
            render_flags = RenderFlags.RGBA
        rgb, _ = self.renderer.render(self.scene, flags=render_flags)
        
        if rgb.shape[-1]==4:
            output_img = rgb[:,:,:3]
        
        image = output_img.astype(np.uint8)

        self.scene.remove_node(mesh_node_head)
        self.scene.remove_node(mesh_node_right_arm)
        self.scene.remove_node(mesh_node_right_leg)
        self.scene.remove_node(mesh_node_left_arm)
        self.scene.remove_node(mesh_node_left_leg)
        self.scene.remove_node(mesh_node_trunk)
        self.scene.remove_node(cam_node)

        return image


def get_renderer(width, height,floor,floor_pose):
    renderer = Renderer(resolution=(width, height),
                        bg_color=[1, 1, 1, 0.5],
                        orig_img=False,
                        wireframe=False,
                        floor=floor,
                        floor_pose=floor_pose)
    return renderer
