import bpy
import numpy as np
import random
import os
import json
import copy
from mathutils import Vector, Euler

from utils import blender_utils, render_utils, image_utils
import torch
import logging

logger = logging.getLogger(__name__)


def generate_arbitrary_trajectory(num_frames, seed=None):
    if seed is not None:
        np.random.seed(seed)
    
    trajectory_type = np.random.choice(['sine_wave', 'circular', 'spiral', 'figure8', 'random_walk'])
    
    t = np.linspace(0, 1, num_frames)
    
    if trajectory_type == 'sine_wave':
        positions = np.zeros((num_frames, 3))
        positions[:, 0] = np.sin(2 * np.pi * t * np.random.uniform(1, 3)) * np.random.uniform(0.5, 1.5)
        positions[:, 1] = np.cos(2 * np.pi * t * np.random.uniform(1, 3)) * np.random.uniform(0.5, 1.5)
        positions[:, 2] = 2.0 - t * np.random.uniform(1.5, 3.0)
        
    elif trajectory_type == 'circular':
        radius = np.random.uniform(0.5, 1.5)
        positions = np.zeros((num_frames, 3))
        positions[:, 0] = radius * np.cos(2 * np.pi * t * np.random.uniform(0.5, 2.0))
        positions[:, 1] = radius * np.sin(2 * np.pi * t * np.random.uniform(0.5, 2.0))
        positions[:, 2] = 2.0 - t * np.random.uniform(0.5, 2.0)
        
    elif trajectory_type == 'spiral':
        radius_decay = np.linspace(1.5, 0.3, num_frames)
        positions = np.zeros((num_frames, 3))
        positions[:, 0] = radius_decay * np.cos(4 * np.pi * t)
        positions[:, 1] = radius_decay * np.sin(4 * np.pi * t)
        positions[:, 2] = 2.5 - t * 2.5
        
    elif trajectory_type == 'figure8':
        positions = np.zeros((num_frames, 3))
        positions[:, 0] = np.sin(2 * np.pi * t) * np.random.uniform(0.8, 1.5)
        positions[:, 1] = np.sin(4 * np.pi * t) * np.random.uniform(0.5, 1.0)
        positions[:, 2] = 2.0 - t * np.random.uniform(1.5, 2.5)
        
    else:
        num_keypoints = np.random.randint(4, 8)
        keypoint_frames = np.linspace(0, num_frames-1, num_keypoints).astype(int)
        keypoints = np.random.uniform(-1.5, 1.5, (num_keypoints, 3))
        keypoints[:, 2] = np.linspace(2.5, 0.0, num_keypoints)
        
        from scipy.interpolate import CubicSpline
        positions = np.zeros((num_frames, 3))
        for dim in range(3):
            cs = CubicSpline(keypoint_frames, keypoints[:, dim])
            positions[:, dim] = cs(np.arange(num_frames))
    
    rotations = np.zeros((num_frames, 3))
    for axis in range(3):
        if np.random.random() > 0.3:
            rot_speed = np.random.uniform(-np.pi, np.pi) * np.random.uniform(0.5, 3.0)
            rotations[:, axis] = t * rot_speed + np.random.uniform(0, 2*np.pi)
    
    return positions, rotations


def run(mesh_list, mesh_meta, envlight_path_list, shortname, prefix, FLAGS):
    
    cam_radius = FLAGS.radius_range[0] + np.random.uniform() * (FLAGS.radius_range[1] - FLAGS.radius_range[0])
    fovx = np.deg2rad(FLAGS.fov_range[0] + np.random.uniform() * (FLAGS.fov_range[1] - FLAGS.fov_range[0]))
    azimuth = np.random.uniform(*FLAGS.cam_phi_range)
    elevation = np.random.uniform(*FLAGS.cam_theta_range)
    if FLAGS.cam_t_range is not None:
        t = np.random.uniform(*FLAGS.cam_t_range, size=[3])
    else:
        t = np.zeros(3)

    cam_list = []
    for it in range(FLAGS.num_frames):
        cam_matrix = blender_utils.get_cam_matrix(azimuth, elevation, t, cam_radius)
        cam_list.append(cam_matrix)

    blender_utils.setup_realtime_camera_update(cam_list, cam_mode='MATRIX')
    blender_utils.setup_camera_settings(
        resolution_x=FLAGS.resolution[1], resolution_y=FLAGS.resolution[0], fov_rad=fovx,
    )

    object_trajectories = []
    for idx in range(1, len(mesh_list)):
        seed_for_obj = FLAGS.seed + idx if hasattr(FLAGS, 'seed') else None
        positions, rotations = generate_arbitrary_trajectory(FLAGS.num_frames, seed=seed_for_obj)
        object_trajectories.append({
            'positions': positions,
            'rotations': rotations
        })
        logger.info(f"Generated arbitrary trajectory for object {idx}")
    
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = FLAGS.num_frames
    
    for idx, traj in enumerate(object_trajectories):
        obj_idx = idx + 1
        if obj_idx >= len(mesh_list):
            break
            
        mesh_obj = mesh_list[obj_idx]
        if hasattr(mesh_obj, 'empty') and mesh_obj.empty is not None:
            empty = mesh_obj.empty
            
            if empty.animation_data:
                empty.animation_data_clear()
            
            for frame_idx in range(FLAGS.num_frames):
                frame_num = frame_idx + 1
                scene.frame_set(frame_num)
                
                pos = traj['positions'][frame_idx]
                empty.location = Vector(pos)
                empty.keyframe_insert(data_path="location", frame=frame_num)
                
                rot = traj['rotations'][frame_idx]
                empty.rotation_euler = Euler(rot, 'XYZ')
                empty.keyframe_insert(data_path="rotation_euler", frame=frame_num)
            
            logger.info(f"Applied {FLAGS.num_frames} keyframes to object {obj_idx}")
    
    object_transforms_per_frame = []
    
    ori_shortname = shortname
    blender_utils.setup_cycles_rendering(samples=FLAGS.spp, use_denoise=FLAGS.use_denoise, transparent_bg=FLAGS.transparent_bg)

    for lgt_i in range(FLAGS.num_lighting):
        prefix = f'{lgt_i:04d}.'
        shortname = ori_shortname
        if getattr(FLAGS, 'prefix_in_folder', False):
            shortname = f'{ori_shortname}.{lgt_i:04d}'
            prefix = ''
            os.makedirs(os.path.join(FLAGS.out_dir, shortname), exist_ok=True)

        save_folder = f"{FLAGS.out_dir}/{shortname}"

        if getattr(FLAGS, 'envlight_sample_weight', None) is not None:
            envlight_path = np.random.choice(envlight_path_list, p=FLAGS.envlight_sample_weight)
        else:
            envlight_path = random.choice(envlight_path_list)
        envmap_strength = np.random.uniform(*FLAGS.random_env_scale) if getattr(FLAGS, 'random_env_scale', None) is not None else FLAGS.env_scale
        envmap_flip = getattr(FLAGS, 'random_env_flip', False) and (random.random() > 0.5)
        envmap_rotation_y = random.uniform(0, 2*np.pi) if getattr(FLAGS, 'random_env_rotation', False) else 0.0

        if envmap_strength == 0.0 or FLAGS.env_scale == 0.0:
            bg_color = getattr(FLAGS, 'bg_color', [1.0, 1.0, 1.0])
            blender_utils.set_solid_color_background(color=tuple(bg_color), strength=1.0, add_uniform_light=False)
        else:
            blender_utils.set_envmap_texture(envlight_path, envmap_rotation_y, envmap_strength, envmap_flip)

        if lgt_i == 0:
            blender_utils.setup_render_passes(['normal', 'depth', 'diffcol', 'object', 'material'])
            blender_utils.setup_compositor_nodes(output_dir=save_folder, passes=['normal', 'depth'], suffix=f'.{0:04d}')
            blender_utils.render_albedo_and_material(output_dir=save_folder, passes=['albedo', 'orm'], suffix=f'.{0:04d}')
            
            if FLAGS.dump_features:
                object_names_for_mask = []
                for idx in range(1, len(mesh_list)):
                    if hasattr(mesh_list[idx], 'objs') and len(mesh_list[idx].objs) > 0:
                        for obj in mesh_list[idx].objs:
                            if obj.type == 'MESH':
                                object_names_for_mask.append(obj.name)
                logger.info(f"Masking {len(object_names_for_mask)} objects")
                blender_utils.setup_object_mask_output(output_dir=save_folder, object_names=object_names_for_mask, suffix=f'.{lgt_i:04d}')

        if lgt_i == 0 and getattr(FLAGS, 'export_object_motion', True):
            def capture_callback(frame_number):
                scene.frame_set(frame_number)
                bpy.context.view_layer.update()
                
                transforms = []
                for idx in range(len(mesh_list)):
                    if idx == 0:
                        transforms.append(None)
                        continue
                    
                    mesh_obj = mesh_list[idx]
                    if hasattr(mesh_obj, 'empty') and mesh_obj.empty is not None:
                        world_matrix = mesh_obj.empty.matrix_world.copy()
                        transforms.append(np.array(world_matrix))
                    else:
                        transforms.append(None)
                return transforms
            
            object_transforms_per_frame = blender_utils.render_all_frames(
                output_dir=save_folder, num_frames=FLAGS.num_frames, 
                suffix=f'rgb.{lgt_i:04d}', capture_transforms_callback=capture_callback
            )
        else:
            blender_utils.render_all_frames(output_dir=save_folder, num_frames=FLAGS.num_frames, suffix=f'rgb.{lgt_i:04d}')

        meta_dict = {
            'camera_angle_x': fovx,
            'cam_radius': cam_radius,
            'envmap': os.path.basename(envlight_path),
            'motion_type': 'arbitrary',
        }
        meta_frames = []
        for it in range(FLAGS.num_frames):
            meta_frame = {
                'transform_matrix': cam_list[it].tolist(),
                'elevation': float(elevation),
                'azimuth': float(azimuth),
                'envmap_rot': float(envmap_rotation_y),
                'envmap_strength': float(envmap_strength),
                'envmap_flip': bool(envmap_flip),
            }
            
            if getattr(FLAGS, 'export_object_motion', True) and len(object_transforms_per_frame) > it:
                obj_transforms = []
                for obj_idx, transform in enumerate(object_transforms_per_frame[it]):
                    if transform is not None and obj_idx > 0:
                        obj_name = mesh_meta[obj_idx].get('name', f'object_{obj_idx}') if obj_idx < len(mesh_meta) else f'object_{obj_idx}'
                        obj_transforms.append({
                            'object_id': obj_idx,
                            'object_name': obj_name,
                            'transform_matrix': transform.tolist()
                        })
                if len(obj_transforms) > 0:
                    meta_frame['object_transforms'] = obj_transforms
            
            meta_frames.append(meta_frame)
        meta_dict['frames'] = meta_frames
        meta_dict['file_path'] = shortname
        with open(os.path.join(FLAGS.out_dir, shortname, f'{prefix}meta.json'), 'w') as f:
            _meta_dict = copy.deepcopy(meta_dict)
            _meta_dict['mesh_list'] = mesh_meta
            json.dump(_meta_dict, f, indent=4)
