import glob
import json
import logging
import os
import random
import shutil
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import bpy
import mathutils
import imageio
from omegaconf import DictConfig

from utils import blender_utils

logger = logging.getLogger(__name__)


def load_trajectory_from_json(json_path: str) -> Dict[str, Any]:
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    logger.info(f"Loaded trajectory from {json_path}")
    logger.info(f"  - Number of frames: {len(data['frames'])}")
    logger.info(f"  - Camera angle: {data.get('camera_angle_x', 'N/A')}")
    logger.info(f"  - Environment map: {data.get('envmap', 'N/A')}")
    
    if 'frames' in data and len(data['frames']) > 0:
        first_frame = data['frames'][0]
        if 'object_transforms' in first_frame:
            for obj_data in first_frame['object_transforms']:
                logger.info(f"  - Object {obj_data['object_id']}: {obj_data['object_name']}")
    
    return data


def apply_transform_to_object(obj_container, transform_matrix: List[List[float]]):
    matrix = mathutils.Matrix(transform_matrix)
    
    if hasattr(obj_container, 'objs') and len(obj_container.objs) > 0:
        mesh_obj = obj_container.objs[0]
        mesh_obj.matrix_world = matrix
    else:
        obj_container.empty.matrix_world = matrix


def render_scene_with_trajectory(
    FLAGS: DictConfig,
    mesh_objs: List,
    cam: bpy.types.Object,
    out_dir: Path,
    trajectory_data: Dict[str, Any],
    use_trajectory_camera: bool = True,
    use_trajectory_lighting: bool = True,
    object_index: int = 0
):
    scene = bpy.context.scene
    frames = trajectory_data['frames']
    num_frames = len(frames)
    
    blender_utils.setup_cycles_rendering(
        samples=FLAGS.spp,
        use_denoise=FLAGS.use_denoise,
        transparent_bg=getattr(FLAGS, 'transparent_bg', True)
    )
    
    scene.render.resolution_x = FLAGS.resolution[1]
    scene.render.resolution_y = FLAGS.resolution[0]
    scene.render.resolution_percentage = 100
    
    if num_frames != FLAGS.num_frames:
        logger.warning(f"Trajectory has {num_frames} frames but FLAGS.num_frames={FLAGS.num_frames}")
        logger.warning(f"Using min({num_frames}, {FLAGS.num_frames}) frames")
        num_frames = min(num_frames, FLAGS.num_frames)
    
    if 'object_transforms' not in frames[0]:
        raise ValueError("Trajectory JSON does not contain object_transforms!")
    
    if len(frames[0]['object_transforms']) <= object_index:
        raise ValueError(
            f"Trajectory only has {len(frames[0]['object_transforms'])} objects, "
            f"but object_index={object_index} requested"
        )
    
    source_obj_name = frames[0]['object_transforms'][object_index]['object_name']
    logger.info(f"Replicating trajectory from object: {source_obj_name}")
    logger.info(f"Applying to {len(mesh_objs)} new object(s)")
    
    env_scale = getattr(FLAGS, 'env_scale', 1.0)
    bg_color = getattr(FLAGS, 'bg_color', [1.0, 1.0, 1.0])
    
    if env_scale == 0.0:
        logger.info(f"Using solid color background: {bg_color}")
        blender_utils.set_solid_color_background(color=tuple(bg_color), strength=1.0, add_uniform_light=True)
    else:
        if use_trajectory_lighting:
            envmap_name = trajectory_data.get('envmap', None)
            if envmap_name:
                envmap_dir = Path(FLAGS.envlight) if hasattr(FLAGS, 'envlight') else Path('data/envmaps')
                envmap_path = envmap_dir / envmap_name
                if not envmap_path.exists():
                    logger.warning(f"Envmap not found: {envmap_path}, trying without directory")
                    envmap_path = Path(envmap_name)
                
                blender_utils.set_envmap_texture(
                    str(envmap_path),
                    rotation=frames[0].get('envmap_rot', 0.0),
                    strength=frames[0].get('envmap_strength', 1.0) * env_scale,
                    flip=frames[0].get('envmap_flip', False)
                )
        else:
            if hasattr(FLAGS, 'envlight') and FLAGS.envlight:
                envlight_dir = Path(FLAGS.envlight)
                envlight_files = list(envlight_dir.glob('*.hdr')) + list(envlight_dir.glob('*.exr'))
                if envlight_files:
                    envmap_path = random.choice(envlight_files)
                    envmap_strength = random.uniform(*FLAGS.random_env_scale) if hasattr(FLAGS, 'random_env_scale') else 1.0
                    envmap_flip = random.random() > 0.5 if getattr(FLAGS, 'random_env_flip', False) else False
                    envmap_rotation = random.uniform(0, 2 * 3.14159) if getattr(FLAGS, 'random_env_rotation', False) else 0.0
                    blender_utils.set_envmap_texture(str(envmap_path), envmap_rotation, envmap_strength * env_scale, envmap_flip)
    
    metadata = {
        "camera_angle_x": trajectory_data.get('camera_angle_x', 0.785398),
        "cam_radius": trajectory_data.get('cam_radius', 3.0),
        "envmap": trajectory_data.get('envmap', 'unknown'),
        "source_trajectory": str(FLAGS.trajectory_json),
        "source_object": source_obj_name,
        "frames": []
    }
    
    captured_transforms = []
    
    def capture_callback(frame_number: int):
        frame_data = {
            "object_transforms": []
        }
        
        for obj_idx, mesh_obj in enumerate(mesh_objs):
            if obj_idx == 0:
                continue
                
            if hasattr(mesh_obj, 'objs') and len(mesh_obj.objs) > 0:
                actual_obj = mesh_obj.objs[0]
            else:
                actual_obj = mesh_obj.empty
            
            transform = {
                "object_id": obj_idx,
                "object_name": getattr(mesh_obj, 'path', f'object_{obj_idx}'),
                "transform_matrix": [list(row) for row in actual_obj.matrix_world]
            }
            frame_data["object_transforms"].append(transform)
        
        captured_transforms.append(frame_data)
    
    logger.info(f"Starting trajectory replay render ({num_frames} frames)")
    
    dump_features = getattr(FLAGS, 'dump_features', False)
    if dump_features:
        logger.info("Setting up render passes for depth, normal, albedo, and masks...")
        blender_utils.setup_render_passes(['normal', 'depth', 'diffcol', 'object', 'material'])
        blender_utils.setup_compositor_nodes(output_dir=str(out_dir), passes=['normal', 'depth'], suffix='.0000')
        
        object_names_for_mask = []
        for obj_idx, mesh_obj in enumerate(mesh_objs):
            if obj_idx == 0:
                continue
            if hasattr(mesh_obj, 'objs') and len(mesh_obj.objs) > 0:
                for obj in mesh_obj.objs:
                    if obj.type == 'MESH':
                        object_names_for_mask.append(obj.name)
                        logger.info(f"Will mask object: {obj.name}")
        logger.info(f"Masking {len(object_names_for_mask)} objects explicitly")
        blender_utils.setup_object_mask_output(output_dir=str(out_dir), object_names=object_names_for_mask, suffix='.0000')
    
    envmap_path_str = None
    if use_trajectory_lighting:
        envmap_name = trajectory_data.get('envmap', None)
        if envmap_name:
            envmap_dir = Path(FLAGS.envlight) if hasattr(FLAGS, 'envlight') else Path('data/envmaps')
            envmap_path = envmap_dir / envmap_name
            if not envmap_path.exists():
                envmap_path = Path(envmap_name)
            envmap_path_str = str(envmap_path)
    
    all_meta = []
    for frame_idx in range(num_frames):
        frame_number = frame_idx + 1
        frame_data = frames[frame_idx]
        
        scene.frame_set(frame_number)
        
        if use_trajectory_camera:
            cam_matrix = mathutils.Matrix(frame_data['transform_matrix'])
            cam.matrix_world = cam_matrix
        else:
            blender_utils.randomize_camera(cam, FLAGS)
        
        if use_trajectory_lighting and envmap_path_str and 'envmap_rot' in frame_data:
            blender_utils.set_envmap_texture(
                envmap_path_str,
                rotation=frame_data.get('envmap_rot', 0.0),
                strength=frame_data.get('envmap_strength', 1.0),
                flip=frame_data.get('envmap_flip', False)
            )
        
        source_transform = frame_data['object_transforms'][object_index]['transform_matrix']
        for obj_idx, mesh_obj in enumerate(mesh_objs):
            if obj_idx == 0:
                continue
            apply_transform_to_object(mesh_obj, source_transform)
        
        bpy.context.view_layer.update()
        
        capture_callback(frame_number)
        
        render_path = out_dir / f"{frame_idx:04d}.rgb.png"
        scene.render.filepath = str(render_path)
        bpy.ops.render.render(write_still=True)
        
        logger.info(f"Rendered frame {frame_number}/{num_frames}")
        
        frame_meta = {
            "transform_matrix": [list(row) for row in cam.matrix_world],
            "elevation": frame_data.get('elevation', 0.0),
            "azimuth": frame_data.get('azimuth', 0.0),
            "envmap_rot": frame_data.get('envmap_rot', 0.0),
            "envmap_strength": frame_data.get('envmap_strength', 1.0),
            "envmap_flip": frame_data.get('envmap_flip', False),
            "object_transforms": captured_transforms[frame_idx]["object_transforms"]
        }
        all_meta.append(frame_meta)
    
    metadata['frames'] = all_meta
    
    if dump_features:
        logger.info("Rendering albedo and material passes...")
        blender_utils.render_albedo_and_material(output_dir=str(out_dir), passes=['albedo', 'orm'], suffix='.0000')
    
    meta_path = out_dir / "0000.meta.json"
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    logger.info(f"Saved metadata to {meta_path}")
    
    rgb_list = sorted(glob.glob(str(out_dir / "*.rgb.png")))
    if rgb_list:
        video_path = out_dir / "0000.rgb.mp4"
        fps = getattr(FLAGS, 'video_fps', 24)
        
        with imageio.get_writer(str(video_path), fps=float(fps)) as writer:
            for frame_path in rgb_list:
                try:
                    import imageio.v3 as iio
                    frame = iio.imread(frame_path)
                except:
                    frame = imageio.imread(frame_path)
                
                if frame is None:
                    continue
                    
                if frame.dtype.kind == 'f':
                    frame = np.clip(frame, 0.0, 1.0)
                    frame = (frame * 255.0 + 0.5).astype(np.uint8)
                elif frame.dtype != np.uint8:
                    frame = np.clip(frame, 0, 255).astype(np.uint8)
                    
                if frame.ndim == 2:
                    frame = np.repeat(frame[..., None], 3, axis=-1)
                    
                writer.append_data(frame)
        
        logger.info(f"Wrote video: {video_path}")
    
    if dump_features:
        mask_list = sorted(glob.glob(str(out_dir / "mask.*.jpg")))
        if mask_list and len(mask_list) == len(rgb_list):
            logger.info(f"Generating masked video from {len(mask_list)} masks...")
            masked_video_path = out_dir / "0000.masked.mp4"
            
            try:
                import imageio.v3 as iio
                from PIL import Image
            except:
                import imageio as imageio_fallback
            
            with imageio.get_writer(str(masked_video_path), fps=float(fps)) as writer:
                for rgb_path, mask_path in zip(rgb_list, mask_list):
                    try:
                        rgb_frame = iio.imread(rgb_path) if 'iio' in locals() else imageio.imread(rgb_path)
                        
                        mask_frame = iio.imread(mask_path) if 'iio' in locals() else imageio.imread(mask_path)
                        
                        if rgb_frame.dtype != np.uint8:
                            rgb_frame = np.clip(rgb_frame, 0.0, 1.0)
                            rgb_frame = (rgb_frame * 255.0).astype(np.uint8)
                        
                        if mask_frame.dtype != np.uint8:
                            mask_frame = np.clip(mask_frame, 0.0, 1.0)
                            mask_frame = (mask_frame * 255.0).astype(np.uint8)
                        
                        if rgb_frame.ndim == 2:
                            rgb_frame = np.repeat(rgb_frame[..., None], 3, axis=-1)
                        elif rgb_frame.shape[2] == 4:
                            rgb_frame = rgb_frame[:, :, :3]
                        
                        if mask_frame.ndim == 3:
                            mask_frame = mask_frame[:, :, 0]
                        
                        if mask_frame.shape[:2] != rgb_frame.shape[:2]:
                            from PIL import Image
                            mask_pil = Image.fromarray(mask_frame)
                            mask_pil = mask_pil.resize((rgb_frame.shape[1], rgb_frame.shape[0]), Image.LANCZOS)
                            mask_frame = np.array(mask_pil)
                        
                        mask_normalized = mask_frame.astype(np.float32) / 255.0
                        masked_rgb = (rgb_frame.astype(np.float32) * mask_normalized[..., None]).astype(np.uint8)
                        
                        writer.append_data(masked_rgb)
                        
                    except Exception as e:
                        logger.warning(f"Failed to process frame {rgb_path}: {e}")
                        continue
            
            logger.info(f"Wrote masked video: {masked_video_path}")
        else:
            logger.warning(f"Mask count ({len(mask_list)}) doesn't match RGB count ({len(rgb_list)}), skipping masked video")
    
    data_dir = getattr(FLAGS, 'data_dir', None)
    pair_name = getattr(FLAGS, 'pair_name', None)
    
    if data_dir and pair_name:
        logger.info(f"Organizing video pair into: {data_dir}/{pair_name}")
        
        pair_dir = Path(data_dir) / pair_name
        pair_dir.mkdir(parents=True, exist_ok=True)
        
        replay_video = out_dir / "0000.rgb.mp4"
        replay_masked = out_dir / "0000.masked.mp4"
        replay_meta = out_dir / "0000.meta.json"
        
        if replay_video.exists():
            shutil.copy2(replay_video, pair_dir / "replay.rgb.mp4")
            logger.info(f"Copied: replay.rgb.mp4")
        
        if replay_masked.exists():
            shutil.copy2(replay_masked, pair_dir / "replay.masked.mp4")
            logger.info(f"Copied: replay.masked.mp4")
        
        if replay_meta.exists():
            shutil.copy2(replay_meta, pair_dir / "replay.meta.json")
            logger.info(f"Copied: replay.meta.json")
        
        traj_json_path = Path(FLAGS.trajectory_json)
        original_dir = traj_json_path.parent
        
        original_video = original_dir / "0000.rgb.mp4"
        original_meta = original_dir / "0000.meta.json"
        
        if original_video.exists():
            shutil.copy2(original_video, pair_dir / "original.rgb.mp4")
            logger.info(f"Copied: original.rgb.mp4")
        else:
            logger.warning(f"Original video not found: {original_video}")
        
        if original_meta.exists():
            shutil.copy2(original_meta, pair_dir / "original.meta.json")
            logger.info(f"Copied: original.meta.json")
        else:
            logger.warning(f"Original metadata not found: {original_meta}")
        
        logger.info(f"Video pair organized in: {pair_dir}")
    
    cleanup_intermediates = getattr(FLAGS, 'cleanup_intermediates', True)
    if cleanup_intermediates:
        logger.info("Cleaning up intermediate files, keeping only videos and metadata...")
        
        keep_patterns = ['*.mp4', '*.meta.json']
        keep_files = set()
        for pattern in keep_patterns:
            keep_files.update(glob.glob(str(out_dir / pattern)))
        
        all_files = glob.glob(str(out_dir / "*"))
        removed_count = 0
        for file_path in all_files:
            if file_path not in keep_files and Path(file_path).is_file():
                try:
                    os.remove(file_path)
                    removed_count += 1
                except Exception as e:
                    logger.warning(f"Failed to remove {file_path}: {e}")
        
        logger.info(f"Removed {removed_count} intermediate files")
        logger.info(f"Kept: {', '.join([Path(f).name for f in keep_files])}")
    
    return metadata


def run(mesh_list, mesh_meta, envlight_path_list, shortname, prefix, FLAGS):
    if not hasattr(FLAGS, 'trajectory_json') or not FLAGS.trajectory_json:
        raise ValueError("trajectory_json must be specified in config!")
    
    trajectory_path = Path(FLAGS.trajectory_json)
    if not trajectory_path.exists():
        raise FileNotFoundError(f"Trajectory file not found: {trajectory_path}")
    
    trajectory_data = load_trajectory_from_json(str(trajectory_path))
    
    use_trajectory_camera = getattr(FLAGS, 'use_trajectory_camera', True)
    use_trajectory_lighting = getattr(FLAGS, 'use_trajectory_lighting', True)
    object_index = getattr(FLAGS, 'source_object_index', 0)
    
    logger.info(f"Trajectory Replay Configuration:")
    logger.info(f"  - Use trajectory camera: {use_trajectory_camera}")
    logger.info(f"  - Use trajectory lighting: {use_trajectory_lighting}")
    logger.info(f"  - Source object index: {object_index}")
    logger.info(f"  - Number of objects: {len(mesh_list)}")
    
    cam = bpy.data.objects.get('Camera')
    if cam is None:
        cam = bpy.data.cameras.new('Camera')
        cam_obj = bpy.data.objects.new('Camera', cam)
        bpy.context.collection.objects.link(cam_obj)
        bpy.context.scene.camera = cam_obj
        cam = cam_obj
    
    if FLAGS.prefix_in_folder:
        out_dir = Path(FLAGS.out_dir) / shortname / prefix
    else:
        out_dir = Path(FLAGS.out_dir) / shortname
    out_dir.mkdir(parents=True, exist_ok=True)
    
    render_scene_with_trajectory(
        FLAGS=FLAGS,
        mesh_objs=mesh_list,
        cam=cam,
        out_dir=out_dir,
        trajectory_data=trajectory_data,
        use_trajectory_camera=use_trajectory_camera,
        use_trajectory_lighting=use_trajectory_lighting,
        object_index=object_index
    )

