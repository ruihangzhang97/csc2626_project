import os
import bpy
import math
import random
import mathutils
from mathutils import Vector, Quaternion, Matrix
import numpy as np
import logging
import glob
logger = logging.getLogger(__name__)

PI_2 = 1.5707963267948966

class ObjContainer:
    def __init__(self, appended_objs, with_empty=True, recenter=True, rescale=True, file_name=None):
        self.objs = appended_objs
        self.empty = None
        self.recenter = recenter
        self.rescale = rescale
        self.file_name=file_name
        
        appended_obj_name = appended_objs[0].name
        if with_empty:
            empty_name = f"{appended_obj_name}_root"
            self.empty = bpy.data.objects.new(empty_name, None)
            bpy.context.collection.objects.link(self.empty)
            for obj in appended_objs:
                obj.parent = self.empty
        
        self.aabb = self.get_aabb()
        min_corner, max_corner = self.aabb
        center = (min_corner + max_corner) * 0.5
 
        if recenter:
            for obj in appended_objs:
                obj.location = obj.location - center
            self.aabb = self.get_aabb()

        if rescale:
            vmin, vmax = self.aabb
            scale_factor = 1.0 / max(vmax - vmin)
            if with_empty:
                self.empty.scale = self.empty.scale * scale_factor
            else:
                for obj in appended_objs:
                    obj.scale = obj.scale * scale_factor
            self.aabb = self.get_aabb()

    def get_aabb(self):
        try:
            bpy.context.view_layer.update()
        except Exception:
            pass

        min_corner = Vector((float('inf'), float('inf'), float('inf')))
        max_corner = Vector((float('-inf'), float('-inf'), float('-inf')))
        
        for obj in self.objs:
            if not hasattr(obj, "bound_box") or obj.bound_box is None:
                continue
            for v in obj.bound_box:
                world_v = obj.matrix_world @ Vector(v)
                min_corner = Vector((min(min_corner[i], world_v[i]) for i in range(3)))
                max_corner = Vector((max(max_corner[i], world_v[i]) for i in range(3)))

        return (min_corner, max_corner)

    def join_meshes(self):
        mesh_objs = [
            o
            for o in self.objs
            if getattr(o, "type", None) == "MESH" and o.data is not None
        ]
        if len(mesh_objs) <= 1:
            return

        others = [o for o in self.objs if o not in mesh_objs]
        prev_active = bpy.context.view_layer.objects.active
        try:
            bpy.ops.object.select_all(action="DESELECT")
            for o in mesh_objs:
                o.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]
            if mesh_objs[0].mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            bpy.ops.object.join()
            joined = bpy.context.active_object
            if joined is None or joined.type != "MESH":
                logger.warning("join_meshes: join() did not yield a mesh; leaving objs unchanged")
                return
            self.objs = others + [joined]
            if self.empty is not None:
                mw = joined.matrix_world.copy()
                joined.parent = self.empty
                joined.matrix_world = mw
            bpy.context.view_layer.update()
            self.aabb = self.get_aabb()
            logger.info("join_meshes: merged %d mesh parts into one object", len(mesh_objs))
        except Exception as e:
            logger.warning("join_meshes failed (%s); physics may still use separate bodies per part", e)
        finally:
            try:
                bpy.ops.object.select_all(action="DESELECT")
            except Exception:
                pass
            if prev_active and prev_active.name in bpy.data.objects:
                bpy.context.view_layer.objects.active = prev_active

    def apply_transform(self, translation, rotation=0, scale=1, move_empty=True):
        vec_location = Vector(translation)
        if self.empty is not None and move_empty:
            self.empty.scale = self.empty.scale * scale
            self.empty.location = self.empty.location + vec_location
            self.empty.rotation_euler[2] = self.empty.rotation_euler[2] + rotation
        else:
            for obj in self.objs:
                obj.scale = obj.scale * scale
                obj.location = obj.location + vec_location
                obj.rotation_euler[2] = obj.rotation_euler[2] + rotation

        self.aabb = self.get_aabb()

    def apply_texture(self, texture_dir, texture_scale=1.0, emissive=False):
        texture_dir = os.path.abspath(texture_dir)
        if not os.path.exists(texture_dir):
            logger.warning(f"Texture directory does not exist: {texture_dir}")
            return
        
        material = self._create_material_from_textures(texture_dir, texture_scale, emissive=emissive)
        
        for obj in self.objs:
            if obj.data and hasattr(obj.data, 'materials'):
                obj.data.materials.clear()
                obj.data.materials.append(material)
    
    def _create_material_from_textures(self, texture_dir, texture_scale=1.0, emissive=False):
        texture_dir = os.path.abspath(texture_dir)
        texture_name = os.path.basename(texture_dir)
        material = bpy.data.materials.new(name=f"tex_{texture_name}")
        material.use_nodes = True
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        
        nodes.clear()
        
        tex_coord = nodes.new(type='ShaderNodeTexCoord')
        tex_coord.location = (-800, 0)
        
        mapping = nodes.new(type='ShaderNodeMapping')
        mapping.location = (-600, 0)
        mapping.inputs['Scale'].default_value = (texture_scale, texture_scale, 1.0)
        principled = nodes.new(type='ShaderNodeBsdfPrincipled')
        principled.location = (0, 0)
        
        material_output = nodes.new(type='ShaderNodeOutputMaterial')
        material_output.location = (300, 0)
        
        links.new(tex_coord.outputs['UV'], mapping.inputs['Vector'])
        
        links.new(principled.outputs['BSDF'], material_output.inputs['Surface'])
        
        texture_patterns = {
            'diffuse': ['col*', 'diff*', 'albedo*', 'basecol*'],
            'roughness': ['rough*'],
            'normal': ['nor*'],
            'metallic': ['metal*'],
            'displacement': ['disp*', 'height*']
        }
        
        diffuse_tex_node = None
        diffuse_tex = self._find_texture_file(texture_dir, texture_patterns['diffuse'])
        if diffuse_tex:
            tex_node = nodes.new(type='ShaderNodeTexImage')
            tex_node.location = (-300, 200)
            tex_node.image = bpy.data.images.load(diffuse_tex, check_existing=True)
            diffuse_tex_node = tex_node
            links.new(mapping.outputs['Vector'], tex_node.inputs['Vector'])
            links.new(tex_node.outputs['Color'], principled.inputs['Base Color'])
        
        roughness_tex = self._find_texture_file(texture_dir, texture_patterns['roughness'])
        if roughness_tex:
            tex_node = nodes.new(type='ShaderNodeTexImage')
            tex_node.location = (-300, 0)
            tex_node.image = bpy.data.images.load(roughness_tex, check_existing=True)
            tex_node.image.colorspace_settings.name = 'Non-Color'
            links.new(mapping.outputs['Vector'], tex_node.inputs['Vector'])
            links.new(tex_node.outputs['Color'], principled.inputs['Roughness'])
        
        normal_tex = self._find_texture_file(texture_dir, texture_patterns['normal'])
        if normal_tex:
            tex_node = nodes.new(type='ShaderNodeTexImage')
            tex_node.location = (-300, -200)
            tex_node.image = bpy.data.images.load(normal_tex, check_existing=True)
            tex_node.image.colorspace_settings.name = 'Non-Color'
            links.new(mapping.outputs['Vector'], tex_node.inputs['Vector'])
            
            normal_map = nodes.new(type='ShaderNodeNormalMap')
            normal_map.location = (-100, -200)
            links.new(tex_node.outputs['Color'], normal_map.inputs['Color'])
            links.new(normal_map.outputs['Normal'], principled.inputs['Normal'])
        
        metallic_tex = self._find_texture_file(texture_dir, texture_patterns['metallic'])
        if metallic_tex:
            tex_node = nodes.new(type='ShaderNodeTexImage')
            tex_node.location = (-300, -400)
            tex_node.image = bpy.data.images.load(metallic_tex, check_existing=True)
            tex_node.image.colorspace_settings.name = 'Non-Color'
            links.new(mapping.outputs['Vector'], tex_node.inputs['Vector'])
            links.new(tex_node.outputs['Color'], principled.inputs['Metallic'])
        
        displacement_tex = self._find_texture_file(texture_dir, texture_patterns['displacement'])
        if displacement_tex:
            tex_node = nodes.new(type='ShaderNodeTexImage')
            tex_node.location = (-300, -600)
            tex_node.image = bpy.data.images.load(displacement_tex, check_existing=True)
            tex_node.image.colorspace_settings.name = 'Non-Color'
            links.new(mapping.outputs['Vector'], tex_node.inputs['Vector'])
            
            displacement = nodes.new(type='ShaderNodeDisplacement')
            displacement.location = (-100, -600)
            displacement.inputs['Scale'].default_value = 0.1
            
            links.new(tex_node.outputs['Color'], displacement.inputs['Height'])
            links.new(displacement.outputs['Displacement'], material_output.inputs['Displacement'])
        
        principled.inputs['Base Color'].default_value = (0.8, 0.8, 0.8, 1.0)
        principled.inputs['Roughness'].default_value = random.uniform(0.5, 0.8)
        principled.inputs['Metallic'].default_value = 0.0

        if emissive:
            if diffuse_tex_node is not None:
                links.new(diffuse_tex_node.outputs['Color'], principled.inputs['Emission Color'])
            else:
                principled.inputs['Emission Color'].default_value = (0.9, 0.9, 0.9, 1.0)
            principled.inputs['Emission Strength'].default_value = 2.0
        
        return material
    
    def _find_texture_file(self, texture_dir, possible_names):
        for name in possible_names:
            if '*' in name:
                matches = glob.glob(os.path.join(texture_dir, name))
                if matches:
                    return matches[0]
            else:
                file_path = os.path.join(texture_dir, name)
                if os.path.isfile(file_path):
                    return file_path
        return None

    def set_principled_material(self, base_color, roughness, metallic):
        for obj in self.objs:
            if not hasattr(obj.data, "materials"):
                continue
            if len(obj.data.materials) > 0 and obj.data.materials[0] is not None:
                mat = obj.data.materials[0]
                if not mat.use_nodes:
                    mat.use_nodes = True
                nodes = mat.node_tree.nodes
                principled = None
                for node in nodes:
                    if node.type == 'BSDF_PRINCIPLED':
                        principled = node
                        break
                if principled is None:
                    principled = nodes.new(type='ShaderNodeBsdfPrincipled')
                    material_output = None
                    for node in nodes:
                        if node.type == 'OUTPUT_MATERIAL':
                            material_output = node
                            break
                    if material_output is not None:
                        mat.node_tree.links.new(principled.outputs['BSDF'], material_output.inputs['Surface'])
                principled.inputs['Base Color'].default_value = (
                    float(base_color[0]), float(base_color[1]), float(base_color[2]), 1.0
                )
                principled.inputs['Roughness'].default_value = float(roughness)
                principled.inputs['Metallic'].default_value = float(metallic)
            else:
                mat = bpy.data.materials.new(name="PrincipledMaterial")
                mat.use_nodes = True
                nodes = mat.node_tree.nodes
                nodes.clear()
                output = nodes.new(type='ShaderNodeOutputMaterial')
                output.location = (200, 0)
                principled = nodes.new(type='ShaderNodeBsdfPrincipled')
                principled.location = (0, 0)
                mat.node_tree.links.new(principled.outputs['BSDF'], output.inputs['Surface'])
                principled.inputs['Base Color'].default_value = (
                    float(base_color[0]), float(base_color[1]), float(base_color[2]), 1.0
                )
                principled.inputs['Roughness'].default_value = float(roughness)
                principled.inputs['Metallic'].default_value = float(metallic)
                obj.data.materials.clear()
                obj.data.materials.append(mat)

    def get_num_materials(self):
        material_set = set()
        for obj in self.objs:
            if hasattr(obj.data, "materials"):
                for mat in obj.data.materials:
                    if mat is not None:
                        material_set.add(mat)
        return len(material_set)

    def clear_objects(self):
        try:
            for obj in self.objs:
                def remove_with_children(o):
                    for child in o.children:
                        remove_with_children(child)
                    if o.name in bpy.data.objects:
                        bpy.data.objects.remove(o)
                remove_with_children(obj)
            if self.empty is not None:
                bpy.data.objects.remove(self.empty)
        except Exception as e:
            print(f'---> Error: {e}, skipping deletion')

    def setup_realtime_update(self, frame_count, translation=None, rotation=None, scale=None):
        if self.empty is None:
            raise ValueError("Cannot setup realtime update: no empty object found. Use with_empty=True when creating ObjContainer.")
        
        scene = bpy.context.scene

        scene.frame_start = 1
        scene.frame_end = frame_count
        
        for frame in range(1, frame_count + 1):
            scene.frame_set(frame)
            
            if translation is not None:
                self.empty.location = Vector(translation[frame-1])
                self.empty.keyframe_insert(data_path="location", frame=frame)
            if rotation is not None:
                self.empty.rotation_euler[2] = rotation[frame-1]
                self.empty.keyframe_insert(data_path="rotation_euler", frame=frame)
            if scale is not None:
                self.empty.scale = Vector((scale[frame-1], scale[frame-1], scale[frame-1]))
                self.empty.keyframe_insert(data_path="scale", frame=frame)
            
        self.aabb = self.get_aabb()

def clear_scene():
    try:
        bpy.app.handlers.frame_change_pre.clear()
        bpy.app.handlers.frame_change_post.clear()
    except Exception:
        pass

    try:
        bpy.ops.ptcache.free_bake_all()
    except Exception:
        pass
    try:
        scene = bpy.context.scene
        if getattr(scene, 'rigidbody_world', None):
            bpy.ops.rigidbody.world_remove()
    except Exception:
        pass

    for obj in bpy.data.objects:
        obj.hide_set(False)
        obj.hide_viewport = False
        obj.hide_select = False

    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False, confirm=False)
    

    for block in bpy.data.meshes:
        if block.users == 0:
            bpy.data.meshes.remove(block)

    for block in bpy.data.materials:
        if block.users == 0:
            bpy.data.materials.remove(block)

    for block in bpy.data.textures:
        if block.users == 0:
            bpy.data.textures.remove(block)

    for block in bpy.data.images:
        if block.users == 0:
            bpy.data.images.remove(block)
    

def add_object_file(object_path, with_empty=True, recenter=True, rescale=True):
    object_path = os.path.abspath(object_path)
    if object_path.endswith('.glb') or object_path.endswith('.gltf'):
        bpy.ops.import_scene.gltf(filepath=object_path)
    elif object_path.endswith('.obj'):
        bpy.ops.wm.obj_import(
            filepath=object_path, 
            directory=os.path.dirname(object_path), 
            files=[{"name": os.path.basename(object_path)}]
        )
    appended_objs = bpy.context.selected_objects

    return ObjContainer(appended_objs, with_empty, recenter, file_name=object_path, rescale=rescale)

def add_blender_object(blendfile, obj_name, with_empty=True, recenter=True, rescale=True):
    section = os.path.join("Object", "")
    directory = os.path.join(blendfile, section)
    bpy.ops.wm.append(
        filepath=os.path.join(directory, obj_name),
        directory=directory,
        filename=obj_name
    )
    
    appended_objs = bpy.context.selected_objects
    return ObjContainer(appended_objs, with_empty, recenter, file_name=obj_name, rescale=rescale)

def apply_object_transform(obj, location, rotation=0):
    obj.location = location
    obj.rotation_euler = (0, 0, rotation)


def setup_camera_pose(cam_pose):
    for i, pose in enumerate(cam_pose):
        bpy.ops.object.camera_add()
        camera = bpy.context.object
        camera.name = f"Camera_{i:02d}"

        camera.location = Vector(pose[:3])

        camera.rotation_mode = 'QUATERNION'
        quat = Quaternion(pose[3:])
        camera.rotation_quaternion = quat

def setup_realtime_camera_update(cam_pose, cam_mode='QUATERNION', fov_sequence=None):
    bpy.app.handlers.frame_change_pre.clear()

    if 'Camera' in bpy.data.objects:
        camera = bpy.data.objects['Camera']
    else:
        bpy.ops.object.camera_add()
        camera = bpy.context.active_object
        camera.name = 'Camera'

    scene = bpy.context.scene
    scene.camera = camera

    frame_count = len(cam_pose)

    scene.frame_start = 1
    scene.frame_end = frame_count

    for frame, pose in enumerate(cam_pose, 1):
        scene.frame_set(frame)
        if cam_mode == 'QUATERNION':
            camera.location = Vector(pose[:3])
            camera.rotation_mode = 'QUATERNION'
            camera.rotation_quaternion = Quaternion(pose[3:])
        elif cam_mode == 'MATRIX':
            if not isinstance(pose, Matrix):
                cam_mat = Matrix([pose[0], pose[1], pose[2], pose[3]])
            else:
                cam_mat = pose
            loc, rot, scale = cam_mat.decompose()
            camera.location = loc
            camera.rotation_mode = 'QUATERNION'
            camera.rotation_quaternion = rot

        camera.keyframe_insert(data_path="location", frame=frame)
        camera.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        
        if fov_sequence is not None and frame <= len(fov_sequence):
            fov_radians = fov_sequence[frame-1]
            sensor_width = camera.data.sensor_width
            focal_length = sensor_width / (2 * math.tan(fov_radians / 2))
            camera.data.lens = focal_length
            camera.data.keyframe_insert(data_path="lens", frame=frame)

    def update_camera(cur_scene):
        frame = cur_scene.frame_current
        if 1 <= frame <= frame_count:
            pass

    bpy.app.handlers.frame_change_pre.append(update_camera)

def setup_camera_settings(resolution_x=1920, resolution_y=1080, fov_rad=1.047, cam_type='PERSP'):
    scene = bpy.context.scene

    if scene.camera is None:
        logger.info("Warning: No camera set for rendering. Attempting to find and set a camera.")
        if 'Camera' in bpy.data.objects:
            scene.camera = bpy.data.objects['Camera']
            logger.info("Set 'Camera' as the active camera for rendering.")

    scene.render.resolution_x = resolution_x
    scene.render.resolution_y = resolution_y
    scene.render.resolution_percentage = 100

    camera_obj = bpy.data.objects['Camera']
    camera_data = camera_obj.data
    camera_data.clip_start = 0.02

    if cam_type == 'PERSP':
        camera_data.type = 'PERSP'
        camera_data.lens_unit = 'FOV'
        camera_data.angle = fov_rad
        logger.info(f"Camera settings: {resolution_x}x{resolution_y}, FOV: {fov_rad}")
    elif cam_type == 'PANO':
        camera_data.type = 'PANO'
        camera_data.panorama_type = 'EQUIRECTANGULAR'
        logger.info(f"Camera settings: {resolution_x}x{resolution_y}, PANO: EQUIRECTANGULAR")


def setup_cycles_rendering(samples=128, use_denoise=None, transparent_bg=False):
    scene = bpy.context.scene

    scene.render.engine = 'CYCLES'

    scene.cycles.samples = samples
    scene.render.film_transparent = transparent_bg

    scene.cycles.device = 'GPU'
    preferences = bpy.context.preferences
    cycles_preferences = preferences.addons['cycles'].preferences

    gpu_available = False

    compute_device_type = None
    for device_type in cycles_preferences.get_device_types(bpy.context):
        cycles_preferences.get_devices_for_type(device_type[0])

    for gpu_type in ['OPTIX', 'CUDA']:
        for device in cycles_preferences.devices:
            if device.type == gpu_type and (compute_device_type is None or compute_device_type == gpu_type):
                cycles_preferences.compute_device_type = gpu_type
                device.use = True
                logger.info('Device {} of type {} found and used.'.format(device.name, device.type))
                gpu_available = True
                break
        if gpu_available:
            break


    if gpu_available:
        if use_denoise:
            scene.cycles.use_denoising = True
            scene.cycles.denoiser = use_denoise
            logger.info(f"Using {use_denoise} denoiser")
    else:
        scene.cycles.device = 'CPU'
        if use_denoise:
            scene.cycles.use_denoising = True
            scene.cycles.denoiser = use_denoise
            logger.info(f"Using {use_denoise} denoiser")

    logger.info(f"Cycles setup: {samples} samples, denoising enabled")

def setup_render_passes(ext_passes=None):
    if ext_passes is None:
        ext_passes = ['normal', 'depth', 'diffcol', 'object', 'material']

    scene = bpy.context.scene
    view_layer = scene.view_layers["ViewLayer"]

    if 'normal' in ext_passes:
        view_layer.use_pass_normal = True
    if 'depth' in ext_passes:
        view_layer.use_pass_z = True
    if 'diffcol' in ext_passes:
        view_layer.use_pass_diffuse_color = True
    if 'object' in ext_passes:
        view_layer.use_pass_cryptomatte_object = True
    if 'material' in ext_passes:
        view_layer.use_pass_cryptomatte_material = True

    logger.info("Render passes enabled: RGB, Normal, Depth, Diffuse Color")


def setup_compositor_nodes(output_dir, passes=None, suffix=''):
    if passes is None:
        passes = ['rgb', 'normal', 'depth', 'diffcol']
    scene = bpy.context.scene

    scene.use_nodes = True
    tree = scene.node_tree
    nodes = tree.nodes
    links = tree.links
    nodes.clear()

    render_layers = nodes.new(type='CompositorNodeRLayers')
    render_layers.location = (0, 0)

    pass_map = {
        'rgb': ('Image', 'OPEN_EXR'),
        'normal': ('Normal', 'OPEN_EXR'),
        'depth': ('Depth', 'OPEN_EXR'),
        'diffcol': ('DiffCol', 'OPEN_EXR'),
        'rgb_ldr': ('Image', 'JPEG'),
        'alpha': ('Alpha', 'PNG'),
    }

    y_offset = 0
    for p in passes:
        if p not in pass_map:
            continue
        pass_name, file_format = pass_map[p]
        file_output = nodes.new(type='CompositorNodeOutputFile')
        file_output.location = (400, y_offset)
        file_output.base_path = output_dir
        file_output.format.file_format = file_format
        if file_format == 'OPEN_EXR':
            file_output.format.color_depth = '16'
            file_output.format.exr_codec = 'ZIP'
        elif file_format == 'JPEG':
            file_output.format.quality = 95

        filename = f"{p}{suffix}." if not isinstance(passes, dict) else f'{passes[p]}{suffix}.'
        file_output.file_slots[0].path = filename

        output_socket = render_layers.outputs.get(pass_name)
        if output_socket is None:
            logger.info(f"Pass '{pass_name}' not found in render layers node.")
        else:
            links.new(output_socket, file_output.inputs['Image'])

        y_offset -= 200

    logger.info(f"Compositor setup complete. Output directory: {output_dir}")

def get_colormap(num_items, cmap='turbo'):
    try:
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap(cmap, num_items)
        cmap = np.array([cmap(i)[:3] for i in range(cmap.N)])
    except ImportError:
        cmap = np.linspace(1, 0, num_items, endpoint=False)[:, None]
        cmap = np.concatenate((cmap, cmap, cmap), axis=1)
    return cmap

def blender_color(color):
    if isinstance(color, np.ndarray):
        color = color.tolist()
    if len(color) == 3:
        color = color + [1.0]
    return color

def setup_colored_mask_nodes(item_list, output_dir, mask_mode='object', mask_name=None, mask_cmap=None, y_offset=0):
    scene = bpy.context.scene
    tree = scene.node_tree
    nodes = tree.nodes
    links = tree.links

    render_layers_node = nodes.get('Render Layers')
    mask_layer_name = 'ViewLayer.CryptoMaterial' if mask_mode == 'material' else 'ViewLayer.CryptoObject'
    if mask_cmap is None:
        mask_cmap = get_colormap(len(item_list))

    y_offset = 0
    colored_mask_nodes = []
    for i, item in enumerate(item_list):
        cryptomatte_node = nodes.new(type='CompositorNodeCryptomatteV2')
        cryptomatte_node.location = (600, y_offset)
        cryptomatte_node.scene = scene
        cryptomatte_node.layer_name = mask_layer_name
        links.new(render_layers_node.outputs['Image'], cryptomatte_node.inputs['Image'])
        cryptomatte_node.matte_id = item
        colorize_node = nodes.new(type='CompositorNodeMixRGB')
        colorize_node.location = (800, y_offset)
        colorize_node.inputs[1].default_value = (0.0, 0.0, 0.0, 1.0)
        colorize_node.inputs[2].default_value = blender_color(mask_cmap[i])
        links.new(cryptomatte_node.outputs['Matte'], colorize_node.inputs['Fac'])
        colored_mask_nodes.append(colorize_node)
        y_offset -= 300

    file_output = nodes.new(type='CompositorNodeOutputFile')
    file_output.location = (900 + (len(colored_mask_nodes)-1)*300, 0)
    file_output.base_path = output_dir
    file_output.format.file_format = 'OPEN_EXR'
    file_output.format.color_depth = '16'
    file_output.format.exr_codec = 'ZIP'
    file_output.file_slots[0].path = f'mask_{mask_mode}.' if mask_name is None else f'{mask_name}.'
    if len(colored_mask_nodes) > 1:

        current_combined_node = nodes.new(type='CompositorNodeMixRGB')
        current_combined_node.location = (900, 0)
        current_combined_node.blend_type = 'ADD'

        links.new(colored_mask_nodes[0].outputs['Image'], current_combined_node.inputs[1])
        links.new(colored_mask_nodes[1].outputs['Image'], current_combined_node.inputs[2])

        for i in range(2, len(colored_mask_nodes)):
            new_combined_node = nodes.new(type='CompositorNodeMixRGB')
            new_combined_node.location = (900 + (i-1)*300, 0)
            new_combined_node.blend_type = 'ADD'

            links.new(current_combined_node.outputs['Image'], new_combined_node.inputs[1])
            links.new(colored_mask_nodes[i].outputs['Image'], new_combined_node.inputs[2])

            current_combined_node = new_combined_node


        links.new(current_combined_node.outputs['Image'], file_output.inputs['Image'])

    else:
        links.new(colored_mask_nodes[0].outputs['Image'], file_output.inputs['Image'])


def _compositor_new_separate_color(tree):
    for typ in (
        "CompositorNodeSeparateColor",
        "CompositorNodeSeparateRGBA",
        "CompositorNodeSepRGBA",
    ):
        if hasattr(bpy.types, typ):
            return tree.nodes.new(type=typ), typ
    return None, None


def _link_to_separate_color_input(links, from_socket, sep_node):
    for key in ("Image", "Color"):
        if key in sep_node.inputs:
            links.new(from_socket, sep_node.inputs[key])
            return
    links.new(from_socket, sep_node.inputs[0])


def _separate_node_red_socket(sep_node):
    for key in ("Red", "R"):
        if key in sep_node.outputs:
            return sep_node.outputs[key]
    return sep_node.outputs[0]


def setup_object_mask_output(output_dir, object_names, suffix=''):
    if not object_names:
        logger.warning("setup_object_mask_output: empty object_names, skipping")
        return

    pidx = suffix.strip(".") if suffix else "0"
    if not pidx.isdigit():
        pidx = "0"

    scene = bpy.context.scene
    tree = scene.node_tree
    nodes = tree.nodes
    links = tree.links
    render_layers_node = nodes.get("Render Layers")
    if render_layers_node is None:
        logger.error("setup_object_mask_output: compositor has no 'Render Layers' node")
        return

    def matte_to_white_rgb(crypto_node, loc_x, loc_y):
        sep, _sep_typ = _compositor_new_separate_color(tree)
        if sep is None:
            logger.error("setup_object_mask_output: no Separate Color / RGBA compositor node available")
            mix = nodes.new(type="CompositorNodeMixRGB")
            mix.location = (loc_x + 180, loc_y)
            mix.inputs[1].default_value = (0.0, 0.0, 0.0, 1.0)
            mix.inputs[2].default_value = (1.0, 1.0, 1.0, 1.0)
            try:
                links.new(crypto_node.outputs["Matte"], mix.inputs["Fac"])
            except Exception as e:
                logger.error(f"setup_object_mask_output: could not wire Matte to Mix Fac: {e}")
            return mix
        sep.location = (loc_x, loc_y)
        _link_to_separate_color_input(links, crypto_node.outputs["Matte"], sep)
        mix = nodes.new(type="CompositorNodeMixRGB")
        mix.location = (loc_x + 180, loc_y)
        mix.inputs[1].default_value = (0.0, 0.0, 0.0, 1.0)
        mix.inputs[2].default_value = (1.0, 1.0, 1.0, 1.0)
        links.new(_separate_node_red_socket(sep), mix.inputs["Fac"])
        return mix

    mask_layer_name = "ViewLayer.CryptoObject"
    base_x, base_y = 500, -400
    white_masks = []

    for i, obj_name in enumerate(object_names):
        cy = base_y - i * 220
        crypto = nodes.new(type="CompositorNodeCryptomatteV2")
        crypto.location = (base_x, cy)
        crypto.scene = scene
        crypto.layer_name = mask_layer_name
        links.new(render_layers_node.outputs["Image"], crypto.inputs["Image"])
        crypto.matte_id = obj_name
        wm = matte_to_white_rgb(crypto, base_x + 220, cy)
        white_masks.append(wm)

    if len(white_masks) == 1:
        combined_socket = white_masks[0].outputs["Image"]
    else:
        cur = white_masks[0]
        for i in range(1, len(white_masks)):
            mx = nodes.new(type="CompositorNodeMixRGB")
            mx.blend_type = "LIGHTEN"
            mx.location = (base_x + 500 + (i - 1) * 220, base_y)
            links.new(cur.outputs["Image"], mx.inputs[1])
            links.new(white_masks[i].outputs["Image"], mx.inputs[2])
            cur = mx
        combined_socket = cur.outputs["Image"]

    fout = nodes.new(type="CompositorNodeOutputFile")
    fout.location = (base_x + 900, base_y - 100)
    fout.base_path = output_dir
    fout.format.file_format = "JPEG"
    fout.format.quality = 95
    fout.file_slots[0].path = f"mask.{pidx}."
    links.new(combined_socket, fout.inputs["Image"])
    logger.info(
        f"setup_object_mask_output: mask.{pidx}.####.jpg -> {output_dir} ({len(object_names)} object(s))"
    )


def render_all_frames(output_dir, num_frames, suffix='render', capture_transforms_callback=None):
    scene = bpy.context.scene
    captured = []
    for frame_number in range(1, num_frames + 1):
        scene.frame_set(frame_number)
        scene.render.filepath = f"{output_dir}/{suffix}.{frame_number:04d}"
        bpy.ops.render.render(write_still=True)
        logger.info(f"Rendered frame {frame_number} to {output_dir}")
        if capture_transforms_callback is not None:
            captured.append(capture_transforms_callback(frame_number))
    return captured


def hide_object(obj):
    if isinstance(obj, str):
        obj = bpy.data.objects.get(obj)
    obj.hide_render = True
    obj.hide_viewport = True
    for child in obj.children:
        hide_object(child)

def set_envmap_texture(envmap_path, rotation=0., strength=1.0, flip=False, rot_offset=-PI_2):
    world = bpy.context.scene.world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links

    for node in nodes:
        nodes.remove(node)

    env_texture = nodes.new(type='ShaderNodeTexEnvironment')
    env_texture.image = bpy.data.images.load(envmap_path)
    env_texture.location = (0, 0)

    background = nodes.new(type='ShaderNodeBackground')
    background.location = (200, 0)
    background.inputs['Strength'].default_value = strength

    output = nodes.new(type='ShaderNodeOutputWorld')
    output.location = (400, 0)

    links.new(env_texture.outputs['Color'], background.inputs['Color'])
    links.new(background.outputs['Background'], output.inputs['Surface'])

    tex_coord = nodes.new(type='ShaderNodeTexCoord')
    tex_coord.location = (-400, 0)
    mapping = nodes.new(type='ShaderNodeMapping')
    mapping.location = (-200, 0)
    links.new(tex_coord.outputs['Generated'], mapping.inputs['Vector'])

    mapping.inputs['Rotation'].default_value[2] = rotation + rot_offset
    links.new(mapping.outputs['Vector'], env_texture.inputs['Vector'])

    if flip:
        mapping.inputs['Scale'].default_value[0] = -1.0

def setup_realtime_envmap_update(envmap_rot_list, rot_offset=-PI_2):
    world = bpy.context.scene.world
    if not world:
        logger.warning("No world shader found. Cannot setup environment map animation.")
        return
    
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links

    mapping_node = None
    for node in nodes:
        if node.type == 'MAPPING':
            mapping_node = node
            break
    
    if mapping_node is None:
        logger.warning("No mapping node found in world shader. Cannot setup environment map rotation animation.")
        return

    scene = bpy.context.scene
    frame_count = len(envmap_rot_list)

    scene.frame_start = 1
    scene.frame_end = frame_count

    for frame in range(1, frame_count + 1):
        scene.frame_set(frame)
        
        mapping_node.inputs['Rotation'].default_value[2] = envmap_rot_list[frame-1] + rot_offset
        
        mapping_node.inputs['Rotation'].keyframe_insert(data_path="default_value", frame=frame)
    
    logger.info(f"Environment map rotation animation setup complete for {frame_count} frames")

def is_trans_mat(material):
    if not material or not material.use_nodes:
        return False

    nodes = material.node_tree.nodes

    for node in nodes:
        if node.type in ('BSDF_GLASS', 'BSDF_TRANSPARENT'):
            return True
        if node.type == 'BSDF_PRINCIPLED':
            alpha_input = node.inputs.get('Alpha')
            if alpha_input and alpha_input.default_value < 1.0 and alpha_input.default_value > 0:
                return True
            transmission_input = node.inputs.get('Transmission Weight')
            if transmission_input and transmission_input.default_value > 0.5:
                return True


    return False

def get_trans_mat_ids(obj_list):
    trans_mat_ids_map = {}
    for obj_name in obj_list:
        obj = bpy.data.objects.get(obj_name)
        for slot in obj.material_slots:
            if slot.material and is_trans_mat(slot.material):
                trans_mat_ids_map[obj_name] = slot.material.name

    return trans_mat_ids_map

def get_scene_meshes():
    for obj in bpy.context.scene.objects.values():
        if isinstance(obj.data, (bpy.types.Mesh)) or isinstance(obj.data, (bpy.types.Curve)):
            yield obj

def clean_up_bsdf(basd_node, material):
    if "Specular" in basd_node.inputs:
        basd_node.inputs["Specular"].default_value = 0
        if len(basd_node.inputs["Specular"].links) > 0:
            material.node_tree.links.remove(basd_node.inputs["Specular"].links[0])
    if "Transmission" in basd_node.inputs:
        if basd_node.inputs["Transmission"].default_value > 0:
            basd_node.inputs["Base Color"].default_value = (0, 0, 0, 1)
        basd_node.inputs["Transmission"].default_value = 0
        if len(basd_node.inputs["Transmission"].links) > 0:
            material.node_tree.links.remove(basd_node.inputs["Transmission"].links[0])
    if "Transmission Weight" in basd_node.inputs:
        if basd_node.inputs["Transmission Weight"].default_value > 0:
            basd_node.inputs["Base Color"].default_value = (0, 0, 0, 1)
        basd_node.inputs["Transmission Weight"].default_value = 0
        if len(basd_node.inputs["Transmission Weight"].links) > 0:
            material.node_tree.links.remove(basd_node.inputs["Transmission Weight"].links[0])
    if "Sheen" in basd_node.inputs:
        basd_node.inputs["Sheen"].default_value = 0
    if "Subsurface" in basd_node.inputs:
        basd_node.inputs["Subsurface"].default_value = 0
    if "Clearcoat" in basd_node.inputs:
        basd_node.inputs["Clearcoat"].default_value = 0
    if "Emission" in basd_node.inputs:
        basd_node.inputs["Emission"].default_value = (0, 0, 0, 1)

def render_albedo_and_material(output_dir, passes=['orm'], clean_materials=False, suffix=''):
    roughness, metalness = 0.0, 0.0
    render_layers = bpy.context.scene.node_tree.nodes.get("Render Layers")
    if render_layers is None:
        render_layers = bpy.context.scene.node_tree.nodes.new("CompositorNodeRLayers")


    view_layer = bpy.context.view_layer
    while len(view_layer.aovs) > 0:
        view_layer.aovs.remove(view_layer.aovs[0])

    pass_map = {
        'orm': ('ORM', 'OPEN_EXR'),
        'albedo': ('Albedo', 'OPEN_EXR')
    }

    for i, p in enumerate(passes):
        bpy.ops.scene.view_layer_add_aov()
        view_layer.aovs[i].name = pass_map[p][0]

    for obj in get_scene_meshes():
        if len(obj.material_slots) == 0:
            mat = bpy.data.materials.new("Material")
            obj.data.materials.append(mat)
        for slot_id, slot in enumerate(obj.material_slots):
            material = slot.material
            if not material:
                material = bpy.data.materials.new("Material")
                obj.material_slots[slot_id].material = material
            if not material.node_tree:
                material.use_nodes = True

            bsdf_node = None
            use_diff_col = False

            for n in material.node_tree.nodes:
                if n.bl_idname == "ShaderNodeBsdfPrincipled":
                    bsdf_node = n

            if not bsdf_node:
                bsdf_node = material.node_tree.nodes.new(type="ShaderNodeBsdfPrincipled")
                bsdf_node.inputs["Base Color"].default_value = (0, 0, 0, 1)
                orig_node = None
                for n in material.node_tree.nodes:
                    if n.bl_idname == "ShaderNodeBsdfGlossy":
                        orig_node = n
                if not orig_node:
                    for n in material.node_tree.nodes:
                        if n.bl_idname == "ShaderNodeBsdfDiffuse":
                            orig_node = n
                    if not orig_node:
                        for n in material.node_tree.nodes:
                            if n.bl_idname == "ShaderNodeOutputMaterial" and clean_materials:
                                material.node_tree.links.new(bsdf_node.outputs["BSDF"], n.inputs[0])
                        bsdf_node.inputs["Roughness"].default_value = 0.25
                    else:
                        bsdf_node.inputs["Roughness"].default_value = 0.25
                        if len(orig_node.inputs["Color"].links) > 0:
                            color_output = orig_node.inputs["Color"].links[0].from_socket
                            material.node_tree.links.new(color_output, bsdf_node.inputs["Base Color"])
                        else:
                            bsdf_node.inputs["Base Color"].default_value = orig_node.inputs["Color"].default_value
                else:
                    bsdf_node.inputs["Roughness"].default_value = orig_node.inputs["Roughness"].default_value
                    bsdf_node.inputs["Metallic"].default_value = 1 - orig_node.inputs["Roughness"].default_value
                    if len(orig_node.inputs["Color"].links) > 0:
                        color_output = orig_node.inputs["Color"].links[0].from_socket
                        material.node_tree.links.new(color_output, bsdf_node.inputs["Base Color"])
                    else:
                        bsdf_node.inputs["Base Color"].default_value = orig_node.inputs["Color"].default_value


            if clean_materials:
                clean_up_bsdf(bsdf_node, material)
                for n in material.node_tree.nodes:
                    if n.bl_idname == "ShaderNodeBsdfPrincipled":
                        clean_up_bsdf(n, material)

            aov_map = {}
            for i, p in enumerate(passes):
                pass_name = pass_map[p][0]
                aov_node = material.node_tree.nodes.new(type="ShaderNodeOutputAOV")
                aov_node.name = f"{pass_name}_AOV"
                aov_node.aov_name = pass_name
                aov_node.location = (800, -200 * (i+1))
                aov_map[p] = aov_node

            combine_node = material.node_tree.nodes.new(type="ShaderNodeCombineColor")

            if 'orm' in passes:
                try:
                    metallic_connected_output = bsdf_node.inputs["Metallic"].links[0].from_socket
                    material.node_tree.links.new(metallic_connected_output, combine_node.inputs["Blue"])
                except IndexError:
                    metalness = bsdf_node.inputs["Metallic"].default_value
                    combine_node.inputs["Blue"].default_value = metalness

                try:
                    roughness_connected_output = bsdf_node.inputs["Roughness"].links[0].from_socket
                    material.node_tree.links.new(roughness_connected_output, combine_node.inputs["Green"])
                except IndexError:
                    roughness = bsdf_node.inputs["Roughness"].default_value
                    combine_node.inputs["Green"].default_value = roughness

                material.node_tree.links.new(combine_node.outputs["Color"], aov_map['orm'].inputs["Color"])

            if 'albedo' in passes:
                try:
                    albedo_connected_output = bsdf_node.inputs["Base Color"].links[0].from_socket
                    material.node_tree.links.new(albedo_connected_output, aov_map['albedo'].inputs["Color"])
                except IndexError:
                    aov_map['albedo'].inputs["Color"].default_value = bsdf_node.inputs["Base Color"].default_value


    for i, p in enumerate(passes):
        pass_name, file_format = pass_map[p]
        file_node = bpy.context.scene.node_tree.nodes.new(type="CompositorNodeOutputFile")
        file_node.location = (1200, -200 * (i+1))
        alpha_set = bpy.context.scene.node_tree.nodes.new(type="CompositorNodeSetAlpha")
        alpha_set.location = (1000, -200 * (i+1))
        file_node.base_path = output_dir
        file_node.format.file_format = file_format
        if file_format == 'OPEN_EXR':
            file_node.format.color_depth = '16'
            file_node.format.exr_codec = 'ZIP'
        elif file_format == 'JPEG':
            file_node.format.quality = 95
        file_node.file_slots[0].path = f"{p}{suffix}."

        use_diff_col = False
        bpy.context.scene.node_tree.links.new(render_layers.outputs[pass_name], alpha_set.inputs["Image"])
        if p == 'albedo' and use_diff_col:
            bpy.context.scene.node_tree.links.new(render_layers.outputs["DiffCol"], alpha_set.inputs["Image"])
        bpy.context.scene.node_tree.links.new(render_layers.outputs["Alpha"], alpha_set.inputs["Alpha"])
        bpy.context.scene.node_tree.links.new(alpha_set.outputs["Image"], file_node.inputs[0])


def get_look_at_matrix(pos, look_at, up):
    forward = look_at - pos
    forward = forward / np.linalg.norm(forward)
    
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    
    return np.array([[right[0], up[0], -forward[0], pos[0]],
                     [right[1], up[1], -forward[1], pos[1]],
                     [right[2], up[2], -forward[2], pos[2]],
                     [0, 0, 0, 1]])


def get_cam_matrix(azimuth, elevation, t, cam_radius):
    z = np.sin(elevation)
    r = np.cos(elevation)
    x = r * np.cos(azimuth)
    y = r * np.sin(azimuth)
    pos = np.array([x, y, z]) * cam_radius
    look_at = np.array([0., 0., 0.])
    if t is not None:
        look_at += t
    up = np.array([0, 0, 1])
    return get_look_at_matrix(pos, look_at, up)
