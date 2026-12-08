import bpy
from mathutils import Vector


def ensure_rigidbody_world(
    gravity=(0.0, 0.0, -9.81),
    steps_per_second=240,
    substeps_per_frame=5,
    solver_iterations=10,
    split_impulse=True,
    cache_frames=250,
):
    scene = bpy.context.scene
    if not scene.rigidbody_world:
        bpy.ops.rigidbody.world_add()
    rbw = scene.rigidbody_world
    if hasattr(rbw, 'point_cache'):
        rbw.point_cache.frame_start = 1
        rbw.point_cache.frame_end = max(getattr(scene, 'frame_end', cache_frames), cache_frames)
    if hasattr(rbw, 'time_scale'):
        rbw.time_scale = 1.0
    if hasattr(rbw, 'steps_per_second'):
        rbw.steps_per_second = int(steps_per_second)
    elif hasattr(rbw, 'time_steps'):
        rbw.time_steps = int(steps_per_second)
    if hasattr(rbw, 'solver_iterations'):
        rbw.solver_iterations = int(solver_iterations)
    if hasattr(rbw, 'substeps_per_frame'):
        rbw.substeps_per_frame = int(substeps_per_frame)
    elif hasattr(rbw, 'substeps'):
        rbw.substeps = int(substeps_per_frame)
    if hasattr(rbw, 'use_split_impulse'):
        rbw.use_split_impulse = bool(split_impulse)
    scene.gravity = Vector(gravity)
    return rbw


def add_passive_ground(size=10.0, location=(0.0, 0.0, 0.0), transparent=False, restitution=0.5, friction=0.8):
    bpy.ops.mesh.primitive_plane_add(size=size, location=location)
    ground = bpy.context.active_object
    bpy.ops.rigidbody.object_add()
    ground.rigid_body.type = 'PASSIVE'
    ground.rigid_body.collision_shape = 'BOX'
    ground.rigid_body.restitution = restitution
    ground.rigid_body.friction = friction
    ground.name = 'GroundPlane'
    if transparent:
        mat = bpy.data.materials.new(name="GroundPlane_Transparent")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        nodes.clear()
        transparent_node = nodes.new(type='ShaderNodeBsdfTransparent')
        transparent_node.location = (0, 0)
        output = nodes.new(type='ShaderNodeOutputMaterial')
        output.location = (200, 0)
        links.new(transparent_node.outputs['BSDF'], output.inputs['Surface'])
        mat.blend_method = 'BLEND'
        if hasattr(mat, 'shadow_method'):
            mat.shadow_method = 'NONE'
        ground.data.materials.clear()
        ground.data.materials.append(mat)
    return ground


def add_passive_rigidbody(obj, collision_shape='BOX', friction=0.5, restitution=0.0):
    targets = []
    if hasattr(obj, 'objs'):
        targets = obj.objs
    elif isinstance(obj, bpy.types.Object):
        targets = [obj]
    else:
        return

    for o in targets:
        if o.type not in {'MESH', 'CURVE'}:
            continue
        bpy.context.view_layer.objects.active = o
        bpy.ops.rigidbody.object_add()
        o.rigid_body.type = 'PASSIVE'
        o.rigid_body.collision_shape = collision_shape
        o.rigid_body.friction = friction
        o.rigid_body.restitution = restitution

def add_wall(size_x=6.0, size_y=0.2, height=2.0, location=(0.0, 0.0, 0.0), name='Wall', restitution=0.5, friction=0.5):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    wall = bpy.context.active_object
    wall.scale = Vector((size_x / 2.0, size_y / 2.0, height / 2.0))
    bpy.context.view_layer.update()
    bpy.ops.rigidbody.object_add()
    wall.rigid_body.type = 'PASSIVE'
    wall.rigid_body.collision_shape = 'BOX'
    wall.rigid_body.restitution = restitution
    wall.rigid_body.friction = friction
    wall.name = name
    mat = bpy.data.materials.new(name=f"{name}_Transparent")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    transparent = nodes.new(type='ShaderNodeBsdfTransparent')
    transparent.location = (0, 0)
    output = nodes.new(type='ShaderNodeOutputMaterial')
    output.location = (200, 0)
    links.new(transparent.outputs['BSDF'], output.inputs['Surface'])
    mat.blend_method = 'BLEND'
    if hasattr(mat, 'shadow_method'):
        mat.shadow_method = 'NONE'
    wall.data.materials.clear()
    wall.data.materials.append(mat)
    return wall


def add_active_rigidbody(obj, mass=1.0, friction=0.5, restitution=0.4, collision_shape='CONVEX_HULL', collision_margin=0.002, use_deactivation=True):
    targets = []
    if hasattr(obj, 'objs'):
        targets = obj.objs
    elif isinstance(obj, bpy.types.Object):
        targets = [obj]
    else:
        return

    for o in targets:
        if o.type not in {'MESH', 'CURVE'}:
            continue
        bpy.context.view_layer.objects.active = o
        bpy.ops.rigidbody.object_add()
        o.rigid_body.type = 'ACTIVE'
        o.rigid_body.mass = mass
        o.rigid_body.friction = friction
        o.rigid_body.restitution = restitution
        o.rigid_body.collision_shape = collision_shape
        o.rigid_body.collision_margin = collision_margin
        o.rigid_body.use_deactivation = use_deactivation


def set_initial_velocity(obj, linear=(0.0, 0.0, 0.0), angular=(0.0, 0.0, 0.0)):
    targets = []
    if hasattr(obj, 'objs'):
        targets = obj.objs
    elif isinstance(obj, bpy.types.Object):
        targets = [obj]
    else:
        return

    scene = bpy.context.scene
    fps = getattr(scene.render, 'fps', 24) or 24
    dt = 1.0 / float(fps)

    for o in targets:
        rb = getattr(o, 'rigid_body', None)
        if rb is None:
            continue
        has_lin = hasattr(rb, 'linear_velocity')
        has_ang = hasattr(rb, 'angular_velocity')
        if has_lin and has_ang:
            try:
                rb.linear_velocity = Vector(linear)
                rb.angular_velocity = Vector(angular)
                continue
            except Exception:
                pass

        start_f = max(getattr(scene, 'frame_start', 1), 1)
        if hasattr(rb, 'kinematic'):
            rb.kinematic = True
            rb.keyframe_insert(data_path="kinematic", frame=start_f)
            rb.keyframe_insert(data_path="kinematic", frame=start_f+1)

        scene.frame_set(start_f)
        o.keyframe_insert(data_path="location", frame=start_f)
        o.keyframe_insert(data_path="rotation_euler", frame=start_f)

        o.location = o.location + Vector(linear) * dt
        e = o.rotation_euler
        o.rotation_euler = (e[0] + angular[0]*dt, e[1] + angular[1]*dt, e[2] + angular[2]*dt)
        o.keyframe_insert(data_path="location", frame=start_f+1)
        o.keyframe_insert(data_path="rotation_euler", frame=start_f+1)

        if hasattr(rb, 'kinematic'):
            rb.kinematic = False
            rb.keyframe_insert(data_path="kinematic", frame=start_f+2)


def bake_rigidbody_cache(frame_start=1, frame_end=None):
    scene = bpy.context.scene
    if frame_end is None:
        frame_end = scene.frame_end
    scene.frame_set(frame_start)
    bpy.ops.ptcache.free_bake_all()
    bpy.ops.ptcache.bake_all(bake=True)
    scene.frame_set(frame_start)


