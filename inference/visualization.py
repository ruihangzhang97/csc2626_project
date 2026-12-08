import os

import numpy as np

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import pyrender
import trimesh


def _paint(mesh, rgb, alpha=1.0):
    rgba = np.array([*rgb, alpha]) * 255
    mesh.visual.vertex_colors = np.tile(
        rgba.astype(np.uint8), (len(mesh.vertices), 1)
    )
    return mesh


def _seg_mesh(p1, p2, radius, color, alpha=1.0, add_balls=True):
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    d = p2 - p1
    L = np.linalg.norm(d)
    if L < 1e-9:
        return None
    cyl = trimesh.creation.cylinder(radius=radius, height=L, sections=32)
    z, dn = np.array([0., 0., 1.]), d / L
    ax = np.cross(z, dn)
    al = np.linalg.norm(ax)
    if al > 1e-8:
        T = trimesh.transformations.rotation_matrix(
            np.arccos(np.clip(z @ dn, -1., 1.)), ax / al)
    elif z @ dn < 0:
        T = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    else:
        T = np.eye(4)
    T[:3, 3] = (p1 + p2) / 2
    cyl.apply_transform(T)

    if not add_balls:
        return _paint(cyl, color, alpha)
    
    b1 = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    b1.apply_translation(p1)
    b2 = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    b2.apply_translation(p2)
    return _paint(trimesh.util.concatenate([cyl, b1, b2]), color, alpha)


def _tube_mesh(positions, radius, color, alphas, sections=16):
    positions = np.asarray(positions, float)
    alphas = np.asarray(alphas, float)
    N = len(positions)
    if N < 2:
        return None

    tangents = np.empty_like(positions)
    tangents[0]  = positions[1] - positions[0]
    tangents[-1] = positions[-1] - positions[-2]
    tangents[1:-1] = positions[2:] - positions[:-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents /= np.where(norms > 1e-9, norms, 1.0)

    up = np.array([0., 1., 0.]) if abs(tangents[0, 1]) < 0.99 else np.array([1., 0., 0.])
    normal = np.cross(tangents[0], up)
    normal /= np.linalg.norm(normal)

    normals = np.empty_like(positions)
    normals[0] = normal
    for i in range(1, N):
        axis = np.cross(tangents[i - 1], tangents[i])
        ax_len = np.linalg.norm(axis)
        if ax_len > 1e-8:
            axis /= ax_len
            angle = np.arccos(np.clip(tangents[i - 1] @ tangents[i], -1., 1.))
            ca, sa = np.cos(angle), np.sin(angle)
            n = normals[i - 1]
            normals[i] = n * ca + np.cross(axis, n) * sa + axis * (axis @ n) * (1 - ca)
        else:
            normals[i] = normals[i - 1]

    angles = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    verts = []
    colors = []
    rgb = np.array(color, float)
    for i in range(N):
        n = normals[i]
        b = np.cross(tangents[i], n)
        ring = positions[i] + radius * (cos_a[:, None] * n + sin_a[:, None] * b)
        verts.append(ring)
        rgba = np.clip(np.append(rgb, alphas[i]) * 255, 0, 255).astype(np.uint8)
        colors.extend([rgba] * sections)

    verts = np.vstack(verts)
    colors = np.array(colors, dtype=np.uint8)

    faces = []
    for i in range(N - 1):
        for j in range(sections):
            j1 = (j + 1) % sections
            a, b_ = i * sections + j, i * sections + j1
            c, d_ = (i + 1) * sections + j, (i + 1) * sections + j1
            faces += [[a, d_, c], [a, b_, d_]]
    faces = np.array(faces)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.visual.vertex_colors = colors
    return mesh


def _cone_mesh(tip, direction, radius, height, color, alpha=1.0):
    tip = np.asarray(tip, float)
    direction = np.asarray(direction, float)
    L = np.linalg.norm(direction)
    if L < 1e-9:
        return None
    dn = direction / L
    cone = trimesh.creation.cone(radius=radius, height=height, sections=32)
    z = np.array([0., 0., 1.])
    ax = np.cross(z, dn)
    al = np.linalg.norm(ax)
    if al > 1e-8:
        T = trimesh.transformations.rotation_matrix(
            np.arccos(np.clip(z @ dn, -1., 1.)), ax / al)
    elif z @ dn < 0:
        T = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    else:
        T = np.eye(4)
    T[:3, 3] = tip - height * dn
    cone.apply_transform(T)
    return _paint(cone, color, alpha)


def make_wireframe_grid(center, axis1, axis2, size, step,
                        color=(0.45, 0.45, 0.45), alpha=0.7, radius_ratio=0.004) -> trimesh.Trimesh | None:
    center = np.asarray(center, float)
    axis1 = np.asarray(axis1, float) / np.linalg.norm(axis1)
    axis2 = np.asarray(axis2, float) / np.linalg.norm(axis2)
    half = size / 2.0
    n = max(2, int(round(size / step)) + 1)
    offsets = np.linspace(-half, half, n)
    r = step * radius_ratio
    segs = []
    for t in offsets:
        for ax_main, ax_cross in [(axis1, axis2), (axis2, axis1)]:
            p1 = center + ax_main * t - ax_cross * half
            p2 = center + ax_main * t + ax_cross * half
            seg = _seg_mesh(p1, p2, r, color, alpha, add_balls=False)
            if seg is not None:
                segs.append(seg)
    if not segs:
        return None
    return trimesh.util.concatenate(segs) if len(segs) > 1 else segs[0]


def make_camera_frustum(K, img_w, img_h, depth,
                        color=(0.7, 0.75, 1.0), alpha=1.0, radius_ratio=0.02) -> trimesh.Trimesh | None:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    d = float(depth)

    def _cv_to_gl(x, y, z):
        return np.array([x, -y, -z])

    tl = _cv_to_gl((0      - cx) / fx * d, (0      - cy) / fy * d, d)
    tr = _cv_to_gl((img_w  - cx) / fx * d, (0      - cy) / fy * d, d)
    br = _cv_to_gl((img_w  - cx) / fx * d, (img_h  - cy) / fy * d, d)
    bl = _cv_to_gl((0      - cx) / fx * d, (img_h  - cy) / fy * d, d)
    apex = np.zeros(3)
    corners = [tl, tr, br, bl]
    r = d * radius_ratio

    segs = []
    for c in corners:
        seg = _seg_mesh(apex, c, r, color, alpha, add_balls=False)
        if seg is not None:
            segs.append(seg)
    for i in range(4):
        seg = _seg_mesh(corners[i], corners[(i + 1) % 4], r, color, alpha, add_balls=False)
        if seg is not None:
            segs.append(seg)

    tri_h = np.linalg.norm(tr - tl) * 0.3
    tri_tip = (tl + tr) / 2.0 + np.array([0.0, tri_h, 0.0])
    for base_pt in [tl, tr]:
        seg = _seg_mesh(base_pt, tri_tip, r, color, alpha, add_balls=False)
        if seg is not None:
            segs.append(seg)

    if not segs:
        return None
    return trimesh.util.concatenate(segs) if len(segs) > 1 else segs[0]


def _look_at(eye, target, up=None) -> np.ndarray:
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    up = np.asarray(up if up is not None else [0., 1., 0.], float)
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-8:
        up = np.array([1., 0., 0.])
        x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = eye
    return T


def _light_rotation(ray_direction) -> np.ndarray:
    d = np.asarray(ray_direction, float)
    d = d / np.linalg.norm(d)
    z = -d
    up = np.array([0., 1., 0.]) if abs(z[1]) < 0.99 else np.array([1., 0., 0.])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _axes_trimesh(T, scale, radius_ratio=0.1, alpha=1.0, ball_color=(0.9, 0.9, 0.9), ball_only=False) -> trimesh.Trimesh | None:
    T = np.asarray(T, float)
    o  = (T @ [0,     0,     0,     1])[:3]
    px = (T @ [scale, 0,     0,     1])[:3]
    py = (T @ [0,     scale, 0,     1])[:3]
    pz = (T @ [0,     0,     scale, 1])[:3]
    r  = scale * radius_ratio
    cone_r, cone_h = r * 2.0, r * 4.0
    ball = trimesh.creation.icosphere(subdivisions=5, radius=r * 1.5)
    ball.apply_translation(o)
    _paint(ball, ball_color, alpha=alpha)

    if ball_only:
        return ball
    
    parts = [
        ball,
        _seg_mesh(o, px, r, (0.95, 0.06, 0.06), alpha=alpha, add_balls=False),
        _seg_mesh(o, py, r, (0.06, 0.85, 0.06), alpha=alpha, add_balls=False),
        _seg_mesh(o, pz, r, (0.06, 0.06, 0.95), alpha=alpha, add_balls=False),
        _cone_mesh(px + (px - o) / np.linalg.norm(px - o) * cone_h, px - o, cone_r, cone_h, (0.95, 0.06, 0.06), alpha=alpha),
        _cone_mesh(py + (py - o) / np.linalg.norm(py - o) * cone_h, py - o, cone_r, cone_h, (0.06, 0.85, 0.06), alpha=alpha),
        _cone_mesh(pz + (pz - o) / np.linalg.norm(pz - o) * cone_h, pz - o, cone_r, cone_h, (0.06, 0.06, 0.95), alpha=alpha),
    ]
    valid = [m for m in parts if m is not None and len(m.vertices) > 0]
    if not valid:
        return None
    return trimesh.util.concatenate(valid) if len(valid) > 1 else valid[0]


class AxesRenderer:

    def __init__(self, scale: float = 0.05, radius_ratio: float = 0.1, superres: int = 2):
        self.scale = scale
        self.radius_ratio = radius_ratio
        self.superres = superres
        self._renderer: pyrender.OffscreenRenderer | None = None
        self._last_size: tuple[int, int] | None = None

    def get_renderer(self, width: int, height: int) -> pyrender.OffscreenRenderer:
        if self._renderer is None or self._last_size != (width, height):
            if self._renderer is not None:
                self._renderer.delete()
            self._renderer = pyrender.OffscreenRenderer(width, height)
            self._last_size = (width, height)
        return self._renderer

    _get_renderer = get_renderer

    def _render_mesh(
        self,
        image: np.ndarray,
        K: np.ndarray,
        meshes: trimesh.Trimesh | list,
        correct_alpha: bool = False,
        return_alpha: bool = False,
        camera_pose: np.ndarray | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        if isinstance(meshes, trimesh.Trimesh):
            meshes = [meshes]

        image = np.asarray(image, dtype=np.uint8)
        H, W = image.shape[:2]
        K = np.asarray(K, float)
        sr = self.superres

        K_sr = K.copy()
        K_sr[0, 0] *= sr; K_sr[1, 1] *= sr
        K_sr[0, 2] *= sr; K_sr[1, 2] *= sr

        renderer = self._get_renderer(W * sr, H * sr)

        cam_pose = camera_pose if camera_pose is not None else np.eye(4)

        def _render_one(mesh):
            def _scene(bg):
                s = pyrender.Scene(bg_color=[*bg, 1.], ambient_light=[0.05, 0.05, 0.05])
                s.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
                lp = np.eye(4); lp[:3, :3] = _light_rotation([-1., -2., -1.])
                s.add(pyrender.DirectionalLight(color=[1., 1., 1.], intensity=3.0), pose=lp)
                fp = np.eye(4); fp[:3, :3] = _light_rotation([1., -0.5, -1.])
                s.add(pyrender.DirectionalLight(color=[1., 1., 1.], intensity=0.4), pose=fp)
                s.add(pyrender.IntrinsicsCamera(
                    fx=K_sr[0, 0], fy=K_sr[1, 1], cx=K_sr[0, 2], cy=K_sr[1, 2],
                ), pose=cam_pose)
                return s
            cb, depth = renderer.render(_scene([0., 0., 0.]))
            cw, _     = renderer.render(_scene([1., 1., 1.]))
            alpha_sr = np.clip(
                1.0 - (cw.astype(float) - cb.astype(float)) / 255.0, 0.0, 1.0
            ).mean(axis=2)
            color_ds = cb.astype(float).reshape(H, sr, W, sr, 3).mean(axis=(1, 3))[:, :, ::-1]
            alpha_ds = alpha_sr.reshape(H, sr, W, sr).mean(axis=(1, 3))
            dr = depth.reshape(H, sr, W, sr)
            depth_ds = np.where(dr > 0, dr, np.inf).min(axis=(1, 3))
            depth_ds = np.where(np.isinf(depth_ds), 0.0, depth_ds)
            return color_ds, alpha_ds, depth_ds

        if not correct_alpha or len(meshes) == 1:
            combined = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
            color_ds, alpha_ds, _ = _render_one(combined)
            out = np.clip(
                image.astype(float) * (1.0 - alpha_ds[:, :, None]) + color_ds, 0, 255
            ).astype(np.uint8)
            return (out, alpha_ds) if return_alpha else out

        layers = [_render_one(m) for m in meshes]
        colors = np.stack([l[0] for l in layers], axis=0)
        alphas = np.stack([l[1] for l in layers], axis=0)
        depths = np.stack([l[2] for l in layers], axis=0)

        sort_idx = np.argsort(-np.where(depths > 0, depths, -np.inf), axis=0)
        colors = np.take_along_axis(colors, sort_idx[:, :, :, None], axis=0)
        alphas = np.take_along_axis(alphas, sort_idx, axis=0)

        result = image.astype(float)
        for k in range(len(meshes)):
            a = alphas[k, :, :, None]
            result = result * (1.0 - a) + colors[k]

        out = np.clip(result, 0, 255).astype(np.uint8)
        if return_alpha:
            coverage = 1.0 - np.prod(1.0 - alphas, axis=0)
            return out, coverage
        return out

    def render_axis(
        self,
        image: np.ndarray,
        intrinsics: np.ndarray,
        transforms: np.ndarray | list[np.ndarray],
        ball_color: tuple[float, float, float] = (0.9, 0.9, 0.9),
        ball_colors: None | list[tuple[float, float, float]] = None,
        ball_only: bool = False,
        scale = 1., 
    ) -> np.ndarray:
        K = np.asarray(intrinsics, float)
        C = np.diag([1., -1., -1., 1.])
        if isinstance(transforms, np.ndarray) and transforms.ndim == 2:
            transforms = [transforms]
        parts = []
        for i, T_cv in enumerate(transforms):
            T_cv = np.asarray(T_cv, float)
            if T_cv.shape == (3, 4):
                T_cv = np.vstack([T_cv, [0, 0, 0, 1]])
            if ball_colors is not None:
                bc = ball_colors[i]
            else:
                bc = ball_color
            axes_tm = _axes_trimesh(C @ T_cv, self.scale * scale, self.radius_ratio, ball_color=bc, ball_only=ball_only)
            if axes_tm is not None:
                parts.append(axes_tm)
        if not parts:
            return np.asarray(image, dtype=np.uint8).copy()
        return self._render_mesh(image, K, parts)

    def render_axis_trace(
        self,
        image: np.ndarray,
        intrinsics: np.ndarray,
        trajectories: list[list[np.ndarray | None]],
        is_axis: list[bool],
        path_alphas: list[float],
        path_alphas_axes: list[float] = None,
        path_color: tuple[float, float, float] = (0.9, 0.25, 0.15),
        path_colors: None | list[tuple[float, float, float]] = None,
        ball_color: tuple[float, float, float] = (0.9, 0.9, 0.9),
        is_axises: list[list[bool]] | None = None,
        extra_meshes: list | None = None,
        camera_pose: np.ndarray | None = None,
    ) -> np.ndarray:
        K = np.asarray(intrinsics, float)
        C = np.diag([1., -1., -1., 1.])
        parts = []
        for traj_id, traj in enumerate(trajectories):
            if path_colors is not None:
                pc = path_colors[traj_id]
            else:
                pc = path_color
            
            seg_positions, seg_alphas = [], []
            for i, T_cv in enumerate(traj):
                if T_cv is None:
                    if len(seg_positions) >= 2:
                        tube = _tube_mesh(seg_positions, self.scale * 0.7 * self.radius_ratio,
                                          pc, seg_alphas)
                        if tube is not None:
                            parts.append(tube)
                    seg_positions, seg_alphas = [], []
                    continue

                T_cv = np.asarray(T_cv, float)
                if T_cv.shape == (3, 4):
                    T_cv = np.vstack([T_cv, [0, 0, 0, 1]])
                T_gl = C @ T_cv
                seg_positions.append(T_gl[:3, 3])
                seg_alphas.append(path_alphas[i])

                is_ax = is_axises[traj_id][i] if is_axises is not None else is_axis[i]
                if is_ax:
                    path_alpha = path_alphas_axes[i] if path_alphas_axes is not None else path_alphas[i]
                    axes_tm = _axes_trimesh(T_gl, self.scale, self.radius_ratio, alpha=path_alpha, ball_color=ball_color)
                    if axes_tm is not None:
                        parts.append(axes_tm)

            if len(seg_positions) >= 2:
                tube = _tube_mesh(seg_positions, self.scale * 0.7 * self.radius_ratio,
                                  pc, seg_alphas)
                if tube is not None:
                    parts.append(tube)

        if extra_meshes:
            parts.extend(extra_meshes)

        image = np.asarray(image, dtype=np.uint8)
        has_alpha = image.ndim == 3 and image.shape[2] == 4
        if has_alpha:
            bg_alpha = image[:, :, 3].astype(float) / 255.0
            image_bgr = image[:, :, :3]
        else:
            image_bgr = image

        if not parts:
            return image.copy()

        if has_alpha:
            result_bgr, coverage = self._render_mesh(
                image_bgr, K, parts, correct_alpha=True, return_alpha=True,
                camera_pose=camera_pose)
            result_alpha = 1.0 - (1.0 - bg_alpha) * (1.0 - coverage)
            return np.concatenate(
                [result_bgr, np.clip(result_alpha * 255, 0, 255).astype(np.uint8)[:, :, None]],
                axis=2)
        return self._render_mesh(image_bgr, K, parts, correct_alpha=True,
                                 camera_pose=camera_pose)

    def render_axis_sequence(
        self,
        images: list[np.ndarray],
        intrinsics: np.ndarray,
        transforms: list[np.ndarray],
        stride: int = 10,
        depth_scale: float = 1.0,
    ) -> np.ndarray:
        H, W = images[0].shape[:2]
        stride_frames = [images[i] for i in range(0, len(images), stride)]
        concat_img = np.concatenate(stride_frames, axis=1)
        n_strides = len(stride_frames)
        total_W = n_strides * W
        K = np.asarray(intrinsics, float)
        C = np.diag([1., -1., -1., 1.])

        scale_px = self.scale * K[1, 1]
        r_px = scale_px * self.radius_ratio

        parts = []
        prev_pos = None

        for i, T_cv in enumerate(transforms):
            T_cv = np.asarray(T_cv, float)
            if T_cv.shape == (3, 4):
                T_cv = np.vstack([T_cv, [0, 0, 0, 1]])

            t = T_cv[:3, 3]

            px = K[0, 0] * t[0] / t[2] + K[0, 2]
            py = K[1, 1] * t[1] / t[2] + K[1, 2]
            pz = t[2] * K[0, 0]

            tx = i / stride * W + px
            pos = np.array([tx - total_W / 2.0, H / 2.0 - py, -pz * depth_scale - 2000.0])


            if prev_pos is not None:
                seg = _seg_mesh(prev_pos, pos, r_px * 0.8, (0.9, 0.25, 0.15))
                if seg is not None:
                    parts.append(seg)

            if i % stride == 0:

                T_gl = C @ T_cv
                T_ortho = np.eye(4)
                T_ortho[:3, :3] = T_gl[:3, :3]
                T_ortho[:3, 3] = pos
                axes_tm = _axes_trimesh(T_ortho, scale_px, self.radius_ratio)
                if axes_tm is not None:
                    parts.append(axes_tm)

            prev_pos = pos

        if not parts:
            return concat_img.copy()

        combined = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]

        sr = self.superres
        scene = pyrender.Scene(bg_color=[0., 0., 0., 0.], ambient_light=[0.3, 0.3, 0.3])
        scene.add(pyrender.Mesh.from_trimesh(combined, smooth=False))

        light_pose = np.eye(4)
        light_pose[:3, :3] = _light_rotation([-1., -2., -1.])
        scene.add(pyrender.DirectionalLight(color=[1., 1., 1.], intensity=3.0), pose=light_pose)
        fill_pose = np.eye(4)
        fill_pose[:3, :3] = _light_rotation([1., -0.5, -1.])
        scene.add(pyrender.DirectionalLight(color=[1., 1., 1.], intensity=1.0), pose=fill_pose)

        scene.add(pyrender.OrthographicCamera(
            xmag=total_W / 2.0, ymag=H / 2.0, znear=0.1, zfar=10000.0,
        ), pose=np.eye(4))

        color_sr, depth_sr = self._get_renderer(total_W * sr, H * sr).render(scene)

        color_ds = color_sr.astype(float).reshape(H, sr, total_W, sr, 3).mean(axis=(1, 3))
        coverage = (depth_sr > 0).astype(float).reshape(H, sr, total_W, sr).mean(axis=(1, 3))[:, :, None]
        color_ds = color_ds[:, :, ::-1]

        out = concat_img.astype(float) * (1.0 - coverage) + color_ds
        return np.clip(out, 0, 255).astype(np.uint8)


    def render_axis_sequence_3d(
        self,
        images: list[np.ndarray],
        intrinsics: np.ndarray,
        transforms: list[np.ndarray],
        stride: int = 10,
        depth_scale: float = 1.0,
        out_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        from PIL import Image as PILImage

        H, W = images[0].shape[:2]
        K = np.asarray(intrinsics, float)
        C = np.diag([1., -1., -1., 1.])

        stride_frames = [images[i] for i in range(0, len(images), stride)]
        n_strides = len(stride_frames)
        N = len(transforms)

        scale_px = self.scale * K[1, 1]
        r_px = scale_px * self.radius_ratio
        z_spacing = W * 0.4 * depth_scale

        total_depth = (n_strides - 1) * z_spacing
        H_out, W_out = out_size or (H, n_strides * W)
        sr = self.superres

        az = np.radians(45.0)
        el = np.radians(30.0)
        dir_from_center = np.array([
            np.sin(az) * np.cos(el),
            np.sin(el),
            np.cos(az) * np.cos(el),
        ])
        center = np.array([0.0, 0.0, -total_depth / 2.0])
        d = np.sqrt(W**2 + H**2 + total_depth**2) * 2.0
        eye = center + dir_from_center * d
        cam_pose = _look_at(eye, center)

        scene = pyrender.Scene(bg_color=[0.12, 0.12, 0.12, 1.0], ambient_light=[0.4, 0.4, 0.4])

        for si, frame in enumerate(stride_frames):
            z = -si * z_spacing
            verts = np.array([
                [-W / 2, -H / 2, z],
                [ W / 2, -H / 2, z],
                [ W / 2,  H / 2, z],
                [-W / 2,  H / 2, z],
            ], dtype=float)
            faces = np.array([[0, 1, 2], [0, 2, 3]])
            uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
            frame_rgb = frame[:, :, ::-1]
            pil_img = PILImage.fromarray(frame_rgb.astype(np.uint8))
            material = trimesh.visual.texture.SimpleMaterial(image=pil_img)
            visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
            quad = trimesh.Trimesh(vertices=verts, faces=faces, visual=visual, process=False)
            scene.add(pyrender.Mesh.from_trimesh(quad, smooth=False))

        traj_parts = []
        axes_parts = []
        prev_pos = None

        for i, T_cv in enumerate(transforms):
            T_cv = np.asarray(T_cv, float)
            if T_cv.shape == (3, 4):
                T_cv = np.vstack([T_cv, [0, 0, 0, 1]])

            t = T_cv[:3, 3]
            if t[2] <= 0:
                prev_pos = None
                continue

            px_proj = K[0, 0] * t[0] / t[2] + K[0, 2]
            py_proj = K[1, 1] * t[1] / t[2] + K[1, 2]
            pos = np.array([px_proj - W / 2.0, H / 2.0 - py_proj, -(i / stride) * z_spacing])

            if prev_pos is not None:
                seg = _seg_mesh(prev_pos, pos, r_px * 0.5, (0.85, 0.85, 0.85))
                if seg is not None:
                    traj_parts.append(seg)

            if i % stride == 0:
                T_gl = C @ T_cv
                T_ortho = np.eye(4)
                T_ortho[:3, :3] = T_gl[:3, :3]
                T_ortho[:3, 3] = pos
                axes_tm = _axes_trimesh(T_ortho, scale_px, self.radius_ratio)
                if axes_tm is not None:
                    axes_parts.append(axes_tm)

            prev_pos = pos

        if traj_parts:
            traj = trimesh.util.concatenate(traj_parts) if len(traj_parts) > 1 else traj_parts[0]
            scene.add(pyrender.Mesh.from_trimesh(traj, smooth=False))
        if axes_parts:
            axes = trimesh.util.concatenate(axes_parts) if len(axes_parts) > 1 else axes_parts[0]
            scene.add(pyrender.Mesh.from_trimesh(axes, smooth=False))

        lp = np.eye(4); lp[:3, :3] = _light_rotation([-1., -2., -1.])
        scene.add(pyrender.DirectionalLight(color=[1., 1., 1.], intensity=3.0), pose=lp)
        fp = np.eye(4); fp[:3, :3] = _light_rotation([1., -0.5, -1.])
        scene.add(pyrender.DirectionalLight(color=[1., 1., 1.], intensity=1.0), pose=fp)

        cam_right = cam_pose[:3, 0]
        cam_up    = cam_pose[:3, 1]
        bbox = np.array([
            [sx * W / 2, sy * H / 2, -sz * total_depth]
            for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)
        ], dtype=float)
        rel = bbox - center
        scene_xmag = np.max(np.abs(rel @ cam_right)) * 1.1
        scene_ymag = np.max(np.abs(rel @ cam_up))    * 1.1
        out_ratio = W_out / H_out
        if scene_xmag / scene_ymag > out_ratio:
            xmag, ymag = scene_xmag, scene_xmag / out_ratio
        else:
            ymag, xmag = scene_ymag, scene_ymag * out_ratio
        scene.add(pyrender.OrthographicCamera(
            xmag=xmag, ymag=ymag,
            znear=1.0, zfar=d * 2.0 + total_depth,
        ), pose=cam_pose)

        color, _ = self.get_renderer(W_out * sr, H_out * sr).render(scene)

        color_ds = color.astype(float).reshape(H_out, sr, W_out, sr, 3).mean(axis=(1, 3))
        return np.clip(color_ds[:, :, ::-1], 0, 255).astype(np.uint8)

    def close(self):
        if self._renderer is not None:
            self._renderer.delete()
            self._renderer = None

    def __del__(self):
        self.close()
