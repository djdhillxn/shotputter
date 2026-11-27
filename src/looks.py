"""
looks.py
--------
What the pictures and the viewer draw besides the physics. An add-on changes only a copy of the
scene that draws recorded frames (the pictures of --play, and --view), never the model the
simulation steps. The copy has the same bodies, joints and coordinates, so a frame of the one is a
frame of the other. Every add-on is off unless asked for.

  bucky   the Bucky Badger logo on the robot's chest, below the "Unitree H1" lettering:
              python -m src.traj_opt --play RUN_DIR --bucky
              mjpython -m src.traj_opt --view RUN_DIR --bucky
          The logo is assets/bucky.png, a PNG with a transparent background. UW-Madison gives the
          Bucky logo files out on request (https://brand.wisc.edu/visual-identity/logos/, "Mascot
          logo"). It is drawn as it is, colours and proportions unchanged: a massless, non-colliding
          mesh cut to the logo's outline, on the flat front of the torso, textured with the image.
"""

from pathlib import Path

import mujoco
import numpy as np

BUCKY_PNG = Path(__file__).resolve().parents[1] / "assets" / "bucky.png"

# Where the logo goes, in the torso_link frame. The front of the torso is the flat plane x = 0.073,
# clear from z = 0.08 (its lower band) up to the "Unitree H1" lettering at z = 0.327; y = 0 is its
# middle. The logo sits 0.5 mm in front of it, as large as fits the box at its own proportions.
CHEST = {"body": "torso_link", "x_m": 0.0735, "z_m": 0.195, "max_height_m": 0.15, "max_width_m": 0.16}


def render_model(scene_xml, bucky=False):
    """The model that draws the frames: the scene itself, or with bucky a copy wearing the logo."""
    if not bucky:
        return mujoco.MjModel.from_xml_path(str(scene_xml))
    if not BUCKY_PNG.exists():
        raise SystemExit(f"--bucky needs the Bucky Badger logo at {BUCKY_PNG}, a PNG with a transparent "
                         "background. UW-Madison gives the logo files out on request: "
                         "https://brand.wisc.edu/visual-identity/logos/ (Mascot logo).")
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    add_logo(spec, BUCKY_PNG, **CHEST)
    return spec.compile()


def add_logo(spec, png, body, x_m, z_m, max_height_m, max_width_m, name="bucky"):
    """Add the image png to the front (the +x side) of `body` in spec, centred at (x_m, 0, z_m) in its
    frame. MuJoCo's renderer ignores a texture's transparency, so the mesh covers only the opaque
    pixels (alpha >= 0.5), band by band of image rows, and the half-transparent edge pixels are
    blended with the body's own colour (its first geom's)."""
    from PIL import Image
    target = spec.body(body)
    image = np.asarray(Image.open(png).convert("RGBA"), dtype=float) / 255.0
    alpha = image[..., 3:]
    rgb = image[..., :3] * alpha + np.asarray(target.geoms[0].rgba[:3]) * (1.0 - alpha)
    if max(rgb.shape[:2]) > 1024:                       # plenty for a 15 cm logo; keeps the texture light
        size = tuple(round(1024 * n / max(rgb.shape[:2])) for n in rgb.shape[1::-1])
        rgb = np.asarray(Image.fromarray(np.round(255 * rgb).astype(np.uint8)).resize(size, Image.LANCZOS)) / 255.0
        alpha = np.asarray(Image.fromarray(np.round(255 * alpha[..., 0]).astype(np.uint8)).resize(size, Image.LANCZOS))[..., None] / 255.0
    H, W = rgb.shape[:2]
    texture = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=W, height=H, nchannel=3)
    texture.data = np.round(255 * rgb).astype(np.uint8).tobytes()
    material = spec.add_material(name=name, specular=0.5, shininess=0.5)      # shaded like the robot's parts
    textures = list(material.textures)
    textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = name
    material.textures = textures
    scale = min(max_height_m / H, max_width_m / W)                         # metres per pixel
    half_w, half_h = 0.5 * W * scale, 0.5 * H * scale
    vert, uv, face = [], [], []
    for u0, u1, v0, v1 in _opaque_runs(alpha[..., 0], rows=min(H, 300)):
        n = len(uv) // 2
        for u, v in ((u0, v1), (u1, v1), (u1, v0), (u0, v0)):           # counter-clockwise, seen from +x
            vert += [0.0, half_w * (2 * u - 1), half_h * (1 - 2 * v)]    # image rows run down from the top
            uv += [u, v]
        face += [n, n + 1, n + 2, n, n + 2, n + 3]
    mesh = spec.add_mesh(name=name, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    mesh.uservert, mesh.usertexcoord, mesh.userface = vert, uv, face
    target.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=name,
                    contype=0, conaffinity=0, group=1, density=0.0, pos=[x_m, 0.0, z_m])


def _opaque_runs(alpha, rows):
    """Rectangles (u0, u1, v0, v1), in fractions of the image (v down from the top), that cover its
    pixels with alpha >= 0.5: in each of `rows` bands of image rows, every run of columns holding
    such a pixel."""
    H, W = alpha.shape
    edges = np.linspace(0, H, rows + 1).round().astype(int)
    runs = []
    for r0, r1 in zip(edges[:-1], edges[1:]):
        if r1 > r0:
            inside = np.r_[0, (alpha[r0:r1] >= 0.5).any(axis=0), 0].astype(int)
            starts, ends = np.flatnonzero(np.diff(inside) == 1), np.flatnonzero(np.diff(inside) == -1)
            runs += [(c0 / W, c1 / W, r0 / H, r1 / H) for c0, c1 in zip(starts, ends)]
    return runs
