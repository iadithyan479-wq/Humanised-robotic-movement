"""Real offscreen MuJoCo RGB rendering of Unitree G1 dodge episodes (PNG strips + GIF)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from orcs_project.config import RECORDINGS_DIR, RESULTS_DIR, STEP_DT, TASK_SONIC


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _build_render_model(ball_radius: float = 0.127) -> tuple[mujoco.MjModel, int, int]:
    """Compile the exact ORCS flat-hand Unitree G1 + ball MuJoCo model matching env entity order."""
    import mjlab  # noqa: F401
    from mjlab.scene import Scene, SceneCfg
    from mjlab.terrains import TerrainEntityCfg
    from orcs.assets import BALL_BODY_NAME, ball_entity_cfg, get_g1_flat_hand_cfg

    import orcs  # noqa: F401

    # Match dodge_env_cfg order (ball first, robot second) so qpos indices match verbatim.
    scene_cfg = SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={
            BALL_BODY_NAME: ball_entity_cfg(radius=ball_radius, mass=0.62, rgb=(0.94, 0.27, 0.14)),
            "robot": get_g1_flat_hand_cfg(),
        },
        num_envs=1,
        env_spacing=2.5,
    )
    scene = Scene(scene_cfg, device="cpu")
    model = scene.compile()
    # Slight visual polish: sky dome tint + crisp lighting so frames never have a pure-black sky.
    model.vis.headlight.ambient[:] = [0.46, 0.48, 0.54]
    model.vis.headlight.diffuse[:] = [0.78, 0.78, 0.75]
    model.vis.rgba.haze[:] = [0.11, 0.16, 0.27, 1.0]
    model.vis.map.znear = 0.05
    model.vis.map.fogstart = 6.0
    model.vis.map.fogend = 18.0
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 960)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 720)

    ball_qadr = int(model.joint(f"{BALL_BODY_NAME}/floating_base_joint").qposadr[0])
    robot_qadr = int(model.joint("robot/floating_base_joint").qposadr[0])
    if ball_qadr != 0 or robot_qadr != 7:
        raise RuntimeError(
            f"Unexpected qpos layout: ball_qadr={ball_qadr}, robot_qadr={robot_qadr}"
        )
    return model, robot_qadr, ball_qadr


def _ascii_safe(text: str) -> str:
    return text.replace("—", "-").replace("–", "-")


def _annotate_frame(
    img: np.ndarray,
    title: str,
    subtitle: str,
    badge: str | None = None,
    badge_color=(14, 165, 233),
) -> Image.Image:
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil, "RGBA")
    w, _h = pil.size
    font_title = _load_font(15)
    font_sub = _load_font(12)
    font_badge = _load_font(12)
    draw.rectangle([0, 0, w, 50], fill=(15, 23, 42, 215))
    draw.text((12, 7), _ascii_safe(title), fill=(248, 250, 252, 255), font=font_title)
    draw.text((12, 28), _ascii_safe(subtitle), fill=(148, 163, 184, 255), font=font_sub)
    if badge:
        bw = max(96, len(badge) * 8 + 20)
        draw.rounded_rectangle([w - bw - 10, 11, w - 10, 39], radius=6, fill=(*badge_color, 235))
        draw.text((w - bw + 2, 18), _ascii_safe(badge), fill=(255, 255, 255, 255), font=font_badge)
    return pil


def render_episode_gif(
    npz_path: Path,
    meta: dict[str, Any],
    out_gif: Path,
    *,
    width: int = 640,
    height: int = 420,
    stride: int = 3,
) -> Path:
    """Render a recorded .npz episode into an animated GIF using native MuJoCo."""
    rec = np.load(npz_path)
    qpos_seq = rec["qpos"]
    pelvis_d = rec["pelvis_clearance"]
    body_d = rec["body_surface_clearance"]
    in_flight = rec["in_flight"]

    model, _rq, _bq = _build_render_model(ball_radius=float(meta.get("ball_radius_m", 0.127)))
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.25, 0.0, 0.85]
    cam.distance = 4.3
    cam.elevation = -14.0
    cam.azimuth = 128.0

    # Match qpos length safely in case of minor freejoint ordering difference.
    copy_nq = min(model.nq, qpos_seq.shape[1])

    hit_steps = {e["step"] for e in meta.get("events", []) if e["event"] == "hit"}
    dodge_steps = {e["step"] for e in meta.get("events", []) if e["event"] == "dodge"}

    renderer = mujoco.Renderer(model, height, width)
    frames: list[Image.Image] = []
    try:
        for t in range(0, len(qpos_seq), stride):
            data.qpos[:copy_nq] = qpos_seq[t, :copy_nq]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()

            badge = None
            badge_col = (14, 165, 233)
            if any(t <= hs < t + stride for hs in hit_steps):
                badge = "BALL HIT"
                badge_col = (239, 68, 68)
            elif any(t <= ds < t + stride for ds in dodge_steps):
                badge = "DODGED!"
                badge_col = (34, 197, 94)
            elif bool(in_flight[t]):
                badge = "INCOMING"
                badge_col = (245, 158, 11)

            subtitle = (
                f"t={t*STEP_DT:4.2f}s | pelvis_d={pelvis_d[t]:.2f}m | "
                f"min_link_d={body_d[t]:.2f}m | outcome={meta['outcome'].upper()}"
            )
            frames.append(_annotate_frame(rgb, meta["label"], subtitle, badge, badge_col))
    finally:
        renderer.close()

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    # Pause slightly on the final frame.
    durations = [int(round(STEP_DT * stride * 1000))] * len(frames)
    if durations:
        durations[-1] = 800
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out_gif


def render_keyframe_strip(
    npz_path: Path,
    meta: dict[str, Any],
    out_png: Path,
    *,
    num_frames: int = 5,
    width: int = 384,
    height: int = 280,
) -> Path:
    """Render a clean horizontal MuJoCo action strip centered on the peak incoming throw."""
    rec = np.load(npz_path)
    qpos_seq = rec["qpos"]
    body_d = rec["body_surface_clearance"]
    in_flight = rec["in_flight"]

    # Pick the step with closest incoming ball for maximum visual clarity.
    flight_idxs = np.where(in_flight)[0]
    if len(flight_idxs) > 0:
        center = int(flight_idxs[np.argmin(body_d[flight_idxs])])
    else:
        center = len(qpos_seq) // 2

    span = 12  # +/- 0.24 s around closest approach
    lo = max(0, center - span)
    hi = min(len(qpos_seq) - 1, center + span)
    sample_idxs = [int(x) for x in np.linspace(lo, hi, num_frames)]

    model, _rq, _bq = _build_render_model(ball_radius=float(meta.get("ball_radius_m", 0.127)))
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.25, 0.0, 0.85]
    cam.distance = 4.1
    cam.elevation = -12.0
    cam.azimuth = 128.0
    copy_nq = min(model.nq, qpos_seq.shape[1])

    font_tile = _load_font(12)
    font_hdr = _load_font(17)
    renderer = mujoco.Renderer(model, height, width)
    tiles: list[Image.Image] = []
    try:
        for t in sample_idxs:
            data.qpos[:copy_nq] = qpos_seq[t, :copy_nq]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            pil = Image.fromarray(rgb)
            draw = ImageDraw.Draw(pil, "RGBA")
            draw.rectangle([0, height - 30, width, height], fill=(15, 23, 42, 210))
            draw.text((10, height - 22), f"t={t*STEP_DT:.2f}s   link_d={body_d[t]:.2f}m", fill=(248, 250, 252, 255), font=font_tile)
            tiles.append(pil)
    finally:
        renderer.close()

    header_h = 46
    strip = Image.new("RGB", (width * num_frames, height + header_h), (15, 23, 42))
    draw = ImageDraw.Draw(strip)
    draw.text(
        (16, 13),
        _ascii_safe(f"{TASK_SONIC} - {meta['label']}   (outcome: {meta['outcome'].upper()}, dodges: {meta['dodges']}, hits: {meta['hits']})"),
        fill=(248, 250, 252),
        font=font_hdr,
    )
    for k, tile in enumerate(tiles):
        strip.paste(tile, (k * width, header_h))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out_png)
    return out_png


def render_all_recordings(
    manifest: list[dict[str, Any]],
    recordings_dir: Path = RECORDINGS_DIR,
    out_dir: Path = RESULTS_DIR,
) -> dict[str, str]:
    """Render GIFs and keyframe strips for saved replay episodes."""
    rendered: dict[str, str] = {}
    for meta in manifest:
        npz_path = recordings_dir / meta["file"]
        if not npz_path.is_file():
            continue
        gif_path = out_dir / f"replay_{meta['id']}.gif"
        render_episode_gif(npz_path, meta, gif_path)
        rendered[f"gif_{meta['id']}"] = str(gif_path)
        if meta["id"] in ("release_best_dodge", "initial_hit", "release_failure"):
            strip_path = out_dir / f"strip_{meta['id']}.png"
            render_keyframe_strip(npz_path, meta, strip_path)
            rendered[f"strip_{meta['id']}"] = str(strip_path)
    return rendered
