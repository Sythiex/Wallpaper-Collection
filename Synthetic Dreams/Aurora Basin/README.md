# Synthetic Dreams // Aurora Basin

[Animation demo](previews/motion.mp4)

![Aurora Basin](previews/Aurora%20Basin.png)

## Download

To use with Wallpaper Engine, subscribe on the [Steam Workshop page](https://steamcommunity.com/sharedfiles/filedetails/?id=3857104784). The raw video can be found in releases.

## Description

The northern lights drift above a snow-covered pine forest. A lone mountain rises in the distance, mirrored in the lake below.

The entire scene is rendered as animated ASCII art using custom GLSL shaders. Characters are selected based on the shapes and textures of a base image. Cells are subdivided along terrain silhouettes and material boundaries to preserve fine detail. The falling snow uses a similar technique to smooth its movement between cells. The aurora, its reflections on the lake, and its lighting influence are all procedurally generated.

4K UHD (3840 × 2160) | 30 FPS | seamless 60-second loop

Tags: ASCII, ASCII art, pixel art, aurora borealis, northern lights, winter, snow, snowfall, pine forest, boreal forest, mountains, lake, reflections, night sky, stars, nature, landscape, retro, sci-fi, digital art, procedural, ambient, relaxing, calming, dark, blue, navy, teal, turquoise, purple, violet

## Project layout

- `assets/landscape.png` is the source image for the terrain. The renderer uses the baked ASCII cells in `assets/cells.npz`.
- `src/` contains the Python renderer, GLSL shaders, thumbnail generator and checks.
- `tests/reference/` contains the pine layout and reference shaders for the lighting and vignette checks.
- `previews/` holds the stills, motion preview and square Workshop GIF.
- `output/` holds the final H.264 video.

## Setup

Use the [shared Python environment](../../README.md#setup-python) in the repository root. Rendering requires OpenGL 4.3. Video and thumbnail generation use FFmpeg, with ffprobe for video verification.

The V3.6 render used Python 3.13.12, glcontext 3.2.0, ModernGL 5.13.0, NumPy 2.5.5 and Pillow 13.0.0.

Run the following commands from the Aurora Basin folder. Set the interpreter path once per session.

```powershell
$python = (Resolve-Path '..\..\.venv\Scripts\python.exe').Path
```

## Checks

```powershell
& $python src/check_scene.py
& $python src/check_lighting.py
& $python src/check_vignette.py
& $python src/render.py check
& $python src/verify.py
```

## Rebuild

The baked cells are ready to use. To regenerate them from the source image, run `& $python src/render.py bake` first.

```powershell
& $python src/render.py still
& $python src/render.py still --frame 1080
& $python src/render.py preview
& $python src/thumbnail.py
& $python src/render.py video
```

The video export uses NVENC with QP 17, a 300-frame keyframe interval and limited-range BT.709 color. It checks metadata, the loop transition and a full decode before replacing the existing MP4. To encode with libx264, append `--cpu` to the preview or video command. This changes compression settings and still requires a GPU for rendering.
