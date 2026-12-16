![Example Snowflakes](media/collage_medium.jpg)

# snowflake2

A snowflake simulator written in Python. It grows realistic snowflakes by modelling water vapour diffusing and freezing into ice at a mesoscopic scale, where each cell of the grid stands for millions of water molecules. The model comes from the paper "[Modeling Snow Crystal Growth II: A mesoscopic lattice map with plausible dynamics](https://www.sciencedirect.com/science/article/abs/pii/S0167278907003387)" by Janko Gravner and David Griffeath (a copy is in `papers/h2l.pdf`).

This is a vectorised rewrite of the [original simulator](https://github.com/vishnubob/snowflake) by Rachael Holmes and Giles Hall. It runs on [JAX](https://github.com/jax-ml/jax), so it works on a CPU and is much faster on a GPU.

Each snowflake is seeded from a name, so the same name always grows the same snowflake. The program writes a colourised PNG and an SVG suited to laser cutting, and it can optionally make layered STL files for 3D printing.

![Example Snowflake](media/example.png)

## Requirements

- Python 3.10 or newer. Tested on Python 3.13 with NumPy 2.5, JAX 0.12, SciPy 1.18, scikit-learn 1.10, Matplotlib 3.11 and Pillow 13.
- The Python packages in `requirements.txt`.
- [potrace](https://potrace.sourceforge.net/), which traces the bitmap layers into SVG.
- [OpenSCAD](https://openscad.org/), needed only for the 3D printing pipeline.

## Installation

Install the external programs first:

```sh
# macOS (Homebrew)
brew install potrace
brew install --cask openscad

# Debian / Ubuntu
sudo apt install potrace openscad
```

On Windows, install potrace and OpenSCAD from their websites and make sure both are on your `PATH`.

Then install the Python packages, ideally in a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For GPU support, install the CUDA build of JAX in place of the plain one. See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## Usage

Run the script from the repository folder, because it reads `snowflake.ini` from the current folder:

```sh
python3 snowflake.py -n "Your Name"
```

Output goes to `content/SnowflakeDesigns/<name>_<serial>/`. That folder holds:

- `<name>_<serial>.png`: the colourised snowflake
- `<name>_<serial>.svg`: the combined layer outlines, for laser cutting
- `output_trace*.svg` and `input_image*.bmp`: the individual traced layers
- `*.scad` and `STL_folder/*.stl`: the 3D printing files (3D pipeline only)

### Options

Defaults come from `snowflake.ini`. Options given on the command line override them.

| Option | Description |
| --- | --- |
| `-n`, `--name` | Name used to seed the snowflake. Only letters are kept, and the name is lower-cased. |
| `-W`, `--width` / `-H`, `--height` | Size of the simulation grid in cells. Larger grids give more detail but take longer. |
| `-m`, `--max-steps` | Maximum number of simulation steps. |
| `-l`, `--layers` | Number of layers for the SVG and 3D output (maximum 5). |
| `-c`, `--color_map` | [Matplotlib colour map](https://matplotlib.org/stable/gallery/color/colormap_reference.html) for the PNG. |
| `-a`, `--show_axis` | Show axes on the PNG. |
| `-M`, `--margin` | Margin around the snowflake in the SVG, in inches. |
| `-X`, `--extrude` | Run the 3D printing pipeline (SVG layers to STL with OpenSCAD). |

`-s/--size` and `-L/--laser` are accepted but don't change the output yet.

### 3D printing

The 3D pipeline extrudes each traced layer to a different height with OpenSCAD and writes one STL per layer to `STL_folder/`. Slice them with Cura, PrusaSlicer or a similar slicer.

The pipeline finds OpenSCAD through the `OpenSCADPath` setting in `snowflake.ini`. On Windows it runs `openscad.com` from your `PATH`.

## Credits

- Model: Janko Gravner and David Griffeath.
- Original simulator: Rachael Holmes and Giles Hall ([vishnubob/snowflake](https://github.com/vishnubob/snowflake)).
- Vectorised JAX version: Giles Hall, adapted here by Sean Hammond.

## License

MIT. See `LICENSE`.
