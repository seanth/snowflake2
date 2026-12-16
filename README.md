![Example Snowflakes](media/collage_medium.jpg)

# snowflake2

A snowflake simulator written in Python. It grows realistic snowflakes by modelling water vapour diffusing and freezing into ice at a mesoscopic scale, where each cell of the grid stands for millions of water molecules. The model comes from the paper "[Modeling Snow Crystal Growth II: A mesoscopic lattice map with plausible dynamics](https://www.sciencedirect.com/science/article/abs/pii/S0167278907003387)" by Janko Gravner and David Griffeath (a copy is in `papers/h2l.pdf`).

This is a vectorised rewrite of the [original simulator](https://github.com/vishnubob/snowflake) by Rachael Holmes and Giles Hall. It runs on [JAX](https://github.com/jax-ml/jax), so it works on a CPU and is much faster on a GPU.

Each snowflake is seeded from a name, so the same name always grows the same snowflake. The program writes a colourised PNG, a combined SVG of the layer outlines, and a stepped relief STL for 3D printing.

![Example Snowflake](media/example.png)

## Requirements

- Python 3.10 or newer. Tested on Python 3.13 with NumPy 2.5, JAX 0.12, SciPy 1.18, scikit-learn 1.10, Matplotlib 3.11, Pillow 13 and manifold3d 4.0.
- The Python packages in `requirements.txt`.
- [potrace](https://potrace.sourceforge.net/), which traces the bitmap layers into SVG.

## Installation

Install potrace first:

```sh
# macOS (Homebrew)
brew install potrace

# Debian / Ubuntu
sudo apt install potrace
```

On Windows, download potrace from its website and make sure it is on your `PATH`.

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
- `<name>_<serial>.svg`: the combined layer outlines (see [Laser cutting](#laser-cutting-untested))
- `output_trace*.svg` and `input_image*.bmp`: the individual traced layers
- `<name>_<serial>.stl`: the 3D relief (3D pipeline only)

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
| `-X`, `--extrude` | Run the 3D printing pipeline. It is already on by default through `pipeline_3d` in `snowflake.ini`. |

`-s/--size` and `-L/--laser` are accepted but don't change the output yet.

### 3D printing

The 3D pipeline turns the traced layers into a single stepped relief, so the print has texture instead of a flat top. With the default 5 layers the steps are 0.4, 0.8, 1.2, 1.6 and 2.0 mm (set the tallest with `RELIEF_HEIGHT_MM` in `snowflake.py`). Layer 1 gets the lowest step and layer 5 the highest, in the order K-means numbers the layers, the same as the original OpenSCAD pipeline. That order doesn't follow crystal mass, so the height pattern won't match the colours in the PNG. The whole outline forms the bottom step, so the relief prints as one piece.

The output is one watertight STL at the same physical size as the SVG (about 84 mm across), centred on the origin. Open it in Cura, PrusaSlicer or a similar slicer and print it flat side down. It is built in Python with [manifold3d](https://github.com/elalish/manifold), so no CAD program is needed.

If the program prints `Warning: the relief has more than one separate piece`, the traced outline itself has small islands that aren't joined to the main body. The slicer will print them as loose bits; delete them there if you don't want them.

### Laser cutting (untested)

The combined SVG came from the original project and was intended for laser cutting, but it has not been tested on a laser cutter. What it contains:

- each layer as an outline stroke in its own colour (blue, cyan, green, purple, orange), for laser software that assigns power or speed by colour
- the snowflake's outer outline and a rounded-rectangle border, both stroked in white
- strokes about 0.19 mm wide, 3.5 in square overall

Before cutting, check it against your machine's conventions. Many drivers only treat hairline strokes as vector cuts, and some ignore white lines. The `-L/--laser` option doesn't change anything yet.

## Credits

- Model: Janko Gravner and David Griffeath.
- Original simulator: Rachael Holmes and Giles Hall ([vishnubob/snowflake](https://github.com/vishnubob/snowflake)).
- Vectorised JAX version: Giles Hall, adapted here by Sean Hammond.

## License

MIT. See `LICENSE`.
