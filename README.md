![Example Snowflakes](https://raw.githubusercontent.com/seanth/snowflake/master/media/collage_medium.jpg)

This is a snowflake simulator written in python based on [work](https://github.com/vishnubob/snowflake) by Rachael Holmes and Giles
Hall.  It builds realistic looking snowflakes by modeling the phase transistions between water molecules at a mesoscopic scale.  The model is lifted (verbatim) from "MODELING SNOW CRYSTAL GROWTH II: A mesoscopic lattice map with plausible dynamics" by Janko Gravner and David Griffeath.

Requirements:

    * configparser
    * numpy
    * scipy               
    * jax                 
    * Pillow
    * matplotlib              
    * sklearn        
    * svgpathtools        
    * svgwrite            

Requirements for 3D Printing:

    * PyPy or Python
    * PIL (PyPy/Python accessible)
    * potrace (For translating SVG)
    * OpenSCAD (For generating STL)
    * CURA or similar slicer for generating gcode and printing

![Example Snowflake](https://raw.githubusercontent.com/seanth/snowflake2/master/media/example.png)
