# 3D reconstruction in 234 bytes of Python

Give it 17 depth readings from one angle and it predicts a 3D airplane. The same program handles the chair, table and four digits in [the video](assets/2027-234.mp4).

[Run the demo](#run-the-demo) · [Readable Python](readable.py) · [How it works](#how-it-works) · [Results](#results)

![Three examples showing sparse input points, predicted volumes and original CAD shapes](assets/examples.png)

## The entire model

```python
import numpy,scipy.ndimage as n
x,y,z=numpy.indices([24]*3)
d=s[(x+y)//2-6*z//5+28,x-y+24]
r=d-x-y
b=r==1
g=lambda i,a=b:n.gaussian_filter(a+a[:,::-1]+0.,i)**.5
j=5*g(3)
h=b|(g(.8)+g((4,0,4))+g((4,4,0))*(1+j*j)-j*g(.8,v:=d>r*d)>.37)>v
```

[model.py](model.py) is exactly 234 bytes, including imports and fitted constants. It reads a NumPy array `s` and writes the Boolean volume `h`. Python, NumPy, SciPy, input data and rendering are external. There is no separate weights file.

## Run the demo

With [uv](https://docs.astral.sh/uv/) installed, run these commands to open a rotatable airplane.

```sh
git clone https://github.com/vivandoshi08/sparse-3d-234b.git
cd sparse-3d-234b
uv run --with-requirements requirements.txt python demo.py plane
```

Or install the dependencies in your Python environment and run the demo directly.

```sh
python -m pip install -r requirements.txt
python demo.py chair
python demo.py table --save table.png
python demo.py --check
```

Choose `plane`, `chair`, `table`, `two`, `zero`, `second-two` or `seven`. The check compares each output with the video prediction and verifies the file size. To use your own depth map, call `from readable import reconstruct` and then `h = reconstruct(s)`.

## How it works

1. **Find the surface.** Each of 13,824 voxels projects onto a pixel in a depth map. A depth hit tells us the surface location and rules out the space between it and the camera. In the airplane demo, 17 hits rule out another 108 voxels.
2. **Estimate the missing shape.** Mirror the hits and apply Gaussian filters at different scales. A zero filter width along one axis lets evidence spread within a plane.
3. **Decide which voxels to fill.** The equation gives more weight to horizontal surfaces in dense regions. The final mask keeps every observed hit and leaves known free space empty.

The video traces the outline from the prediction and reveals the voxels in score order. Each digit in 2027 uses its own simulated scan. The camera rotation is for viewing.

### Input convention

The input is a 56 × 48 integer array from a fixed orthographic camera. For each occupied voxel with coordinates from 0 to 23, compute the following.

```python
row = (x + y) // 2 - (6 * z) // 5 + 28
column = x - y + 24
s[row, column] = max(s[row, column], x + y + 1)
```

Start with zeros. Keep a random 10% of nonzero pixels, rounded down, and set the rest to zero. Zero means unknown. The output is a 24 × 24 × 24 occupancy grid with z pointing up. Fixed pose, scale and approximate symmetry matter. The model can miss thin structures or fill gaps incorrectly.

### What was learned?

We designed the projection, reflection and filter features with Astra. [PySR](https://github.com/MilesCranmer/PySR) searched for an equation using 55,000 labeled voxels from 500 aligned training objects, equally split across airplanes, chairs, tables and sofas. We selected the complexity-18 expression in the [search log](research/wide.csv) using 180 validation objects. We rounded the fitted divisor from −0.2393358 to −0.2, which simplifies to the factor 5 in `j`, and selected the 0.37 cutoff on validation.

## Results

On 350 aligned CAD objects with two random samples of each, the [250-byte program](research/discovered.py) and the 234-byte rewrite produced identical volumes. These objects were used in previous evaluations. The three examples above were selected for clarity. The digits are excluded from the benchmark.

| Measure | Mean voxel IoU |
| --- | ---: |
| Entire volume | 45.77% |
| After excluding measured hits | 43.81% |
| Swapping predictions within each category | 19.46% |

Voxel IoU is the fraction of the combined volume where prediction and reference overlap. Run `python research/results.py` to recompute these means from the saved scores. The repository includes demo inputs and predictions. Full retraining and benchmark inference require the original project loaders and 3D ShapeNets data.

## Authors

[Vivan Doshi](https://github.com/vivandoshi08) and [Shaunik Musukula](https://github.com/shaunikm). Shaunik reduced the program from 250 to 234 bytes.
