# Nested Fourier-enhanced neural operator for efficient modeling of radiation transfer in fires

The data and code for the paper [Nested Fourier-enhanced neural operator for efficient modeling of radiation transfer in fires](https://doi.org/10.1016/j.engappai.2026.116753), *Engineering Applications of Artificial Intelligence*, 188, 116753, 2027.

## Data

The datasets of the 2D pool fire and the 3D McCaffrey fire with fixed and variable heat release rates are available on [OneDrive](https://yaleedu-my.sharepoint.com/:f:/g/personal/lu_lu_yale_edu/IgAfKIDwYh04QYaxdDErscP3AYjedAjj2KKfijnNC0DySl0?e=mT5UJm). See [data](data) for a small demo dataset.

## Code

The code can be found in the [src](src) folder.
- [2D pool fire](src/2d_pool_fire/)
- [3D McCaffrey fire with fixed heat release rate](src/3d_McCaffrey_single_hrr/)
- [3D McCaffrey fire with variable heat release rates](src/3d_McCaffrey_variable_hrr/)
- [Baselines](src/baselines/) (non-nested Fourier-MIONet, nested 3D U-Net, level-independent Fourier-MIONet)

The code uses the PyTorch backend of [DeepXDE](https://github.com/lululxvi/deepxde) (see [requirements.txt](requirements.txt)). To run the nested Fourier-MIONet on the demo data, use the `--demo` option of [McCaffrey_single_training.py](src/3d_McCaffrey_single_hrr/McCaffrey_single_training.py) and [McCaffrey_nested_testing.py](src/3d_McCaffrey_single_hrr/McCaffrey_nested_testing.py).

## Cite this work

If you use this data or code for academic research, you are encouraged to cite the following paper:

```
@article{jiao2027nested,
  author  = {Jiao, Anran and Jiang, Wengyao and Lu, Xiaoyi and Wang, Yi and Lu, Lu},
  title   = {Nested Fourier-enhanced neural operator for efficient modeling of radiation transfer in fires},
  journal = {Engineering Applications of Artificial Intelligence},
  volume  = {188},
  pages   = {116753},
  year    = {2027},
  doi     = {https://doi.org/10.1016/j.engappai.2026.116753}
}
```

## Questions

To get help on how to use the data or code, simply open an issue in the GitHub "Issues" section.
