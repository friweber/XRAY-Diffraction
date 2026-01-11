# X-Ray Diffraction Simulation Library

This library provides high-performance tools for simulating Reciprocal Space Maps (RSMs) of crystal lattices, specifically designed to study the effects of strain and thermal fluctuations. It offers both a standard **NumPy** backend for CPU execution and an optimized **PyTorch** backend for GPU acceleration.

## Features

-   **Lattice Generation**: Easily create BCC and FCC lattices of arbitrary size.
-   **Strain Application**: Apply arbitrary 3x3 strain tensors (shear, normal strain).
-   **Thermal Noise**: Simulate thermal effects by adding Gaussian noise to atom positions.
-   **Flexible RSM Calculation**: 
    -   **NumPy Backend**: Easy to use, no extra dependencies (runs on CPU).
    -   **PyTorch Backend**: Fully vectorized, GPU-accelerated approach for large simulations.
-   **Memory Safety**: Automatic chunking logic prevents GPU Out-Of-Memory errors for large simulations (Torch backend).

## Installation

```bash
pip install -e .
```

*Note: To use the GPU acceleration, you must have PyTorch installed with CUDA support.*

## Quick Start
See `examples/minimal_example.ipynb` for a complete walkthrough.

```python
import numpy as np
import matplotlib.pyplot as plt
from xray_diffraction import lattice, rsm

# 1. Generate Lattice
a0 = 3.5  # Lattice constant
n_cells = 20
# Create BCC lattice (supports 'bcc' or 'fcc')
pts = lattice.create_lattice('bcc', a0, n_cells, temp_factor=0.05)

# 2. Calculate RSM
hkl_center = (2, 0, 0) # Center of the map
span = 0.2             # Range in reciprocal lattice units
res = 50               # Grid resolution (50x50x50)

# The backend argument allows choosing 'numpy', 'torch', or 'auto'
intensities, axes = rsm.calculate_rsm(
    pts, hkl_center, a0, span=span, res=res, backend='auto'
)

# 3. Visualization
plt.imshow(intensities[:, :, res//2].T, origin='lower')
plt.show()
```

## Running Tests

To verify the installation and functionality, run the tests:

```bash
python -m unittest discover tests
```

## License

MIT License
