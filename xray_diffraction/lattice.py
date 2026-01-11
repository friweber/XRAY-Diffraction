import numpy as np

def create_lattice(lattice_type, a0, n_cells, temp_factor=0.0, strain_matrix=None):
    """
    Generates a crystal lattice (BCC or FCC) with optional thermal noise and strain.
    
    Parameters
    ----------
    lattice_type : str
        Type of lattice to generate: 'bcc' or 'fcc'.
    a0 : float
        Lattice constant.
    n_cells : int
        Number of unit cells along each dimension (resulting cube will be n_cells^3 unit cells).
    temp_factor : float, optional
        Standard deviation of Gaussian noise added to positions (simulating thermal fluctuations), by default 0.0.
    strain_matrix : np.ndarray, optional
        3x3 strain matrix to apply. If None, identity matrix is assumed.
    
    Returns
    -------
    np.ndarray
        (N, 3) array of atom coordinates.
    """
    lattice_type = lattice_type.lower()
    if lattice_type not in ['bcc', 'fcc']:
        raise ValueError(f"Unknown lattice type: {lattice_type}. Supported: 'bcc', 'fcc'")

    # 1. Generate corner coordinates (Simple Cubic basis)
    grid = np.arange(n_cells)
    i, j, k = np.meshgrid(grid, grid, grid, indexing='ij')
    
    # Corner atoms
    pts_corner = np.stack([i, j, k], axis=-1).reshape(-1, 3) * a0
    
    pts_list = [pts_corner]

    if lattice_type == 'bcc':
        # Body-centered atoms
        pts_body = pts_corner + np.array([a0/2, a0/2, a0/2])
        pts_list.append(pts_body)
        
    elif lattice_type == 'fcc':
        # Face-centered atoms
        pts_face1 = pts_corner + np.array([a0/2, a0/2, 0])
        pts_face2 = pts_corner + np.array([a0/2, 0, a0/2])
        pts_face3 = pts_corner + np.array([0, a0/2, a0/2])
        pts_list.extend([pts_face1, pts_face2, pts_face3])
    
    pts = np.vstack(pts_list)
    
    if temp_factor > 0:
        pts += np.random.normal(0, temp_factor, pts.shape) # Thermal noise
    
    # If no strain use identity matrix
    if strain_matrix is not None:
        pts = pts @ strain_matrix.T

    return pts
