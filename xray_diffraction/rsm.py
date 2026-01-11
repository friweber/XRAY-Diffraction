import torch
import numpy as np

def calculate_rsm(pts, hkl_center, a0, span=0.15, res=80, device=None, max_memory_gb=4.0, backend='auto'):
    """
    Calculates the 3D Reciprocal Space Map (RSM) intensity.
    
    Parameters
    ----------
    pts : np.ndarray
        (N, 3) array of atom coordinates.
    hkl_center : list or tuple
        (h, k, l) center of the reciprocal space region of interest.
    a0 : float
        Lattice constant used for normalization (Q = 2*pi/a0 * h).
    span : float, optional
        Range in reciprocal lattice units (+/- span from center), by default 0.15.
    res : int, optional
        Grid resolution (res x res x res), by default 80.
    device : str, optional
        Computation device ('cuda', 'cpu') for torch backend. If None, automatically selects CUDA if available.
    max_memory_gb : float, optional
        Maximum GPU memory usage target in GB to avoid OOM errors, by default 4.0.
    backend : str, optional
        'auto', 'torch', or 'numpy'. Defaults to 'auto' (prefers torch if available).
        
    Returns
    -------
    tuple
        (intensities, axes)
        - intensities: (res, res, res) numpy array normalized by number of atoms.
        - axes: tuple of (h_vals, k_vals, l_vals) coordinates.
    """
    if backend == 'auto':
        backend = 'torch' if torch.cuda.is_available() else 'numpy'
        
    if backend == 'torch':
        return _calculate_rsm_torch(pts, hkl_center, a0, span, res, device, max_memory_gb)
    elif backend == 'numpy':
        return _calculate_rsm_numpy(pts, hkl_center, a0, span, res)
    else:
        raise ValueError(f"Unknown backend: {backend}")

def _calculate_rsm_numpy(pts, hkl_center, a0, span, res):
    N = len(pts)
    q_base = 2 * np.pi / a0
    
    h_min, h_max = hkl_center[0] - span, hkl_center[0] + span
    k_min, k_max = hkl_center[1] - span, hkl_center[1] + span
    l_min, l_max = hkl_center[2] - span, hkl_center[2] + span
    
    h_vals = np.linspace(h_min, h_max, res) * q_base
    k_vals = np.linspace(k_min, k_max, res) * q_base
    l_vals = np.linspace(l_min, l_max, res) * q_base
    
    # Pre-calculate 1D phases: (res, N)
    exp_x = np.exp(1j * np.outer(h_vals, pts[:, 0]))
    exp_y = np.exp(1j * np.outer(k_vals, pts[:, 1]))
    exp_z = np.exp(1j * np.outer(l_vals, pts[:, 2]))
    
    # (res_h, 1, N) * (1, res_k, N) -> (res_h, res_k, N) -> (res_h*res_k, N)
    phase_xy_all = (exp_x[:, np.newaxis, :] * exp_y[np.newaxis, :, :]).reshape(-1, N)
    
    # (res*res, N) @ (N, res) -> (res*res, res)
    intensities = np.abs((phase_xy_all @ exp_z.T)).reshape(res, res, res)**2
    
    intensities = intensities / N
    
    return (intensities, 
            (h_vals/q_base, k_vals/q_base, l_vals/q_base))


def _calculate_rsm_torch(pts, hkl_center, a0, span=0.15, res=80, device=None, max_memory_gb=4.0):
    """
    Internal PyTorch implementation.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    pts_t = torch.tensor(pts, dtype=torch.float32, device=device)
    N = len(pts)
    
    q_base = 2 * np.pi / a0
    
    # Create coordinate grids
    h_min, h_max = hkl_center[0] - span, hkl_center[0] + span
    k_min, k_max = hkl_center[1] - span, hkl_center[1] + span
    l_min, l_max = hkl_center[2] - span, hkl_center[2] + span
    
    h_vals_t = torch.linspace(h_min, h_max, res, device=device) * q_base
    k_vals_t = torch.linspace(k_min, k_max, res, device=device) * q_base
    l_vals_t = torch.linspace(l_min, l_max, res, device=device) * q_base

    # Pre-calculate 1D phases: (res, N)
    exp_x = torch.exp(1j * torch.outer(h_vals_t, pts_t[:, 0]))
    exp_y = torch.exp(1j * torch.outer(k_vals_t, pts_t[:, 1]))
    exp_z = torch.exp(1j * torch.outer(l_vals_t, pts_t[:, 2]))
    
    # Estimate memory for the full (res*res, N) intermediate tensor
    # Complex64 = 8 bytes per element
    required_mem_gb = (res * res * N * 8) / 1e9
    
    # Transpose exp_z for matmul: (res, N) -> (N, res)
    exp_z_T = exp_z.T

    if required_mem_gb < max_memory_gb:
        # --- PATH A: Fully Vectorized (Fastest) ---
        # 1. Create XY phase volume: (res_h, 1, N) * (1, res_k, N) -> (res_h, res_k, N)
        # 2. Reshape to (res_h * res_k, N)
        phase_xy_all = (exp_x.unsqueeze(1) * exp_y.unsqueeze(0)).reshape(-1, N)
        
        # 3. Huge Matrix Mult: (res*res, N) @ (N, res) -> (res*res, res)
        # 4. Reshape and Magnitude
        intensities = torch.mm(phase_xy_all, exp_z_T).reshape(res, res, res).abs().square()
        
    else:
        # --- PATH B: Chunked (Memory Safe) ---
        # Chunk logic along the first dimension (h) to reduce peak memory
        intensities = torch.empty((res, res, res), device=device, dtype=torch.float32)
        chunk_size = int(max_memory_gb * 1e9 / (res * N * 8)) 
        chunk_size = max(1, min(res, chunk_size))
        
        for i in range(0, res, chunk_size):
            end_i = min(i + chunk_size, res)
            
            # (chunk, 1, N) * (1, res, N) -> (chunk, res, N) -> (chunk*res, N)
            phase_xy_chunk = (exp_x[i:end_i].unsqueeze(1) * exp_y.unsqueeze(0)).reshape(-1, N)
            
            # (chunk*res, N) @ (N, res) -> (chunk*res, res)
            chunk_result = torch.mm(phase_xy_chunk, exp_z_T)
            
            intensities[i:end_i] = chunk_result.reshape(end_i-i, res, res).abs().square()

    # Normalize by N
    intensities = intensities / N
    
    # Prepare axes for return (convert back to reciproc. units)
    return (intensities.cpu().numpy(), 
            (h_vals_t.cpu().numpy()/q_base, 
             k_vals_t.cpu().numpy()/q_base, 
             l_vals_t.cpu().numpy()/q_base))
