import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.spatial

from typing import Tuple, Literal

# Import the compiled C++ module
# Ensure the .so file is in the same directory or PYTHONPATH
try:
    import palms_cpp
except ImportError:
    print("Error: Could not import 'palms_cpp'. Ensure the compilation finished successfully and the .so file is accessible.")
    sys.exit(1)


StripeMode = Literal['graph', 'direction_vector']


def estimate_grid_orientation(points: np.ndarray, sample_size: int = 5000) -> float:
    """
    Estimates the principal rotation angle of the point lattice (grid).
    Returns angle in radians [0, pi/2).
    """
    if len(points) < 10: return 0.0
    
    # Sample points
    idx = np.random.choice(len(points), min(len(points), sample_size), replace=False)
    sample = points[idx, :2] # XY only
    
    # Find nearest neighbor for each point (k=2 because k=1 is self)
    tree = scipy.spatial.KDTree(sample)
    # Get vector to neighbor
    # tree.query gives distances/indices. We need actual vectors.
    # So we query, get index of neighbor, and subtract.
    _, neighbor_idx = tree.query(sample, k=2)
    
    # Vectors from point -> neighbor
    # neighbor_idx[:, 1] is the index of the closest neighbor
    vectors = sample[neighbor_idx[:, 1]] - sample
    
    # Calculate angles
    # arctan2 returns [-pi, pi]
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    
    # Map all angles to [0, 90) degrees (modulo pi/2)
    # We assume the grid is orthogonal, so 0, 90, 180, 270 are the "same" orientation
    angles_mod = np.mod(angles, np.pi / 2)
    
    # Histogram to find peak
    # We use a histogram with wrap-around logic or just simple bins
    hist, bin_edges = np.histogram(angles_mod, bins=90, range=(0, np.pi/2))
    
    # Smooth histogram to reduce noise
    hist_smooth = np.convolve(hist, np.ones(5)/5, mode='same')
    
    peak_idx = np.argmax(hist_smooth)
    peak_angle = (bin_edges[peak_idx] + bin_edges[peak_idx+1]) / 2
    
    # print(f"Detected Grid Orientation: {np.degrees(peak_angle):.1f} degrees")
    return peak_angle


def _create_stripes_graph(points: np.ndarray, dir_vec: Tuple[float, float], resolution: float) -> list[np.ndarray]:
    """
    Segments points into linear stripes using a graph-based nearest-neighbor search.
    This links each point to its best 'downstream' neighbor, effectively bridging gaps
    and ignoring grid aliasing artifacts.
    
    Args:
        points: (N, 2) or (N, 3) array of points.
        dir_vec: (u, v) normalized direction vector of the stripe orientation.
        resolution: The grid resolution. Used to define search radius and lateral tolerance.
    """
    N = len(points)
    if N == 0:
        return []

    search_radius = resolution * 5.0 # max distance to consider neighbors
    lateral_tolerance = resolution * 0.6 # lateral deviation allowed

    coords_2d = points[:, :2]
    tree = scipy.spatial.KDTree(coords_2d)
    
    pairs = tree.query_pairs(r=search_radius, output_type='ndarray')
    
    if len(pairs) == 0:
        return [np.array([i], dtype=int) for i in range(N)]

    u_indices = pairs[:, 0]
    v_indices = pairs[:, 1]
    diff_vecs = coords_2d[v_indices] - coords_2d[u_indices]
    
    d_u, d_v = dir_vec
    norm = np.sqrt(d_u**2 + d_v**2)
    d_u, d_v = d_u / norm, d_v / norm
    long_dist = diff_vecs[:, 0] * d_u + diff_vecs[:, 1] * d_v

    lat_dist = np.abs(diff_vecs[:, 0] * d_v - diff_vecs[:, 1] * d_u)

    # We want directed edges (source -> target). 
    # KDTree returns undirected pairs (i < j).
    # If long_dist > 0, i is upstream of j (i -> j).
    # If long_dist < 0, j is upstream of i (j -> i).
    
    # Valid connections:
    # 1. Must be roughly aligned (lateral deviation < tolerance)
    # 2. Must not be the same point (abs(long_dist) > epsilon)
    valid_mask = (lat_dist < lateral_tolerance) & (np.abs(long_dist) > 1e-4)
    
    valid_pairs = pairs[valid_mask]
    valid_long = long_dist[valid_mask]
    
    swap_mask = valid_long < 0
    
    sources = np.where(swap_mask, valid_pairs[:, 1], valid_pairs[:, 0])
    targets = np.where(swap_mask, valid_pairs[:, 0], valid_pairs[:, 1])
    costs = np.abs(valid_long) # Cost is distance (prefer closest neighbor)

    # We want linear stripes: 1 predecessor and 1 successor max per node.    
    sort_idx = np.argsort(costs)
    sorted_sources = sources[sort_idx]
    sorted_targets = targets[sort_idx]
    
    next_node = np.full(N, -1, dtype=int)
    has_incoming = np.zeros(N, dtype=bool)
    
    # Iterate through sorted edges (shortest/best first)
    for s, t in zip(sorted_sources, sorted_targets):
        if next_node[s] == -1 and not has_incoming[t]:
            next_node[s] = t
            has_incoming[t] = True

    # Start nodes are those that have no incoming edges
    start_nodes = np.where(~has_incoming)[0]
    stripes = []
    
    for start in start_nodes:
        chain = []
        curr = start
        while curr != -1:
            chain.append(curr)
            curr = next_node[curr]
        
        stripes.append(np.array(chain, dtype=int))
        
    return stripes


def _create_stripes_direction_vector(points: np.ndarray, dir_vec: Tuple[float, float], resolution: float):
    """
    Segments points into linear stripes based on a direction vector.
    
    Args:
        points: (N, 2) or (N, 3) array of points.
        dir_vec: (u, v) normalized direction vector of the stripe orientation.
        resolution: The grid resolution. Used to calculate dynamic gap threshold.
    """
    bin_size = resolution * 1.1

    u, v = dir_vec
    sec = points[:, 0]*u + points[:, 1]*v
    main = points[:, 0]*(-v) + points[:, 1]*u
    
    bins = np.floor((main - main.min()) / bin_size).astype(int)
    order = np.lexsort((sec, bins))
    sorted_idx = np.arange(len(points))[order]
    
    # On a grid, the geometric distance between connected neighbors along vector (u, v)
    # is exactly resolution / max(|u|, |v|).
    # We add a tolerance to bridge single missing pixels (holes) but break on larger gaps.
    expected_step = resolution / max(abs(u), abs(v)) if max(abs(u), abs(v)) > 0 else resolution
    gap_threshold = expected_step * 1.5
    
    bin_chg = np.diff(bins[order]) != 0
    dist_chg = np.diff(sec[order]) > gap_threshold
    breaks = np.where(bin_chg | dist_chg)[0] + 1

    stripes = np.split(sorted_idx, breaks)
    
    return [s for s in stripes]


def create_stripes(points: np.ndarray, dir_vec: Tuple[float, float], resolution: float, mode: StripeMode) -> list[np.ndarray]:
    """
    Creates stripes based on the specified mode.
    
    Args:
        points: (N, 2) or (N, 3) array of points.
        dir_vec: (u, v) normalized direction vector of the stripe orientation.
        resolution: The grid resolution. Used to define search radius and lateral tolerance.
    """
    if mode == 'graph':
        return _create_stripes_graph(points, dir_vec, resolution)
    elif mode == 'direction_vector':
        return _create_stripes_direction_vector(points, dir_vec, resolution)
    else:
        raise ValueError(f"Invalid mode '{mode}'. Supported modes: {StripeMode}.")


def calc_givens_angles(n, eta):
    A = np.zeros((2 * n, 2))
    indices = np.arange(1, n + 1)
    A[0::2, 0] = eta * indices; A[1::2, 0] = 1.0; A[0::2, 1] = eta
    B = np.ones((n, 1))
    C_lin = np.zeros_like(A); S_lin = np.zeros_like(A)
    C_const = np.zeros_like(B); S_const = np.zeros_like(B)

    for i in range(1, A.shape[0]):
        limit = min(2, i)
        for j in range(limit):
            if A[i, j] == 0: continue
            rho = np.sign(A[j, j]) * np.sqrt(A[j, j]**2 + A[i, j]**2)
            c = A[j, j] / rho; s = A[i, j] / rho
            C_lin[i, j] = c; S_lin[i, j] = s
            Aj_old = A[j, :].copy(); Ar_old = A[i, :].copy()
            A[j, :] = c * Aj_old + s * Ar_old; A[i, :] = -s * Aj_old + c * Ar_old

    for i in range(1, B.shape[0]):
        rho = np.sign(B[0, 0]) * np.sqrt(B[0, 0]**2 + B[i, 0]**2)
        c = B[0, 0] / rho; s = B[i, 0] / rho
        C_const[i, 0] = c; S_const[i, 0] = s
        B[0, :] = c * B[0, :] + s * B[i, :]
    return C_lin, S_lin, C_const, S_const


def compute_linewise_data_sparse(f, lambdas, taus, rhos, us, as_, bs, mu, nu, nr_dirs, s):
    w_s = np.zeros_like(f); y_s = np.zeros_like(f); z_s = np.zeros_like(f)
    for r in range(s):
        w_s += us[r] + lambdas[r][s] / mu
        y_s += as_[r] + taus[r][s] / nu
        z_s += bs[r] + rhos[r][s] / nu
    for t in range(s + 1, nr_dirs):
        w_s += us[t] - lambdas[s][t] / mu
        y_s += as_[t] - taus[s][t] / nu
        z_s += bs[t] - rhos[s][t] / nu
    denom = 2 + mu * nr_dirs * (nr_dirs - 1)
    return (2 * f + mu * nr_dirs * w_s) / denom, y_s / (nr_dirs - 1), z_s / (nr_dirs - 1)


def get_partitioning_sparse(points_xyz, a_global, b_global, c_global, radius, tol=1e-2, atol_a=0.01, atol_b=0.01, atol_c=0.05):
    """
    Partitioning based on a spatial graph. 
    Uses Delaunay triangulation to robustly connect adjacent scanlines, 
    filtered by 3D radius and vertical jumps to sever cliffs.
    """
    N = len(points_xyz)
    
    # delaunay triangulation to bridge anisotropic gaps (like scanlines)
    try:
        tri = scipy.spatial.Delaunay(points_xyz[:, :2])
        
        edges = set()
        for simplex in tri.simplices:
            edges.add(tuple(sorted((simplex[0], simplex[1]))))
            edges.add(tuple(sorted((simplex[1], simplex[2]))))
            edges.add(tuple(sorted((simplex[2], simplex[0]))))
        
        edges_arr = np.array(list(edges))
        u_idx = edges_arr[:, 0]
        v_idx = edges_arr[:, 1]
        
        # prevents leaping across huge empty 3D voids
        dists_3d = np.linalg.norm(points_xyz[u_idx] - points_xyz[v_idx], axis=1)
        valid_dist_mask = dists_3d <= radius
        u_idx = u_idx[valid_dist_mask]
        v_idx = v_idx[valid_dist_mask]
        
    except Exception as e:
        # fallback to 3D KDTree if Delaunay fails
        tree = scipy.spatial.KDTree(points_xyz) # Now uses full 3D points
        pairs = tree.query_pairs(r=radius, output_type='ndarray')
        if len(pairs) == 0:
            return np.arange(N)
        u_idx = pairs[:, 0]
        v_idx = pairs[:, 1]

    if len(u_idx) == 0:
        return np.arange(N)

    def is_similar(arr, atol):
        val_u = arr[u_idx, 0]
        val_v = arr[v_idx, 0]
        return np.abs(val_u - val_v) <= (atol + tol * (np.abs(val_u) + np.abs(val_v)))

    # use absolute tolerances to allow near-flat/similar scanlines to merge safely
    valid_a = is_similar(a_global, atol=atol_a)
    valid_b = is_similar(b_global, atol=atol_b)
    
    # fix the "lever arm" effect for intercepts (c):
    # Evaluate the plane discontinuity at the local boundary midpoint between the two points 
    # instead of comparing the extrapolated 'c' at the distant global origin.
    mid_x = (points_xyz[u_idx, 0] + points_xyz[v_idx, 0]) / 2.0
    mid_y = (points_xyz[u_idx, 1] + points_xyz[v_idx, 1]) / 2.0
    
    poly_u = a_global[u_idx, 0] * mid_x + b_global[u_idx, 0] * mid_y + c_global[u_idx, 0]
    poly_v = a_global[v_idx, 0] * mid_x + b_global[v_idx, 0] * mid_y + c_global[v_idx, 0]
    
    local_c_diff = np.abs(poly_u - poly_v)
    valid_c = local_c_diff <= (atol_c + tol * (np.abs(poly_u) + np.abs(poly_v)))
    
    is_connected = valid_a & valid_b & valid_c
    
    valid_u = u_idx[is_connected]
    valid_v = v_idx[is_connected]
    
    data = np.ones(len(valid_u), dtype=bool)
    graph = sp.coo_matrix((data, (valid_u, valid_v)), shape=(N, N))
    n_components, labels = csgraph.connected_components(graph, directed=False)
    
    return labels


def palms_point_cloud(points, resolution, gamma=1.0, max_iter=100, nr_directions=8, partitioning_tol=1e-2, partitioning_radius=None, atol_a=0.01, atol_b=0.01, atol_c=None, mode: StripeMode = 'graph', verbose=True, angles=None):
    """
    PALMS for Point Clouds with arbitrary number of directions.
    Increasing nr_directions improves robustness against grid artifacts.

    Use partitioning_tol to control the final partitioning sensitivity. Higher partitioning_tol -> fewer partitions.
    Use mode to switch between 'graph' and 'direction_vector' stripe generation methods. 
    The 'graph' method is more robust to noise and gaps, while the 'direction_vector' method is faster but may produce shorter stripes in noisy data.
    """

    if partitioning_radius is None:
        # default to 1.5x resolution to allow bridging slight diagonal gaps in the grid
        partitioning_radius = resolution * 5.0

    if atol_c is None:
        # tolerance for the intercept to allow merging of near-flat scanlines
        atol_c = resolution * 0.5

    N = len(points)
    nr_channels = 1
    f = points[:, 2:3].astype(np.float64)
    
    # 1. Generate Directions & Stripes
    # Angles from 0 to 180 degrees (0 to pi)
    if angles is None:
        angles = np.linspace(0, np.pi, nr_directions, endpoint=False)
    # Direction vectors: [cos(theta), sin(theta)]
    dirs = [np.array([np.cos(theta), np.sin(theta)]) for theta in angles]
    
    all_stripes = []
    if verbose: print(f"Generating stripes for {nr_directions} directions...")
    
    for d in dirs:
        s = create_stripes(points, d, resolution=resolution, mode=mode)
        all_stripes.append(s)
        
    nr_dirs = len(all_stripes)
    max_len = max([len(s) for dirs in all_stripes for s in dirs] + [100])

    # 2. ADMM Init
    u0 = f.copy(); a0 = np.zeros_like(f); b0 = np.zeros_like(f)
    us = [u0.copy() for _ in range(nr_dirs)]
    as_ = [a0.copy() for _ in range(nr_dirs)]
    bs = [b0.copy() for _ in range(nr_dirs)]
    lambdas = [[np.zeros_like(f) for _ in range(nr_dirs)] for _ in range(nr_dirs)]
    taus    = [[np.zeros_like(f) for _ in range(nr_dirs)] for _ in range(nr_dirs)]
    rhos    = [[np.zeros_like(f) for _ in range(nr_dirs)] for _ in range(nr_dirs)]
    
    mu = 1e-3
    nu = min(450 * gamma * mu, 1.0)
    
    # 3. Optimization Loop
    for it in range(1, max_iter + 1):
        eta = np.sqrt((2 + mu * nr_dirs * (nr_dirs - 1)) / (nu * nr_dirs * (nr_dirs - 1)))
        
        C_lin, S_lin, C_const, S_const = calc_givens_angles(max_len + 10, eta)
        C_lin = np.asfortranarray(C_lin); S_lin = np.asfortranarray(S_lin)
        C_const = np.asfortranarray(C_const); S_const = np.asfortranarray(S_const)
        
        for s in range(nr_dirs):
            gamma_s = (2 * 1.0 * gamma) / ((nr_dirs - 1) * nu)
            
            us_data, as_data, bs_data = compute_linewise_data_sparse(f, lambdas, taus, rhos, us, as_, bs, mu, nu, nr_dirs, s)
            
            # Map Slopes: Global (a,b) -> Local (Parallel, Perp)
            # Parallel (p) = a*cos + b*sin
            # Perp (q)     = -a*sin + b*cos
            cos_t = dirs[s][0]
            sin_t = dirs[s][1]
            
            in_par  =  as_data * cos_t + bs_data * sin_t
            in_perp = -as_data * sin_t + bs_data * cos_t
            
            list_u, list_a, list_b = [], [], []
            current_stripes = all_stripes[s]
            
            for idx in current_stripes:
                d_u = us_data[idx].T.copy(order='F')
                d_par = in_par[idx].T.copy(order='F')
                d_perp = in_perp[idx].T.copy(order='F')
                
                list_u.append((idx.astype(np.uint64), d_u))
                list_a.append((idx.astype(np.uint64), d_par))
                list_b.append((idx.astype(np.uint64), d_perp))
            
            dummy = np.zeros((N,1,1), order='F')
            u_res, p_res, q_res = palms_cpp.sparse_solver(
                N, nr_channels, dummy, dummy, dummy, 
                list_u, list_a, list_b, gamma_s, eta, C_lin, S_lin, C_const, S_const
            )
            
            u_out = np.array(u_res).reshape(N,1)
            p_out = np.array(p_res).reshape(N,1)
            q_out = np.array(q_res).reshape(N,1)
            
            us[s] = u_out
            
            # Rotate Back: Local -> Global
            # a = p*cos - q*sin
            # b = p*sin + q*cos
            as_[s] = p_out * cos_t - q_out * sin_t
            bs[s] = p_out * sin_t + q_out * cos_t

        # Multipliers
        for s in range(nr_dirs):
            for t in range(s + 1, nr_dirs):
                lambdas[s][t] += mu * (us[s] - us[t])
                taus[s][t]    += nu * (as_[s] - as_[t])
                rhos[s][t]    += nu * (bs[s] - bs[t])
        
        if verbose: print(".", end="", flush=True)
        mu *= 1.3; nu *= 1.3

    # 4. Final Aggregation
    u_mean = np.mean(us, axis=0)
    a_mean = np.mean(as_, axis=0)
    b_mean = np.mean(bs, axis=0)
    c_mean = u_mean - a_mean * points[:, 0:1] - b_mean * points[:, 1:2]
    
    if verbose: print("\nGenerating Partition...")
    partition = get_partitioning_sparse(points, a_mean, b_mean, c_mean, radius=partitioning_radius, tol=partitioning_tol, atol_a=atol_a, atol_b=atol_b, atol_c=atol_c)
    
    return u_mean, partition, a_mean, b_mean, c_mean