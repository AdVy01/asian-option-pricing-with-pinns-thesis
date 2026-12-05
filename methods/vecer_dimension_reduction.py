import numpy as np
from scipy.linalg import solve_banded


def vecer_fixed_asian_call(S0, K, T, r, sigma, M, N, theta=0.5):
    """
    Prices a Fixed-Strike Asian Call using the Vecer dimension reduction.
    q(t) = 1 - t/T
    """
    # Setup Grid
    dt = T / N
    z_min, z_max = -1.0, 1.0
    dz = (z_max - z_min) / M
    z = np.linspace(z_min, z_max, M + 1)
    nu = (dz**2) / dt
    
    # Initial Condition: u(T, z) = (z)^+
    u = np.maximum(z, 0)
    
    # Backward Induction
    for j in range(N - 1, -1, -1):
        t_curr = (j + 0.5) * dt
        q_j = 1 - (t_curr / T)
        
        # Grid indices for inner points i = 1 to M-1
        zi = z[1:M]
        
        # Let A = sigma^2 * (q_j - z_i)^2 and B = dz * r * (q_j - z_i)
        A = (sigma**2) * (q_j - zi)**2
        B = dz * r * (q_j - zi)
        
        # LHS (Time j) coefficients
        L_left  = theta * (A - B)
        L_mid   = -2 * (theta * A + nu)
        L_right = theta * (A + B)
        
        # RHS (Time j+1) coefficients
        R_left  = -(1 - theta) * (A - B)
        R_mid   = 2 * ((1 - theta) * A - nu)
        R_right = -(1 - theta) * (A + B)
        
        # Construct RHS vector b
        # rhs_i = R_left*u_{i-1} + R_mid*u_i + R_right*u_{i+1}
        rhs = R_left * u[0:M-1] + R_mid * u[1:M] + R_right * u[2:M+1]
        
        # Boundary Conditions
        # Dirichlet: u[0,j] = 0.
        
        # Linear Extrapolation: u[M,j] = 2*u[M-1,j] - u[M-2,j]
        L_mid[-1]  += 2 * L_right[-1]
        L_left[-1] -= L_right[-1]
        
        # Solve Tridiagonal System
        # Format for solve_banded: [upper, diag, lower]
        ab = np.zeros((3, M - 1))
        ab[0, 1:] = L_right[:-1] # Upper diagonal
        ab[1, :]  = L_mid        # Main diagonal
        ab[2, :-1] = L_left[1:]  # Lower diagonal
        
        u_inner = solve_banded((1, 1), ab, rhs)
        
        # Update u-vector for the next time step (j-1)
        u[1:M] = u_inner
        u[0] = 0 
        u[M] = 2 * u[M-1] - u[M-2]
        
    # Vecer normalization: Price = S0 * u(0, z_0)
    # where z_0 = 1 - (K / S0)
    z_0 = 1 - (K / S0)
    price = S0 * np.interp(z_0, z, u)
    
    return max(price, 0)

def vecer_fixed_asian_call_adaptive(S0, K, T, r, sigma, M, N, theta=0.5, c=5.0):
    """
    Prices a Fixed-Strike Asian Call using the Vecer dimension reduction 
    with an adaptive (non-uniform) grid clustered around z = 0.
    
    Parameters:
    c (float): Grid stretching parameter. Higher 'c' means denser clustering 
               around the kink. (Typical values: 2.0 to 5.0)
    """
    dt = T / N
    z_min, z_max = -1.0, 1.0
    
    # 1. Adaptive Grid Construction (Sinh Transformation)
    # We want to cluster points around z_c = 0 (the kink in the terminal payoff)
    z_c = 0.0
    xi = np.linspace(0, 1, M + 1) # Uniform abstract grid
    
    asinh_max = np.arcsinh(c * (z_max - z_c))
    asinh_min = np.arcsinh(c * (z_min - z_c))
    
    # Transform to non-uniform physical grid
    z = z_c + (1.0 / c) * np.sinh(xi * asinh_max + (1 - xi) * asinh_min)
    
    # 2. Precompute non-uniform grid spacings
    h = np.diff(z)       # h[i] = z[i+1] - z[i]
    hL = h[:-1]          # left spacing for inner nodes
    hR = h[1:]           # right spacing for inner nodes
    
    # 3. Finite difference weights for 1st and 2nd derivatives on a non-uniform grid
    # u_z \approx W1_L * u_{i-1} + W1_M * u_i + W1_R * u_{i+1}
    W1_L = -hR / (hL * (hL + hR))
    W1_M = (hR - hL) / (hL * hR)
    W1_R = hL / (hR * (hL + hR))
    
    # u_{zz} \approx W2_L * u_{i-1} + W2_M * u_i + W2_R * u_{i+1}
    W2_L = 2.0 / (hL * (hL + hR))
    W2_M = -2.0 / (hL * hR)
    W2_R = 2.0 / (hR * (hL + hR))
    
    # Initial Condition: u(T, z) = (z)^+
    u = np.maximum(z, 0)
    
    # Backward Induction
    for j in range(N - 1, -1, -1):
        t_curr = (j + 0.5) * dt
        q_j = 1 - (t_curr / T)
        
        # Inner nodes
        zi = z[1:M]
        
        # PDE Coefficients: u_t + C2 * u_{zz} + C1 * u_z = 0
        C2 = 0.5 * (sigma**2) * (q_j - zi)**2
        C1 = r * (q_j - zi)
        
        # Spatial Operator L(u) = C2 * u_{zz} + C1 * u_z
        Op_L = C2 * W2_L + C1 * W1_L
        Op_M = C2 * W2_M + C1 * W1_M
        Op_R = C2 * W2_R + C1 * W1_R
        
        # LHS (Implicit part applied to u^{new}) -> (I - theta * dt * L)
        L_left  = -theta * dt * Op_L
        L_mid   = 1.0 - theta * dt * Op_M
        L_right = -theta * dt * Op_R
        
        # RHS (Explicit part applied to u^{old}) -> (I + (1 - theta) * dt * L)
        R_left  = (1.0 - theta) * dt * Op_L
        R_mid   = 1.0 + (1.0 - theta) * dt * Op_M
        R_right = (1.0 - theta) * dt * Op_R
        
        # Construct RHS vector
        rhs = R_left * u[0:M-1] + R_mid * u[1:M] + R_right * u[2:M+1]
        
        # Boundary Conditions
        # Dirichlet: u[0, j] = 0 (Left boundary is implicitly 0, nothing to add to RHS)
        
        # Linear Extrapolation for right boundary u[M, j]
        # In a non-uniform grid: u_M = (1 + alpha)*u_{M-1} - alpha*u_{M-2}
        alpha = hR[-1] / hL[-1]
        
        # Substitute the extrapolation directly into the last tridiagonal row
        L_mid[-1]  += (1 + alpha) * L_right[-1]
        L_left[-1] -= alpha * L_right[-1]
        
        # Solve Tridiagonal System
        ab = np.zeros((3, M - 1))
        ab[0, 1:]  = L_right[:-1] # Upper diagonal
        ab[1, :]   = L_mid        # Main diagonal
        ab[2, :-1] = L_left[1:]   # Lower diagonal
        
        u_inner = solve_banded((1, 1), ab, rhs)
        
        # Update u-vector for the next time step
        u[1:M] = u_inner
        u[0] = 0 
        u[M] = (1 + alpha) * u[M-1] - alpha * u[M-2]
        
    z_0 = 1 - (K / S0)
    price = S0 * np.interp(z_0, z, u)
    
    return max(price, 0)


def _exact_upper(t, z, T, r):
    """Exact solution for z >= q(t):  e^{-r tau} (z - q) + (1 - e^{-r tau}) / (r T)."""
    tau = T - t
    q = 1.0 - t / T
    disc = np.exp(-r * tau)
    annuity = tau / T if r == 0 else -np.expm1(-r * tau) / (r * T)
    return disc * (z - q) + annuity


def tavella_randall_grid(M, z_min, z_max, z_c, alpha, z_node=None):
    """Non-uniform grid z_i = z_c + alpha * sinh(y_i), with y_i equally spaced.

    Small alpha clusters the points strongly around z_c; large alpha gives an almost
    uniform grid. If z_node is given, the grid is shifted so that z_node is exactly a
    grid point: the upper end stays at z_max and the lower end moves to z_min or
    slightly below it. The number of intervals is then approximately M.
    """
    y_min = np.arcsinh((z_min - z_c) / alpha)
    y_max = np.arcsinh((z_max - z_c) / alpha)
    if z_node is None:
        y = np.linspace(y_min, y_max, M + 1)
    else:
        y_node = np.arcsinh((z_node - z_c) / alpha)
        m = max(1, round(M * (y_max - y_node) / (y_max - y_min)))   # intervals above z_node
        dy = (y_max - y_node) / m
        n_below = int(np.ceil((y_node - y_min) / dy - 1e-12))            # intervals below z_node
        y = y_node + dy * np.arange(-n_below, m + 1)
    return z_c + alpha * np.sinh(y)


def graded_time_grid(N, T, p):
    """Times t_0 = 0 < ... < t_N = T, with time to maturity tau_i = T (i/N)^p.

    p = 1 gives a uniform grid; p > 1 makes the steps smaller near maturity.
    """
    tau = T * (np.arange(N + 1) / N) ** p
    return T - tau[::-1]


def vecer_fixed_asian_call_tavella_randall(S0, K, T, r, sigma, M, N,
                                           z_min=-1.0, z_max=1.0, z_c=0.0, alpha=None,
                                           p=1.0, rannacher=2, node_at_z_star=True,
                                           theta=0.5, return_grid=False):
    """Fixed-strike Asian call by the Vecer reduction on a non-uniform grid.

    Solves  u_t + r (q - z) u_z + 1/2 sigma^2 (q - z)^2 u_zz = 0,  q(t) = 1 - t/T,
            u(T, z) = z^+,
    with the theta-scheme on a Tavella-Randall grid in z and a graded grid in t, and
    returns V(0) = S0 * u(0, z*),  z* = 1 - K/S0.

    Grid in z (Tavella-Randall):  z_i = z_c + alpha sinh(y_i), y_i equally spaced.
        z_c    clustering centre; 0 is the payoff kink and the at-the-money point
        alpha  clustering strength (small = strong). alpha = 1/c of the function
               vecer_fixed_asian_call_adaptive (c = 5 is alpha = 0.2). Default (None):
               alpha = sigma sqrt(T) / 3, since the region where u bends around the kink
               widens with the volatility.
        node_at_z_star  shift the grid so that z* is a grid point (no interpolation error)
    Grid in t:  time to maturity tau_i = T (i/N)^p (p = 1 uniform, p > 1 finer near T).
    rannacher:  the first `rannacher` steps after maturity are each replaced by two
        fully implicit half-steps, which damps the oscillations Crank-Nicolson produces
        from the kink of the payoff (0 switches this off). Only used when theta < 1.

    Boundary conditions (Dirichlet):
        z = z_min:  u = 0 (approximation)
        z = z_max >= 1:  exact,  u = e^{-r(T-t)} (z_max - q(t)) + (1 - e^{-r(T-t)}) / (rT)

    The coefficients are evaluated at the middle of each time step, which keeps
    Crank-Nicolson second order in time.

    With return_grid=True, returns (price, z, u0) where u0 = u(0, z) on the grid.
    """
    if z_max < 1.0:
        raise ValueError("z_max must be >= 1 for the upper boundary condition to be exact")
    z_star = 1.0 - K / S0
    if z_star >= 1.0:          # K <= 0 is not a valid input; z* >= q(0) = 1 cannot occur for K > 0
        raise ValueError("K must be positive")
    if z_star < z_min:
        raise ValueError(f"z* = {z_star:.3f} lies below z_min = {z_min}; lower z_min")

    if alpha is None:
        alpha = max(sigma * np.sqrt(T) / 3.0, 0.005)
    z = tavella_randall_grid(M, z_min, z_max, z_c, alpha,
                             z_node=z_star if node_at_z_star else None)
    n = len(z) - 1                      # number of intervals actually used

    # Finite-difference weights on the non-uniform grid (inner nodes 1..n-1)
    h = np.diff(z)
    hL, hR = h[:-1], h[1:]
    W1 = (-hR / (hL * (hL + hR)), (hR - hL) / (hL * hR), hL / (hR * (hL + hR)))
    W2 = (2.0 / (hL * (hL + hR)), -2.0 / (hL * hR), 2.0 / (hR * (hL + hR)))
    zi = z[1:n]

    # Time grid, marched backwards from T; Rannacher: split the first steps in two
    t = graded_time_grid(N, T, p)
    steps = []                          # (t_new, t_old, theta) with t_new < t_old
    for k in range(N, 0, -1):
        t_old, t_new = t[k], t[k - 1]
        if theta < 1.0 and (N - k) < rannacher:
            t_mid = 0.5 * (t_old + t_new)
            steps += [(t_mid, t_old, 1.0), (t_new, t_mid, 1.0)]
        else:
            steps.append((t_new, t_old, theta))

    u = np.maximum(z, 0.0)              # terminal condition
    u[-1] = _exact_upper(T, z[-1], T, r)

    for t_new, t_old, th in steps:
        dt = t_old - t_new
        q_mid = 1.0 - 0.5 * (t_new + t_old) / T
        C2 = 0.5 * sigma**2 * (q_mid - zi) ** 2
        C1 = r * (q_mid - zi)
        Op = [C2 * W2[k] + C1 * W1[k] for k in range(3)]       # left, middle, right

        # (I - th dt L) u_new = (I + (1 - th) dt L) u_old
        rhs = ((1 - th) * dt * Op[0] * u[:-2]
               + (1 + (1 - th) * dt * Op[1]) * u[1:-1]
               + (1 - th) * dt * Op[2] * u[2:])

        u_left_new = 0.0
        u_right_new = _exact_upper(t_new, z[-1], T, r)
        rhs[0] += th * dt * Op[0][0] * u_left_new
        rhs[-1] += th * dt * Op[2][-1] * u_right_new

        ab = np.zeros((3, n - 1))
        ab[0, 1:] = -th * dt * Op[2][:-1]        # upper diagonal
        ab[1, :] = 1.0 - th * dt * Op[1]         # main diagonal
        ab[2, :-1] = -th * dt * Op[0][1:]        # lower diagonal
        u[1:-1] = solve_banded((1, 1), ab, rhs)
        u[0], u[-1] = u_left_new, u_right_new

    price = S0 * np.interp(z_star, z, u)
    if return_grid:
        return price, z, u
    return price