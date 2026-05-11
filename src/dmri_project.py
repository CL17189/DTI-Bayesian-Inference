"""
===============================================================================
Bayesian Inference in Diffusion Tensor Imaging - Project Template
===============================================================================

This Python file provides the starter template for the course project in
"Advanced Probabilistic Machine Learning",
Department of Information Technology, Uppsala University.

Authors:
- Jens Sjölund (original author) - jens.sjolund@it.uu.se
- Anton O'Nils (updates & finalization) - anton.o-nils@it.uu.se
- Stina Brunzell (updates & finalization) - stina.brunzell@it.uu.se

------------------------------------------------------------------------------
Purpose
------------------------------------------------------------------------------
The project concerns Bayesian inference in diffusion MRI (dMRI), specifically
the diffusion tensor model (DTI). The goal is to estimate local tissue
properties (baseline signal S0 and diffusion tensor D) from real-world dMRI
measurements, using different Bayesian inference techniques.

Each student/group member will implement one of the following inference methods:
  1. Metropolis-Hastings  
  2. Importance Sampling  
  3. Variational Inference  
  4. Laplace Approximation  

The provided code gives:
  - Utilities for loading and preprocessing the "Stanford HARDI dataset". 
  - Helper functions for matrix operations, parameterizations and gradients.  
  - A skeleton structure for the prior, likelihood, and posterior approx.   
  - Placeholders where each inference method should be implemented.  
  - Plotting routines to visualize posterior summaries.

------------------------------------------------------------------------------
Dataset
------------------------------------------------------------------------------
The code uses the Stanford HARDI diffusion MRI dataset (Rokem et al., 2015),
accessible via DIPY's "get_fnames('stanford_hardi')".

------------------------------------------------------------------------------
Notes
------------------------------------------------------------------------------
- Several classes and methods are left as "NotImplementedError"; students are
  expected to fill these in.  
- Computations are memoized with "disk_memoize" to avoid repeated costly runs.  
- Results for each inference method are automatically plotted and saved.  

=============================================================================
Imports
=============================================================================
Required libraries: numpy, matplotlib, scipy, dipy
Install with: pip install numpy matplotlib scipy dipy
"""

# Standard library: general utilities
import os
import pickle
import hashlib
from functools import wraps
import time

# NumPy and Matplotlib: math and plotting
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# SciPy: probability distributions, math functions, and optimization
# Hint: these tools might be useful later in the project
from scipy.stats import gamma, norm, wishart, multivariate_normal
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp, digamma
from scipy.optimize import minimize

# DIPY: diffusion MRI utilities and models
from dipy.io.image import load_nifti, save_nifti   # for loading / saving imaging datasets
from dipy.io.gradients import read_bvals_bvecs     # for loading / saving our bvals and bvecs
from dipy.core.gradients import gradient_table     # for constructing gradient table from bvals/bvecs
from dipy.data import get_fnames                   # for small datasets that we use in tests and examples
from dipy.segment.mask import median_otsu          # for masking out the background
import dipy.reconst.dti as dti                     # for diffusion tensor model fitting and metrics

"""
=============================================================================
Caching Utility (already implemented)
=============================================================================
Provides disk-based memoization to avoid recomputation.
"""

def disk_memoize(cache_dir="cache"):
    """
    Decorator for caching function outputs on disk.

    This utility is already implemented and should not be modified by students.
    It allows expensive computations to be stored and re-used across runs,
    based on the function arguments. If you call the same function again with
    the same inputs, it returns the cached results instead of recomputing.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Optionally force a fresh computation (ignores cache if True)
            force = kwargs.pop("force_recompute", False)

            # Make sure the cache directory exists
            os.makedirs(cache_dir, exist_ok=True)

            # Build a unique hash key from the function name and arguments
            func_name = func.__name__
            key = (func_name, args, kwargs)
            hash_str = hashlib.md5(pickle.dumps(key)).hexdigest()
            cache_path = os.path.join(cache_dir, f"{func_name}_{hash_str}.pkl")

            # Load the cached result if it exists (and recomputation is not forced)
            if not force and os.path.exists(cache_path):
                with open(cache_path, "rb") as f:
                    return pickle.load(f)

            # Otherwise: compute the result, then cache it to disk
            result = func(*args, **kwargs)
            with open(cache_path, "wb") as f:
                pickle.dump(result, f)

            return result
        
        return wrapper
    return decorator



"""
=============================================================================
Data Loading & Preprocessing (already implemented)
=============================================================================
Loads the Stanford HARDI dataset, applies masking/cropping, and
extracts one voxel with a DTI point estimate for testing.
"""

@disk_memoize()
def get_preprocessed_data():
    """
    Load and preprocess a single voxel of diffusion MRI data.

    What it does:
    - Loads the dataset and gradient information (b-values and b-vectors).
    - Fits a diffusion tensor model (DTI) to one voxel.
    - Extracts a point estimate: baseline signal (S0), eigenvalues, eigenvectors.

    Returns
    -------
    y : ndarray
        Observed diffusion MRI signal vector for a single voxel.
    point_estimate : [S0, evals, evecs]
        Estimated baseline signal, eigenvalues, and eigenvectors.
    gtab : GradientTable
        Gradient table with b-values (diffusion weighting strength)
        and b-vectors (gradient directions).
    """

    # Load the masked data, background mask, and gradient information
    data, mask, gtab = get_data()

    # Initialize a diffusion tensor model (DTI) with S0 estimation enabled
    tenmodel = dti.TensorModel(gtab, return_S0_hat=True)

    # Extract the signal for a single voxel (coordinates chosen for this project)
    y = data[35, 35, 30, :]

    # Fit the DTI model to this voxel's signal
    tenfit = tenmodel.fit(y)
    
    # Extract point estimates: baseline signal, eigenvalues, and eigenvectors
    S0 = tenfit.S0_hat
    evals = tenfit.evals
    evecs = tenfit.evecs
    point_estimate = [S0, evals, evecs]

    # Return the raw voxel signal, point estimate, and gradient table
    return y, point_estimate, gtab


def get_data():
    """
    Load and preprocess the Stanford HARDI diffusion MRI dataset.

    What it does:
    - Downloads the dataset if not already present (via DIPY).
    - Loads the 4D diffusion MRI volume (x, y, z, measurements).
    - Reads b-values (diffusion weighting strength) and b-vectors (gradient directions).
    - Creates a gradient table (gtab) combining this information.
    - Applies a brain mask and cropping to remove background and reduce size.

    Returns
    -------
    maskdata : ndarray
        The masked and cropped diffusion MRI data.
    mask : ndarray (boolean)
        The brain mask used to exclude background voxels.
    gtab : GradientTable
        Gradient information (b-values and b-vectors) for each measurement.
    """

    # Download filenames for the Stanford HARDI dataset if not already cached 
    hardi_fname, hardi_bval_fname, hardi_bvec_fname = get_fnames('stanford_hardi')

    # Load the raw 4D dataset: dimensions are (x, y, z, diffusion measurements)
    data, _ = load_nifti(hardi_fname)

    # Read diffusion weighting information (b-values, b-vectors) and build gradient table
    bvals, bvecs = read_bvals_bvecs(hardi_bval_fname, hardi_bvec_fname)
    gtab = gradient_table(bvals, bvecs)

    # Apply brain masking and cropping to remove background and save compute
    maskdata, mask = median_otsu(
        data, vol_idx=range(10, 50), median_radius=3, numpass=1, autocrop=True, dilate=2
    )

    # Print the final data shape for confirmation
    print('Loaded data with shape: (%d, %d, %d, %d)' % maskdata.shape)

    return maskdata, mask, gtab


"""
=============================================================================
Linear Algebra Helpers (already implemented)
=============================================================================
Functions for reconstructing tensors and switching between
parameterizations. Already implemented.
Hint: you will make use of these helpers later in the project,
the ones involving theta are useful for VI and Laplace.
"""

def compute_D(evals, V):
    """
    Reconstruct the diffusion tensor D from eigenvalues and eigenvectors.

    D = V Λ V.T, where Λ is the diagonal matrix of eigenvalues.

    Parameters
    ----------
    evals : ndarray
        Eigenvalues, shape (3,) or batched.
    V : ndarray
        Eigenvectors, shape (3, 3) or batched.

    Returns
    -------
    D : ndarray
        Diffusion tensor(s), shape (..., 3, 3).
    """

    # Ensure inputs have the correct batch dimensions
    if evals.ndim == 1:
        evals = evals[None, None, :]
    elif evals.ndim == 2:
        evals = evals[:, None, :]
    if V.ndim == 2:
        V = V[None, :, :]

    # Compute D = V Λ V.T as V (V @ Λ).T
    V_scaled = V * evals
    D = np.matmul(V, np.transpose(V_scaled, axes=[0, 2, 1]))

    return D


def theta_from_D(D):
    """
    Convert a diffusion tensor D into an unconstrained parameter vector theta.

    Follows Eq. (18): D = L L.T with L from Cholesky factorization.
    Diagonals are log-transformed, off-diagonals kept raw.

    Parameters
    ----------
    D : ndarray (3, 3)
        Symmetric positive-definite diffusion tensor.

    Returns
    -------
    theta : ndarray (6,)
        Unconstrained parameter vector corresponding to the lower-triangular
        entries of L (log of diagonals, raw off-diagonals).
    """
    
    # Compute Cholesky factor (lower-triangular L) of D
    L = np.linalg.cholesky(D)
    
    # Indices of lower-triangular entries (including diagonal)
    p = D.shape[0]
    tril_indices = np.tril_indices(p)
    theta = []

    # Store log of diagonal entries, raw off-diagonal entries
    for i, j in zip(*tril_indices):
        if i == j:
            theta.append(np.log(L[i, j]))   # Diagonal: log-transform
        else:
            theta.append(L[i, j])           # Off-diagonal: raw value

    return np.array(theta)


def D_from_theta(theta):
    """
    Convert unconstrained parameter vector theta back into diffusion tensor D.

    Follows Eq. (18): D = L L.T with L constructed from theta.
    Diagonal entries of L are exponentiated to ensure positivity,
    off-diagonals are used as raw values.

    Parameters
    ----------
    theta : ndarray (..., 6)
        Unconstrained parameters corresponding to the lower-triangular
        entries of L (log-diagonals, raw off-diagonals).

    Returns
    -------
    D : ndarray (..., 3, 3)
        Symmetric positive-definite diffusion tensor(s).
    """
    
    # Ensure theta is an array and check shape
    theta = np.asarray(theta)
    *batch_shape, _ = theta.shape
    assert theta.shape[-1] == 6, "Last dimension must be 6 for 3x3 lower-triangular matrices."

    # Initialize lower-triangular matrix L
    L = np.zeros((*batch_shape, 3, 3), dtype=theta.dtype)

    # Fill L with exponentiated diagonals and raw off-diagonals
    tril_indices = np.tril_indices(3)
    for k, (i, j) in enumerate(zip(*tril_indices)):
        if i == j:
            L[..., i, j] = np.exp(theta[..., k])   # Diagonal
        else:
            L[..., i, j] = theta[..., k]           # Off-diagonal

    # Reconstruct D = L @ L.T (batch-aware matrix multiplication)
    D = L @ np.swapaxes(L, -1, -2)

    return D.squeeze()


def grad_D_wrt_theta_at_D(D):
    """
    Compute nabla_theta D evaluated at D.

    Uses the parameterization in Eq. (18): D = L L.T where L is built from 
    theta. Returns the gradient tensor with one (3x3) slice per theta component.

    Parameters
    ----------
    D : ndarray (3, 3)
        Symmetric positive-definite diffusion tensor.

    Returns
    -------
    grad_D : ndarray (3, 3, 6)
        Gradient of D w.r.t. theta, one 3x3 matrix per parameter.
    """
    
    # Get Cholesky factor of D and set up indices for lower-triangular entries
    p = D.shape[0]
    L = np.linalg.cholesky(D)
    tril_indices = np.tril_indices(p)
    num_params = len(tril_indices[0])

    # Prepare output container
    grad_D = np.zeros((p, p, num_params))

    # Loop over all parameters in theta
    for k, (m, n) in enumerate(zip(*tril_indices)):

        # Build a basis matrix for the effect of this parameter
        E_mn = np.zeros((p, p))
        if m == n:
            # Diagonal: dL_mm/dtheta = L_mm since L_mm = exp(theta)
            factor = L[m, n]
        else:
            # Off-diagonal: dL_mn/dtheta = 1
            factor = 1.0
        E_mn[m, n] = factor

        # Work out the corresponding change in D
        dD_k = E_mn @ L.T + L @ E_mn.T
        grad_D[:, :, k] = dD_k

    return grad_D


"""
=============================================================================
Bayesian Model Components (need to be implemented)
=============================================================================
Students: implement all parts in this section (priors, likelihoods, etc.)
These are required before any inference method can be attempted.
"""

class frozen_prior:
    # Placeholder for the prior distribution.
    # Hint: you may want to add input parameters to these methods.

    def __init__(self, alpha_S=2, theta_S=500, alpha_lambda=4, theta_lambda=2.5e-4):
        self.alpha_S = alpha_S
        self.theta_S = theta_S
        self.alpha_lambda = alpha_lambda
        self.theta_lambda = theta_lambda
    
    def rvs(self):
        # Sample baseline signal S0
        S0 = gamma(a=self.alpha_S, scale=self.theta_S, size=1).rvs()

        # Sample eigenvalues λ1, λ2, λ3
        lambdas = gamma(a=self.alpha_lambda, scale=self.theta_lambda, size=3).rvs()

        # Sample rotation matrix V ~ Uniform(SO(3))
        rotation_V = Rotation.random().as_matrix()

        return S0, lambdas, rotation_V
    
    def logpdf(self, S0, lambdas):
          # Prior log-density for S0
        logpdf_S0 = gamma(a=self.alpha_S, scale=self.theta_S).logpdf(S0)

        # Prior log-density for λ = (λ1, λ2, λ3)
        logpdf_lambdas = gamma(a=self.alpha_lambda, scale=self.theta_lambda).logpdf(lambdas).sum()

        # # Uniform on SO(3) has constant density, thus we neglect V since it is constant

        return logpdf_S0 + logpdf_lambdas 


class frozen_likelihood:
    # Placeholder for the likelihood (with partial code provided).
    # Hint: you may want to add input parameters to these methods.

    def __init__(self, gtab, y, sigma=29.0):
        self.gtab = gtab   # store gradient table with b-values and b-vectors
        self.sigma2 = sigma**2
        self.y=y


    def logpdf(self, S0, evecs, evals):
        S0 = np.atleast_1d(S0)        # ensure S0 is array-like
        D = compute_D(evals, evecs)   # reconstruct diffusion tensor

        # Build q from diffusion gradients (b-values & b-vectors),
        # corresponds to the experimental setting x in the project instructions
        q = np.sqrt(self.gtab.bvals[:, None]) * self.gtab.bvecs

        # Model signal S given tensor D and baseline S0
        S = S0[:, None] * np.exp( - np.einsum('...j, ijk, ...k->i...', q, D, q))
        
        loglik = norm.logpdf(self.y, loc=S, scale=np.sqrt(self.sigma2)).sum()

        return loglik



"""
=============================================================================
Posterior Approximations (need to be implemented)
=============================================================================
Students: implement these approximations, which are only used in the
corresponding inference methods below:
  - variational_posterior: used only for Variational Inference
  - mvn_reparameterized: used only for Laplace Approximation

They are NOT needed for Metropolis-Hastings or Importance Sampling.
"""

class variational_posterior:
    # Placeholder for variational posterior approximation.
    # Hint: you may want to add input parameters to these methods.
    # The score() method is already implemented and can be used later
    # when implementing inference (with REINFORCE leave-one-out estimator).

    def __init__(self, thetas):
        # Used in SGD updates 
        self.thetas = thetas  

        # Used to match preimplemented methods
        self.shape = np.exp(self.thetas[0]) 
        self.scale = np.exp(self.thetas[1])  
        self.df = np.exp(self.thetas[8]) + 2 
        self.Sigma = D_from_theta(self.thetas[2:8])  

    def update_params(self):
        # Update params used in functions 
        self.shape = np.exp(self.thetas[0]) 
        self.scale = np.exp(self.thetas[1])  
        self.df = np.exp(self.thetas[8]) + 2 
        self.Sigma = D_from_theta(self.thetas[2:8])

    def logpdf(self,S0,D):
        # For issues with functions returning (1,3,3) shape
        D = np.squeeze(D)

        # Sample logpdf for S0 and D
        logpdf_S0 = gamma(a=self.shape, scale=self.scale).logpdf(S0)
        logpdf_D = wishart(df=self.df, scale=self.Sigma).logpdf(D)

        # With log probabilities, return the sum
        log_pdf = logpdf_S0 + logpdf_D 
        return log_pdf
    
    def rvs(self, size = 1):
        # Get S0 samples 
        alpha = self.shape
        beta = self.scale
        S0_samples = gamma(a=alpha, scale=beta).rvs(size=size)

        # Get vector and eigenvalue samples from D
        D = D_from_theta(self.thetas[2:8])
        D_samples = wishart(df = self.df, scale = D).rvs(size=size)
        evals_samples, evecs_samples = np.linalg.eigh(D_samples)

        return S0_samples, evals_samples, evecs_samples

    def score(self, S0, D):
        # Combine score contributions from gamma and Wishart parts
        score_wrt_log_shape, score_wrt_log_scale = self.gamma_score(S0)
        score_wrt_theta, score_wrt_log_df = self.wishart_score(D)
        return np.concatenate([
            score_wrt_log_shape, score_wrt_log_scale, score_wrt_theta, np.atleast_1d(score_wrt_log_df)]
        )

    def gamma_score(self, x):
        # Score function for gamma distribution
        score_wrt_log_shape = (np.log(x / self.scale) - digamma(self.shape)) * self.shape
        score_wrt_log_scale = (x / self.scale**2 - self.shape / self.scale) * self.scale
        return score_wrt_log_shape, score_wrt_log_scale

    def wishart_score(self, D):
        # Score function for Wishart distribution
        W = self.df * D
        Sigma_inv = np.linalg.inv(self.Sigma)
        score_wrt_Sigma = 0.5 * Sigma_inv @ (W - self.df * self.Sigma) @ Sigma_inv
        score_wrt_theta = np.tensordot(
            score_wrt_Sigma, grad_D_wrt_theta_at_D(self.Sigma), axes=([0,1], [0,1])
        )
        p = W.shape[0]
        _, logdet_W = np.linalg.slogdet(W)
        _, logdet_Sigma = np.linalg.slogdet(self.Sigma)
        digamma_sum = np.sum([digamma((self.df + 1 - j) / 2.0) for j in range(1, p+1)])
        score_wrt_log_df = ((self.df - 2) / 2) * (logdet_W - p * np.log(2) - logdet_Sigma - digamma_sum)
        return score_wrt_theta, score_wrt_log_df
    
def theta_to_S0_D(theta):
    """
    theta: length-7 array:
      [t0, t1, t2, t3, t4, t5, t6] mapped as:
        S0 = exp(t0)
        L = [[exp(t1), 0, 0],
             [t2,       exp(t3), 0],
             [t4,       t5,       exp(t6)]]
    Returns S0 (scalar) and D (3x3)
    """
    theta = np.asarray(theta).reshape(-1)
    assert theta.size == 7
    S0=np.exp(theta[0])
    D=D_from_theta(theta[1:])

    return S0, D

def theta_to_S0_eval_evecs(theta):
    
    S0, D = theta_to_S0_D(theta)
    
    # eigen-decomposition of symmetric D
    evals, evecs = np.linalg.eigh(D)

    return S0, evals, evecs


class mvn_reparameterized:
    # Placeholder for multivariate normal approximation.
    # Hint: you may want to add input parameters to these methods.
    
    def __init__(self, mean_theta, cov_theta):
        self.mean = np.asarray(mean_theta).reshape(-1)
        self.cov = np.asarray(cov_theta)
        self.dim = self.mean.size
        assert self.dim == 7, "theta dim must be 7 for this parameterization"
        self.mv = multivariate_normal(mean=self.mean, cov=self.cov)

    def rvs(self, size=1):
        # sample theta
        thetas = self.mv.rvs(size=size)
        if size == 1:
            thetas = thetas.reshape(1, -1)
        S0_list = []
        evals_list = []
        evecs_list = []
        for th in thetas:
            S0, evals, evecs = theta_to_S0_eval_evecs(th)
            S0_list.append(S0)
            evals_list.append(evals)
            evecs_list.append(evecs)
        return np.asarray(S0_list).squeeze(), np.asarray(evals_list), np.asarray(evecs_list)

    def logpdf(self, theta):
        theta = np.asarray(theta).reshape(-1)
        return float(self.mv.logpdf(theta))



def _neg_log_posterior_theta(theta, prior_obj, lik_obj):
    """
    Negative log posterior in theta space 
    Returns scalar: - ( log p(prior) + log p(y|theta)+logJ )
    """
    # map theta -> S0, D -> evals, evecs
    S0, D = theta_to_S0_D(theta)
    evals, evecs = np.linalg.eigh(D)

    # prior logpdf (uses S0 and eigenvalues)
    lp = prior_obj.logpdf(S0, evals)
    # likelihood logpdf
    ll = lik_obj.logpdf(S0, evecs, evals)
    lj=np.log(8) + theta[0] + 4*theta[1] + 3*theta[3] + 2*theta[6]
    # negative log posterior
    return - (lp + ll+lj)


def _numeric_hessian(f, x, eps=1e-5):
    """
    Central-difference Hessian approximation.
    f: function R^n -> R
    x: point (n,)
    returns Hessian (n,n)
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    n = x.size
    H = np.zeros((n, n), dtype=float)
    # precompute corner points to reduce re-evals? simple double loop
    for i in range(n):
        ei = np.zeros(n); ei[i] = 1.0
        for j in range(i, n):
            ej = np.zeros(n); ej[j] = 1.0
            f_pp = f(x + eps*ei + eps*ej)
            f_pm = f(x + eps*ei - eps*ej)
            f_mp = f(x - eps*ei + eps*ej)
            f_mm = f(x - eps*ei - eps*ej)
            H_ij = (f_pp - f_pm - f_mp + f_mm) / (4 * eps * eps)
            H[i, j] = H_ij
            H[j, i] = H_ij
    return H
"""
=============================================================================
Inference Methods (need to be implemented)
=============================================================================
Students: implement one method each (MH, IS, VI, or Laplace).
Uses memoization to speed up repeated runs.
"""

@disk_memoize()
def metropolis_hastings(all_current, n_samples=1000, gamma_param=0.05, nu_param=500, plot_traces=False, verbose=False):
    """
    -------------------------------------------------------------
    Metropolis-Hastings algorithm to sample z = {S0, lambda, V}
    -------------------------------------------------------------
    Parameters:
        all_current:    list
            Has to contain [y, point_estimate, gtab, D_current]
        n_samples :     int
            Number of posterior samples to draw
        gamma_param :   float
            Tuning parameter for the gamma proposal
        nu_param :      float
            Tuning parameter for the Wishart proposal
        plot_traces:     bool
            When True, generates a traceplot of S_0 and eigenvalues.
        verbose:        bool
            When True, print tuning updates and when tuning is finished. 
        
    Proposal distributions: 
        q(z'|z) = q(S0'|S0) * q(D' D)
        q(S0'|S0) = Gamma(shape=gamma^{-2}, scale=S0 * gamma^2)
        q(D' D) = Wishart(df=D, scale=nu)

    Returns:
        S0_samples :    ndarray (n_samples,) 
            Posterior samples of baseline
        evals_samples : ndarray (n_samples, 3)
            Posterior samples of eigenvalues
        evecs_samples : ndarray (n_samples, 3, 3)
            Posterior samples of eigenvectors
        
    """
    # 1) INITIALIZATION: Prior, likelihood and parameters

    y, point_estimate, gtab, D_current = all_current
    S0_current, evals_current, evecs_current = point_estimate # z_current

    prior = frozen_prior()
    likelihood = frozen_likelihood(gtab, y)

    # 1.1) Setting bounds for hyperparameter tuning
    target_low, target_high = 0.45, 0.55
    min_tuning = 500
    gamma_min, gamma_max = 1e-5, 1.0
    nu_min, nu_max = 3, 2000
    burnin_index= None
    last_param_tuned = None

    # 1.2) Storing samples and parameters 
    param_history = {"S0": [], "evals": [], "evecs": [], "acc_count": [], "gamma": [], "nu": [], "acc_rate": []}

    # 2) ITERATING FOR n_samples STEPS
    for n in range(n_samples):
        
        # 2.1) GENERATE PROPOSAL SAMPLE: z' = 
        S0_proposed = gamma(a=gamma_param**(-2), scale=S0_current*(gamma_param**2)).rvs()
        D_proposed = wishart(df=nu_param, scale=D_current/nu_param).rvs() # Dividing by nu_param to have mean D instead of nu*D
        
        # 2.2) Extract eigenvalues / eigenvectors
        evals_proposed, evecs_proposed = np.linalg.eigh(D_proposed)

        # 2.3) COMPUTE log(PRIOR), log(LIKELIHOOD) & log(POSTERIOR)
        prior_current = prior.logpdf(S0=S0_current, lambdas= evals_current)
        prior_proposed = prior.logpdf(S0=S0_proposed, lambdas=evals_proposed)

        likelihood_current = likelihood.logpdf(S0=S0_current, evecs=evecs_current, evals=evals_current)
        likelihood_proposed = likelihood.logpdf(S0=S0_proposed, evecs=evecs_proposed, evals=evals_proposed)

        # Log posterior: log q(z'|z) = log q(S0'|S0) + log q(D'|D)
        posterior_current = prior_current + likelihood_current
        posterior_proposed = prior_proposed + likelihood_proposed

        # 2.3) PROPOSAL DENSITIES: q_forward = q(z'|z) and q_backward = q(z|z')
        q_forward = gamma(a=gamma_param**(-2), scale=S0_current*(gamma_param**2)).logpdf(S0_proposed) + wishart(df=nu_param, scale=D_current/nu_param).logpdf(D_proposed)
        q_backward = gamma(a=gamma_param**(-2), scale=S0_proposed*(gamma_param**2)).logpdf(S0_current) + wishart(df=nu_param, scale=D_proposed/nu_param).logpdf(D_current)

        # 2.4) COMPUTE ACCEPTANCE THRESHOLD
        log_r = (posterior_proposed - posterior_current) + (q_backward - q_forward)

        # 2.5) ACCEPT PROPOSAL WITH PROBABILITY α = min(1, e^{log_r})
        if (np.log(np.random.rand())) < log_r:
            S0_current, evals_current, evecs_current, D_current =  S0_proposed, evals_proposed, evecs_proposed, D_proposed
            acc = 1
        else:
            acc = 0

        param_history["S0"].append(float(S0_current))
        param_history["evals"].append(np.array(evals_current, dtype=float))
        param_history["evecs"].append(np.array(evecs_current, dtype=float))
        param_history["acc_count"].append(acc)

        # 2.6) PARAMETER TUNING (loops until acc-rate is ~50%)
        if burnin_index is None and n >= min_tuning and (n+1) % 100 == 0: # Check acceptance rate every 100th iteration
            acc_rate = np.mean(param_history["acc_count"][-100:])
            param_history["acc_rate"].append(acc_rate)
            
            # 2.6.1) Adapt hyperparameters
            if acc_rate < 0.4:
                if last_param_tuned != 'gamma':
                    gamma_param = max(gamma_min, gamma_param*0.8)
                    last_param_tuned = 'gamma'
                elif last_param_tuned != 'nu':
                    nu_param = max(nu_min, nu_param *1.2)
                    last_param_tuned = 'nu'

            elif acc_rate > 0.6:
                if last_param_tuned != 'gamma':
                    gamma_param = min(gamma_max, gamma_param*1.2)
                    last_param_tuned = 'gamma'
                elif last_param_tuned != 'nu':
                    nu_param = max(3, nu_param *0.8)
                    last_param_tuned = 'nu'

            if verbose:
                print(f"[tuning] iter={n+1}, recent_acc={acc_rate:.3f}, gamma={gamma_param:.4f}, nu={nu_param:.1f}")
            
            # 2.6.2) If stable, stop adapting hyperparameters and continue with sampling
            if (n+1) > min_tuning and target_low <= acc_rate <= target_high:
                burnin_index = n+1
                print(f"\nFinished tuning! iter={burnin_index}, acc_rate={acc_rate:.2f}, gamma={gamma_param:.3f}, nu={nu_param:.1f}")
        
    # 3) PLOTTING RESULTS (if plot_traces==True)
    if plot_traces==True:
        evals_array = np.array(param_history["evals"]) # shape (n_samples, 3)
        
        fig, ax = plt.subplots(1, 2, figsize=(10,6))
        fig.suptitle("Metropolis-Hastings")

        # 2.1) Traceplot of baseline signal, S_0
        ax[0].plot(param_history["S0"], label="S0_samples")
        if burnin_index:
            ax[0].axvspan(0, burnin_index, color="gray", alpha=0.2,
                          label="burn-in")
        ax[0].set_ylabel("$S_0$")
        ax[0].set_title("Trace plot of baseline signal, $S_0$")
        ax[0].legend()

        # 2.2) Traceplot of eigenvalues
        ax[1].plot(evals_array[:, 0], label="$\lambda_1$")
        ax[1].plot(evals_array[:, 1], label="$\lambda_2$")
        ax[1].plot(evals_array[:, 2], label="$\lambda_3$")
        if burnin_index:
            ax[1].axvspan(0, burnin_index, color="gray", alpha=0.2,
                          label="burn-in")
        ax[1].set_ylabel("$\lambda_i$")
        ax[1].legend()
        ax[1].set_title("Trace plot of eigenvalues, $\lambda_i$")
        
        plt.tight_layout()
        plt.savefig("traceplot_mh.png", dpi=300, bbox_inches='tight')
        plt.show()

    # 4) Return the full sample trajectorires including the burnin_index
    return (np.array(param_history["S0"]), 
            np.array(param_history["evals"]), 
            np.array(param_history["evecs"]), burnin_index)

@disk_memoize()
def importance_sampling(n_samples, gamma_param, nu_param, prior, likelihood, D_init):
    """
    Estimates the posterior of the baseline signal s0 and diffsion tensor D using 
    Importance Sampling.

    The proposal distribution: 
        q(z) = q(S0) * q(D)
    where q(S0) is Gamma dist and q(D) is Wishart.  

    Input:
        n_samples: int
          Number of samples that should be generted for q(s0) and q(D)
        gamma_param: tuple (shape, scale)]
          Parameters for the gamma distribution q(s0)
        nu_param: float
          Parameter for the Wishart distribution q(D)
        Prior: frozen_prior
          Prior distribution object
        likelihood: frozen_likelihood
          Likelihood distribution object
        D_init: ndarray, shape (3x3)
          The initial D matrix, used to center the wishart scale matrix

    Output - A dictionary with: 
        s0_samples: An ndarray (n_samples,)
          Samples of S0 from proposal
        evals_samples: An ndarray (n_samples, 3) 
          Eigenvalues of D for each sample
        evecs_samples: An ndarray (n_samples, 3, 3)
          Eigenvectors of D for each sample
        weights: ndarray (n_samples, )
            Normalized importance weights
        ESS: float
          Effectve sample size of the weighted samples. 
        """
    # Proposal distribuion
    q_S = gamma(a=gamma_param[0], scale=gamma_param[1])

    scale_matrix = D_init/float(nu_param) # Center the Wishart at the point estimate
    q_D = wishart(df=nu_param, scale=scale_matrix)  

    # Sample the distributions 
    s0_samples = q_S.rvs(size=n_samples)
    D_samples = np.array([q_D.rvs() for _ in range(n_samples)]) 

    # Log proposal density, log q(z)
    log_q_S = q_S.logpdf(s0_samples)
    log_q_D = np.array([q_D.logpdf(D) for D in D_samples])
    log_q = log_q_S + log_q_D

    # Compute the eigenvalues and eigenvectors samples from the D-matrix
    evals_samples, evecs_samples = map(np.array, zip(*(np.linalg.eigh(D) for D in D_samples)))

    # Compute the likelihood and prior with the computed samples
    log_prior = np.array([prior.logpdf(s0, evals) for s0, evals in zip(s0_samples, evals_samples)])
    log_likelihood = np.array([likelihood.logpdf(s0, evecs, evals) for s0, evecs, evals in zip(s0_samples, evecs_samples, evals_samples)])
    
    #Compute the log weights 
    log_w = log_prior + log_likelihood - log_q

    # Normalize
    log_w -= logsumexp(log_w)
    w = np.exp(log_w)
    
    # Effective sample size 
    ESS = 1 / np.sum(w**2)

    results = {'s0_samples': s0_samples,
               'evals_samples': evals_samples,
               'evecs_samples': evecs_samples, 
               'weights': w, 
               'ESS': ESS}
    
    return results

@disk_memoize()
def variational_inference(max_iters, K, learning_rate, gtab, y, D_init, S0_init, verbose = False):
    # Students: implement Variational Inference here.
    # Before starting, make sure the prior, likelihood and variational_posterior are implemented.
    # Note: you may change, add, or remove input parameters depending on your design
    # (e.g. pass initialization values like those prepared in main()).

    #NOTE OF REFERENCE: I had issues with initilizing my parameters previously. Upon doing the review of another group, I noted that they in their VI implementation took especial care
    # in reagrds to the initialization, which I myself did much more offhandidly. While the I've written the initilization below myself, I've taken insperation from that implementaion. 
    # The addition greatly improved the stability of the S0 sampling result.    

    # The mean relates to the shape and scale  https://en.wikipedia.org/wiki/Gamma_distribution
    avg = S0_init 

    # Set variance based on observing the spread in the results of the other implementations (std approx. 10)  
    var = 100

    # According to wikipedia page cited above
    shape =  (var / avg**2)**-1
    scale = var / avg

    # Initialize thetas 
    thetas = np.zeros(9)
    thetas[0] = np.log(shape)     
    thetas[1] = np.log(scale)

    # Use D_init to get starting values 
    thetas[2:8] = theta_from_D(D_init) 

    # Then the degrees of freedom is at least 3 at the start  
    thetas[8] = np.log(1)           

    # Initilize Adam optimizer (Suggested at help desk session). Using the wikipedia suggested params
    m = np.zeros(9)
    m_temp = np.zeros(9)
    v = np.zeros(9)
    v_temp = np.zeros(9)
    epsilon = 10**-8
    b_1 = 0.9
    b_2 = 0.999

    # Initialize distributions
    vi = variational_posterior(thetas=thetas)
    prior = frozen_prior()
    likelihood = frozen_likelihood(gtab,y)
    
    for iter in range(max_iters):
        print(f"VI iteration {iter}/{max_iters}, thetas: {vi.thetas}") if verbose else None
        
        # Collect samples for REINFORCE
        k_S0_samples = []
        k_D_samples = []
        k_f_vals = []

        # Make K samples for f
        for k in range(K):
            # !!! SAMPLING OF THE POSTERIOR IS DONE HERE !!! - Regards to feedback
            S0, evals, evecs = vi.rvs()
            k_S0_samples.append(S0)
            D_samples = compute_D(evals, evecs)
            k_D_samples.append(D_samples)
            log_p = prior.logpdf(S0, evals) + likelihood.logpdf(S0, evecs, evals)
            log_q = vi.logpdf(S0, D_samples)
            f = log_p - log_q
            k_f_vals.append(f)

        grad_sum = 0
        for k in range(K):
            S0_k = k_S0_samples[k]
            D_k  = np.squeeze(k_D_samples[k])
            score = vi.score(S0_k, D_k)
            # Removing k_f_vals[k] is equivalent to leave-one-out
            grad_sum += 1/K*(k_f_vals[k] - 1/(K-1)*(np.sum(k_f_vals) - k_f_vals[k]))*score
        
        # Adams decent
        m = b_1*m + (1 - b_1)*grad_sum
        m_temp = m/(1 - b_1)
        v = b_2*v + (1 - b_2)*grad_sum**2
        v_temp = v/(1 - b_2)

        vi.thetas = vi.thetas - learning_rate*m_temp/(np.sqrt(v_temp) + epsilon)
        vi.update_params()
    return vi

@disk_memoize()
def laplace_approximation(y,gtab,S0_init, evals_init, evecs_init, force_recompute=False):
    """
    Run Laplace approximation in theta-space.
    Returns an mvn_reparameterized object (approx posterior in theta-space).
    """

    # Build prior and likelihood objects
    prior_obj = frozen_prior()
    lik_obj = frozen_likelihood(gtab, y)

    # initialize theta from point estimates:
    # we need an initial theta of length 7: [log S0, log L11, L21, log L22, L31, L32, log L33]
    # derive L via cholesky of D_init
    D_init = compute_D(evals_init, evecs_init).squeeze()
    L_init = np.linalg.cholesky(D_init)
    theta_init = np.zeros(7)
    # map to our theta ordering:
    theta_init[0] = np.log(S0_init)        # t0
    theta_init[1] = np.log(L_init[0, 0])   # t1
    theta_init[2] = L_init[1, 0]           # t2
    theta_init[3] = np.log(L_init[1, 1])   # t3
    theta_init[4] = L_init[2, 0]           # t4
    theta_init[5] = L_init[2, 1]           # t5
    theta_init[6] = np.log(L_init[2, 2])   # t6


    # minimize negative log posterior
    res = minimize(
        fun=lambda th: _neg_log_posterior_theta(th, prior_obj, lik_obj),
        x0=theta_init,
        method='L-BFGS-B',
        options={'maxiter': 1000, 'disp': False}
    )
    theta_hat = res.x

    # numerical Hessian at theta_hat

    H = _numeric_hessian(lambda th: _neg_log_posterior_theta(th, prior_obj, lik_obj), theta_hat, eps=1e-5)

    # regularize Hessian to ensure positive-definite invertible
    reg = 1e-6 * np.eye(H.shape[0])
    try:
        Sigma = np.linalg.inv(H + reg)
    except np.linalg.LinAlgError:
        # fallback: use pseudo-inverse
        Sigma = np.linalg.pinv(H + reg)


    posterior = mvn_reparameterized(mean_theta=theta_hat, cov_theta=Sigma)
    return posterior



"""
=============================================================================
Visualization & Experiment Runner
=============================================================================
Plotting function and the main() script to run experiments.
"""

def main():
    print("\nRunning Main\n")
    # Initialize with preprocessed data and DTI point estimate
    # (these values can be used as starting points for inference methods)
    y, point_estimate, gtab = get_preprocessed_data(force_recompute=False)
    S0_init, evals_init, evecs_init = point_estimate

    D_init = compute_D(evals_init, evecs_init).squeeze()
    prior = frozen_prior()
    likelihood = frozen_likelihood(gtab, y)

    # Find principal eigenvector from DTI estimate (for plotting)
    evec_principal = evecs_init[:, 0]

    # Set random seed and number of posterior samples
    np.random.seed(0)
    n_samples = 10000
    shape = 1/0.01**2

    # Run Metropolis–Hastings and plot results
    print("Running Metropolis–Hastings")
    start_time = time.time()
    S0_mh, evals_mh, evecs_mh, burnin_index = metropolis_hastings(all_current=[y, point_estimate, gtab, D_init], n_samples=n_samples, plot_traces=False, verbose=True, force_recompute=False)
    end_time = time.time()
    plot_results(S0_mh[burnin_index:], evals_mh[burnin_index:], evecs_mh[burnin_index:, :, :], evec_principal, method="mh")
    print(f"Finnished Metropolis–Hastings. It took {np.round(end_time - start_time,2)} seconds.\n")
    
    

    # Run Importance Sampling and plot results
    print("Running Importance Sampling")
    start_time = time.time()
    cv_list = [0.03]
    nu_list = [90]
    tuning_result = []
    i = 1
    for cv in cv_list:
        for nu in nu_list:
            shape = 1/cv**2
            scale = S0_init/shape
            result = importance_sampling(n_samples=n_samples, gamma_param=(shape,scale), nu_param=nu, prior=prior, likelihood=likelihood, D_init=D_init,force_recompute=False)
            tuning_result.append({'cv': cv, 
                                  'nu': nu, 
                                  'ESS': result['ESS'], 
                                  'S0': result['s0_samples'], 
                                  'evals': result['evals_samples'], 
                                  'evecs': result['evecs_samples'], 
                                   'w': result['weights']})
            print(f'{i/24*100:.0f}%')
            i += 1

    best = max(tuning_result, key=lambda d: d['ESS'])
    print(f"Highest ESS = {best['ESS']} with hyperparameters cv = {best['cv']} and nu = {best['nu']}.")
    s0_is, evals_is, evecs_is, w_is = best['S0'], best['evals'], best['evecs'], best['w']
    end_time = time.time()
    plot_results(s0_is, evals_is, evecs_is, evec_principal, weights=w_is, method="is")
    print(f"Finnished Importance Sampling. It took {np.round(end_time - start_time,2)} seconds.\n")
    
    """
    S0_mean = np.mean(w_is*s0_is)
    print(S0_mean)
    md_samples = dti.mean_diffusivity(evals_is)
    fa_samples = dti.fractional_anisotropy(evals_is)
    md_mean = np.sum(w_is * md_samples)
    fa_mean = np.sum(w_is * fa_samples)
    v_ref = evecs_init[:, 0]  
    v_samples = evecs_is[:, :, 2]  
    angles = np.arccos(np.abs(np.einsum('ij,j->i', v_samples, v_ref))) # radians
    angles_degrees = np.degrees(angles)
    angles_mean = np.sum(w_is * angles_degrees)
    print(f'MD mean: {md_mean}')
    print(f'FA mean: {fa_mean}')
    print(f'Actual angle mean: {angles_mean}')
    """

    # Run Variational Inference and plot results
    print("Running Variational Inference")
    start_time = time.time()
    posterior_vi = variational_inference(max_iters=1000, K=100, learning_rate=0.00001, gtab=gtab, y=y,D_init=D_init, S0_init=S0_init, verbose = True, force_recompute=False)
    end_time = time.time()
    print(f"Finished fitting the Variational Inference. It took {np.round(end_time - start_time,2)} seconds.")
    start_time = time.time()
    S0_vi, evals_vi, evecs_vi = posterior_vi.rvs(size=n_samples)
    end_time = time.time()
    plot_results(S0_vi, evals_vi, evecs_vi, evec_principal, method="vi")
    print(f"Finished sampling the Variational Inference. It took {np.round(end_time - start_time,2)} seconds.\n")
    
    # Run Laplace Approximation and plot results
    print("Running Laplace Approximation")
    start_time = time.time()
    posterior_laplace = laplace_approximation(y,gtab,S0_init, evals_init, evecs_init, force_recompute=False)
    S0_laplace, evals_laplace, evecs_laplace = posterior_laplace.rvs(size=n_samples)
    end_time = time.time()
    print(f"Finnished Laplace Approximation. It took {np.round(end_time - start_time,2)} seconds.")
    plot_results(S0_laplace, evals_laplace, evecs_laplace, evec_principal, method="laplace")
    
    print("Done.")

def plot_results(S0, evals, evecs, evec_ref, weights=None, method=""):
    """
    Plot posterior results as histograms and save to file.

    Creates histograms of baseline signal (S0), mean diffusivity (MD),
    fractional anisotropy (FA), and the angle between estimated and
    reference eigenvectors.

    Parameters
    ----------
    S0 : ndarray
        Sampled baseline signals.
    evals : ndarray
        Sampled eigenvalues of the diffusion tensor.
    evecs : ndarray
        Sampled eigenvectors of the diffusion tensor.
    evec_ref : ndarray
        Reference principal eigenvector (from point estimate).
    weights : ndarray, optional
        Importance weights for samples. Uniform if None.
    method : str
        Name of inference method (used in output filename).
    """
    matplotlib.rcParams.update({'font.size': 26})

    # For titles 
    titles = {"laplace": "Laplace Approximation",
              "mh": "The Metropolis-Hastings Algorithm",
               "vi": "Variational Inference", 
               "is": "Importance Sampling"}
    
    # VI is divergent, set specific x-axis ranges for VI plots
    if method == "vi":
        xlims = {"S0": [300, 380], 
                 "MD": [0,0.01],
                 "FA": [0.5,1],
                 "Angle": [0,90]
        }
    else:
        xlims = {"S0": [300, 380], 
                 "MD": [0.0005, 0.0007],
                 "FA": [0.75,0.95],
                 "Angle": [0,5]
        }
    
    # Use uniform weights if none provided
    if weights is None:
        weights = np.ones_like(S0)
        weights /= np.sum(weights)

    # Choose number of bins based on sample size
    n_bins = np.floor(np.sqrt(len(weights))).astype(int)

    # Squeeze arrays for plotting
    weights = weights.squeeze()
    S0 = S0.squeeze()
    md = dti.mean_diffusivity(evals).squeeze()
    fa = dti.fractional_anisotropy(evals).squeeze()

    # Compute acute angle between estimated and reference eigenvectors
    angle = 360/(2*np.pi) * np.arccos(np.abs(np.dot(evecs[:, :, 2], evec_ref)))
    
    # Create 2x2 grid of histograms
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharey=False)

    axes[0, 0].hist(S0, bins=n_bins, density=True, weights=weights, 
                    alpha=0.7, color='red', edgecolor='black')
    axes[0, 0].set_xlabel("S0")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].set_xlim(xlims["S0"])

    axes[0, 1].hist(md, bins=n_bins, density=True, weights=weights, 
                    alpha=0.7, color='green', edgecolor='black')
    axes[0, 1].set_xlabel("Mean diffusivity")
    axes[0, 1].ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    axes[0, 1].ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    axes[0, 1].xaxis.offsetText.set_position((1, 0))
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].set_xlim(xlims["MD"])

    axes[1, 0].hist(fa, bins=n_bins, density=True, weights=weights,
                     alpha=0.7, color='blue', edgecolor='black')
    axes[1, 0].set_xlabel("Fractional anisotropy")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].set_xlim(xlims["FA"])

    axes[1, 1].hist(angle, bins=n_bins, density=True, weights=weights, 
                    alpha=0.7, color='magenta', edgecolor='black')
    axes[1, 1].set_xlabel("Acute angle")
    axes[1, 1].set_ylabel("Density")
    axes[1, 1].set_xlim(xlims["Angle"])

    fig.suptitle(f'{titles[method]}', fontsize=36, y=0.93)

    # Adjust layout and save figure with method name
    plt.tight_layout()
    plt.savefig("results_{}.png".format(method), dpi=300, bbox_inches='tight')
    #calculate and print posterior summaries
    def summarize_posterior(values, weights):
        mean = np.average(values, weights=weights)
        var = np.average((values - mean)**2, weights=weights)
        sorted_vals = np.sort(values)
        cdf = np.cumsum(weights[np.argsort(values)])
        ci_lower = np.interp(0.025, cdf, sorted_vals)
        ci_upper = np.interp(0.975, cdf, sorted_vals)
        return mean, var, (ci_lower, ci_upper)
    for name, vals in zip(["S0", "MD", "FA", "Angle"], [S0, md, fa, angle]):
        mean, var, (low, high) = summarize_posterior(vals, weights)
        print(f"{name}: mean={mean:.4f}, var={var:.4f}, 95% CI=({low:.4f}, {high:.4f})")
    
if __name__ == "__main__":
    main()