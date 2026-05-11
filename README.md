# Bayesian Inference for Diffusion Tensor Imaging

This project studies Bayesian posterior inference for a single-voxel diffusion tensor imaging (DTI) model using the Stanford HARDI diffusion MRI dataset. The goal is to estimate the baseline signal \(S_0\) and diffusion tensor \(D\), quantify uncertainty, and compare several approximate inference strategies under the same probabilistic model.

The work was completed as a final project for Advanced Probabilistic Machine Learning at Uppsala University.

## Highlights

- Built a Bayesian DTI model with Gamma priors for \(S_0\) and tensor eigenvalues, and a uniform prior over tensor orientations.
- Implemented and compared four posterior inference methods:
  - Metropolis-Hastings
  - Importance Sampling
  - Variational Inference
  - Laplace Approximation
- Evaluated posterior estimates for clinically meaningful DTI summaries: baseline signal, mean diffusivity, fractional anisotropy, and principal-direction angle.
- Analyzed uncertainty quality, effective sample size, convergence behavior, and scalability to full-volume diffusion MRI scans.

## Main Results

Metropolis-Hastings and Laplace Approximation produced the most consistent posterior estimates. Importance Sampling recovered similar central estimates but suffered from low effective sample size. Variational Inference was computationally efficient after fitting, but its posterior approximation was poorly aligned with the other methods.

| Method | \(S_0\) Mean | MD Mean | FA Mean | Angle Mean | Key Observation |
| --- | ---: | ---: | ---: | ---: | --- |
| Metropolis-Hastings | 336.5 | 0.0006 | 0.866 | 1.28 | Strong reference posterior, but computationally expensive |
| Importance Sampling | 336.8 | 0.0006 | 0.864 | 1.32 | Similar estimates, but low ESS and unstable uncertainty |
| Variational Inference | 330.6 | 0.0019 | 0.904 | 26.2 | Fast sampling, but inaccurate posterior fit |
| Laplace Approximation | 339.0 | 0.0006 | 0.860 | 1.30 | Efficient and closely matched Metropolis-Hastings |

Posterior visualizations are available in [`Report/images`](Report/images), and the full technical report is available as [`Report/APML_Final_Report.pdf`](Report/APML_Final_Report.pdf).

## Repository Structure

```text
.
|-- src/
|   `-- dmri_project.py          # Bayesian model, inference methods, and plotting
`-- Report/
    |-- APML_Final_Report.pdf    # Final report
    |-- contents/                # LaTeX report sections
    `-- images/                  # Generated posterior plots
```

## Methods Implemented

**Metropolis-Hastings** uses asymmetric Gamma and Wishart proposals to sample from the posterior. It provides the most faithful uncertainty estimate when the chain is well mixed, but scales poorly to full-volume imaging.

**Importance Sampling** uses a Gamma-Wishart proposal centered near the DTI point estimate. It is simple and parallelizable, but the proposal-posterior mismatch leads to weight degeneracy.

**Variational Inference** uses a Gamma-Wishart factorized approximation optimized with a REINFORCE leave-one-out gradient estimator. It is fast at sampling time, but the chosen approximation family was not expressive enough for this posterior.

**Laplace Approximation** optimizes the log-posterior in a reparameterized tensor space and uses a Gaussian approximation around the MAP estimate. It was the best trade-off between accuracy and computational efficiency in this experiment.

## How to Run

Install the required Python packages:

```bash
pip install numpy scipy matplotlib dipy
```

Run the experiment script:

```bash
python src/dmri_project.py
```

The script downloads the Stanford HARDI dataset through DIPY if needed, runs all inference methods, and saves posterior plots.

## Key Takeaway

For this Bayesian DTI task, Laplace Approximation achieved results very close to Metropolis-Hastings while requiring substantially less computation. This makes it a practical candidate for scaling Bayesian uncertainty estimation to larger diffusion MRI datasets.
