import numpy as np
from scipy.stats import norm

# We model the data generating process here.

# We use two covariates. 

# For the outcome equation (Y), use beta_0, beta_1, beta_2.
# We choose these numbers based off of Hsu et al. (2020), Scenario IV, Table 4.
BETA = np.array([0.5, 2.0, 2.0])

# For the selection equation (X), use alpha_0, alpha_1, alpha_2. 
# We base these numbers off of Hsu et al. (2020), Scenario IV.
# This would generate a missingness rate of about 39%.
ALPHA = np.array([0.3, 0.5, -0.5])

# We set the sigma_y as well, we choose this from Hsu et al. (2020), Scenario IV.
SIGMA_Y = 1.0

def simulate_heckman(
        n, 
        rho, 
        seed, 
        beta=BETA, 
        alpha=ALPHA, 
        sigma_y=SIGMA_Y
        ):
    """
    This codes the data generating process.
    Return: dictionary with 
        {"y": y, "Z": Z, "s": s, "mu_y": mu_y, "mu_x": mu_x}
    """
    # Random number generator that uses a seed for reproducibility. 
    # Every run will have the same random numbers generated and therefore same results. 
    rng = np.random.default_rng(seed)

    # We use the idea from Hsu et al. (2020) to include 2 covariates.
    # They are generated from a bernoulli (0.5) and a uniform (0, 1) distribution.
    z1 = rng.binomial(n=1, p=0.5, size=n)
    z2 = rng.uniform(0.0, 1.0, size=n)

    Z = np.column_stack([z1, z2]) # This is a n x 2 matrix. Every column is a covariate. 

    # The means according to the selection model.
    mu_y = beta[0] + beta[1] * z1 + beta[2] * z2
    mu_x = alpha[0] + alpha[1] * z1 + alpha[2] * z2

    # Write the bivariate normal distribution of errors. The sigma_x is 1. 
    # Covariance matrix is 2x2. 
    cov = [[sigma_y**2, rho * sigma_y],
        [rho * sigma_y, 1.0]]
    # Epsilon is a matrix of nx2. The first column is eps_y, the second column is eps_x.
    epsilon = rng.multivariate_normal(mean=[0, 0], cov=cov, size=n)
    eps_y = epsilon[:, 0] # Takes the first column
    eps_x = epsilon[:, 1] # Takes the second column

    # These are the outcome and selection equation.
    y = mu_y + eps_y
    x = mu_x + eps_x

    # Create an indicator variable that is 1 if y is observed and 0 if y is missing.
    s = (x > 0).astype(int)       

    # Creates a dictionary with all the variables 
    return {"y": y, "Z": Z, "s": s, "mu_y": mu_y, "mu_x": mu_x}

    # All of these have shape of nx1, except for Z which is nx2.
    # So each person (observation) has their own variables. 

def cond_mean_observed(mu_y, mu_x, rho, sigma_y=SIGMA_Y):
    """
    Code the observed conditional mean as in Proposition 3.1
    """
    return mu_y + rho * sigma_y * norm.pdf(mu_x) / norm.cdf(mu_x)

def cond_mean_missing(mu_y, mu_x, rho, sigma_y=SIGMA_Y):
    """
    Code the missing conditional mean as in Proposition 3.1
    """
    return mu_y - rho * sigma_y * norm.pdf(mu_x) / norm.cdf(-mu_x)

def zeta(y, mu_y, mu_x, rho, sigma_y=SIGMA_Y):
    """
    Code the Zeta like in Lemma 3.1 
    """
    return (mu_x + rho * (y - mu_y) / sigma_y) / np.sqrt(1 - rho**2)

def weights(y, mu_y, mu_x, rho, sigma_y=SIGMA_Y):
    """
    Code the weights like in Lemma 3.1
    """
    z = zeta(y, mu_y, mu_x, rho, sigma_y)
    w = norm.cdf(-z) / norm.cdf(z)
    return w

def hide_rows(w, n_rows_hide, rng):
    """
    Returns the subset of rows to hide. pi is calculated according to equation 3.3.
    """
    pi = w / w.sum()
    n_obs=len(w)
    return rng.choice(n_obs, size=n_rows_hide, replace=True, p=pi)

# RUNNING
n=4
rho=0.5
seed=33

dict_dgp=simulate_heckman(n, rho, seed)
cond_mean_observed(dict_dgp["mu_y"], dict_dgp["mu_x"], rho)
cond_mean_missing(dict_dgp["mu_y"], dict_dgp["mu_x"], rho)