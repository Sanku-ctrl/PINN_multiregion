# Project Progress: PINN for 2D Multi-Region Diffusion

**Objective:** Replicate the FEM-based simulation of Gold Nanoparticles (GNPs) diffusing from a central tumor region into healthy tissue over a 3-hour period, using a mesh-free Physics-Informed Neural Network (PINN).

Because PINNs are notoriously difficult to train on problems with sharp parameter jumps (like differing diffusion coefficients), the development was structured organically into three distinct phases. By isolating mathematical challenges one by one, we ensured a stable and physically accurate final model.

---

## The Core Physical Setup & Scaling
Before writing any code, we applied **Non-dimensionalization**. Raw physical values (like Initial Concentration $C_0 \approx 10^{-15}$) cause immediate vanishing gradients in neural networks due to 32-bit floating-point limits.
*   **Space Scale:** $X$ and $Y$ were normalized by $50\text{mm}$, mapping the domain to $X \in [0.0, 1.0]$ and $Y \in [0.0, 0.4]$.
*   **Time Scale:** Scaled to $t \in [0.0, 1.0]$ (representing $0$ to $3$ hours).
*   **Concentration Scale:** $C$ scaled by $1.661 \times 10^{-15}$, making the initial peak exactly `1.0`.
*   **Scaled Diffusion Coefficients ($D$):** 
    *   Tumor ($D_T$): $3.888 \times 10^{-4}$
    *   Healthy ($D_H$): $3.888 \times 10^{-5}$

---

## Phase 1: 1D Multi-Region (Validating the Interface Logic)
**Goal:** Prove we can handle the 10x drop in the diffusion coefficient without gradient explosion.
**Script:** `1d_multi_region.ipynb`

*   **The Problem:** A sudden parameter jump causes a "kink" (sharp corner) in the true concentration profile. A single Multilayer Perceptron (MLP) uses smooth activation functions (Tanh) and will fail to learn this kink, leading to exploding second derivatives in the PDE residual.
*   **The Solution (Domain Decomposition):** We instantiated **Two Brains** (`net_Tumor` and `net_Healthy`).
*   **The Interface Loss:** To mathematically glue them together at the boundary, we introduced two physics-based loss functions evaluated strictly at the interface points:
    1.  *Continuity of Concentration:* $C_{Tumor} = C_{Healthy}$ (No particle teleportation).
    2.  *Continuity of Flux:* $D_T \nabla C_T = D_H \nabla C_H$ (Continuous flow of particles).
*   **Result:** The 1D simulation successfully captured the physics, displaying the expected steepening of the concentration gradient in the healthy tissue to maintain flux equality.

---

## Phase 2: 2D Single Region (Handling Spatiotemporal Sparsity)
**Goal:** Upgrade the calculus to 2D ($x, y, t$) and ensure the network can track a microscopic initial medicine drop in a large homogeneous domain. 
**Script:** `2d_single_region.ipynb`

*   **The Problem ("Lazy Learning"):** The initial medicine box ($1\text{mm} \times 1\text{mm}$) represents only `0.1%` of the total petri dish area. Under standard random uniform sampling, the network completely ignored the initial condition (IC) and predicted $C=0$ everywhere to trivially satisfy the PDE and Boundary Conditions.
*   **The Fixes:**
    1.  **Gaussian Smoothing:** Replaced the rigid step-function box with a smooth Gaussian blob ($\sigma = 0.015$) to prevent the Gibbs phenomenon (wiggling artifacts at sharp corners).
    2.  **Oversampling:** Explicitly generated thousands of collocation points tightly clustered inside the $X \in [0.4, 0.6], Y \in [0.15, 0.25]$ tumor box.
    3.  **Loss Weighting:** Applied a `20x` multiplier to the IC Loss to force the optimizer to prioritize the initial medicine drop.
*   **Result:** The network successfully simulated a highly accurate, symmetric 2D diffusion spread across the homogeneous domain.

---

## Phase 3: The Final Boss - 2D Multi-Region (FEM Replication)
**Goal:** Combine Phase 1 (Two Brains) and Phase 2 (2D Setup) to replicate the target FEM visualization.
**Script:** `2d_multi_region.ipynb`

*   **Data Masking:** We generated 15,000 PDE points and used PyTorch boolean masks to route spatial coordinates strictly to their respective networks (`net_T` for inside the box, `net_H` for outside).
*   **Directional Flux:** The 2D interface required directional flux handling. 
    *   Left/Right vertical walls evaluated X-gradients ($D \cdot \partial C/\partial x$).
    *   Top/Bottom horizontal walls evaluated Y-gradients ($D \cdot \partial C/\partial y$).
*   **The Optimizer Bottleneck (Stiff Interface):** Initially, using only the Adam optimizer resulted in the medicine "flattening" against the tumor walls. Adam (a first-order optimizer) got trapped in a local minimum and wasn't strong enough to pull `net_H` out of its $C=0$ lazy state.
*   **The Sledgehammer (L-BFGS):** We implemented a classic PINN two-stage training pipeline:
    1.  **Stage 1:** `5,000` epochs of Adam ($lr=1e-3$) to capture the macro-structure of the physics.
    2.  **Stage 2:** Passed the weights to **L-BFGS** (a second-order optimizer utilizing Hessian approximations) to mathematically crush the stiff interface boundary loss, dropping the total loss from $\sim 10^{-4}$ to $< 10^{-5}$.
*   **Final Output:** A custom inference function stitches predictions from `net_T` and `net_H` back into a dense 2D meshgrid. The output is visualized using `matplotlib.contourf` with a `jet` colormap, matching standard FEM software visual outputs at $t = 0.5\text{h}, 1\text{h}, 2\text{h}, \text{and } 3\text{h}$.

---

## Repository Structure & Outputs
*   **Notebooks:** The three `.ipynb` files containing the progressive implementations.
*   **Outputs (`/results`):** All intermediate loss curves, 1D interface validations, and the final 4-panel 2D FEM-style heatmap comparisons have been generated and saved in the `results/` directory.

### Next Steps / Pending
*   Review the final plots in `results/` to ensure the interface diffusion rate aligns identically with the reference COMSOL/MATLAB outputs.
*   Discuss potential parameter sweeps or 3D extensions if the 2D baseline is validated.