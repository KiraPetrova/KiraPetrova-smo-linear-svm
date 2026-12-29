# Training a soft-margin classifier

Let each row $x_i$ have label $y_i$ in $\{-1,+1\}$. The solver maximises the dual objective

$$
W(u) = \sum_i u_i - \frac12 \left\|\sum_i u_i y_i x_i\right\|^2
$$

subject to $0 \le u_i \le C$ and $\sum_i y_i u_i=0$. All experiments use $C=0.5$.

## Choosing the pair

Start with zero coefficients and weights. At each step compute $g_i = x_i^T w-y_i$. Choose the smallest $g_i$ among coordinates that can move along $+y_i$ and the largest $g_j$ among those that can move along $-y_j$. The difference $g_j-g_i$ measures the largest remaining violation of the optimality conditions.

## Taking a step

For a positive gap, the unconstrained step is

$$
t^* = \frac{g_j-g_i}{\lVert x_i-x_j\rVert^2}.
$$

Clip the step so both coefficients remain within their box constraints. For identical observations, take the largest feasible step because the objective along this direction is linear. Apply

$$
u_i \leftarrow u_i + y_i t, \quad
u_j \leftarrow u_j - y_j t, \quad
w \leftarrow w + t(x_i-x_j).
$$

The two changes cancel in the equality constraint. Maintaining the weight vector directly avoids storing a full kernel matrix.

## Prediction and checks

Stop at a gap of at most $10^{-6}$. The implementation raises an error if 200,000 updates are insufficient. For coefficients strictly inside the box, average $y_i-x_i^T w$ to estimate the intercept. If there are no such coefficients, use the midpoint of the interval implied by the optimality conditions. Scores of zero are assigned to the positive class.

The coursework scripts used a tighter stopping threshold of $10^{-12}$ and a zero intercept fallback. The revised solver also handles zero curvature explicitly. Update counts and timings can therefore differ from the original report.
