# N-Body Gravitational Simulation: Mathematical Foundation

## 1. The N-Body Problem
The **N-Body problem** models the motion of $N$ celestial bodies (such as planets, stars, or particles) interacting with one another through gravity. Every body exerts a gravitational pull on every other body, so the motion of each body depends on the positions and masses of all other bodies in the system.

Because there is no general closed-form analytical solution for $N \ge 3$, the system is solved **numerically** by advancing time in small discrete steps $\Delta t$.

---

## 2. Gravitational Force Calculation
According to **Newton's Law of Universal Gravitation**, the gravitational force $\vec{F}_{ij}$ exerted on body $i$ by body $j$ ($i \neq j$) is:

$$\vec{F}_{ij} = \frac{G \cdot m_i \cdot m_j}{\left(r_{ij}^2 + \varepsilon^2\right)^{3/2}} \, (\vec{r}_j - \vec{r}_i)$$

where:
- $G$ is the gravitational constant.
- $m_i, m_j$ are the masses of bodies $i$ and $j$.
- $\vec{r}_i = (x_i, y_i, z_i)$ and $\vec{r}_j = (x_j, y_j, z_j)$ are their 3D position vectors.
- $r_{ij}^2 = (x_j - x_i)^2 + (y_j - y_i)^2 + (z_j - z_i)^2$ is the squared Euclidean distance between them.
- $\varepsilon > 0$ is a small **softening factor** added to prevent division by zero (and extreme force spikes) when two bodies pass very close to each other.

### Net Force and Acceleration
Summing the pairwise forces from all other $N - 1$ bodies gives the net force $\vec{F}_i$ on body $i$:

$$\vec{F}_i = \sum_{\substack{j = 0 \\ j \neq i}}^{N - 1} \vec{F}_{ij}$$

By Newton's Second Law ($\vec{F}_i = m_i \vec{a}_i$), the acceleration of body $i$ is:

$$\vec{a}_i = \frac{\vec{F}_i}{m_i} = G \sum_{\substack{j = 0 \\ j \neq i}}^{N - 1} \frac{m_j}{\left(r_{ij}^2 + \varepsilon^2\right)^{3/2}} \, (\vec{r}_j - \vec{r}_i)$$

---

## 3. Time Integration (Updating Velocity and Position)
Using **Symplectic Euler** integration over a timestep $\Delta t$:

1. **Compute accelerations** $\vec{a}_i(t)$ for all $N$ bodies from their current positions.
2. **Update velocities**:
   $$\vec{v}_i(t + \Delta t) = \vec{v}_i(t) + \vec{a}_i(t) \, \Delta t$$
3. **Update positions**:
   $$\vec{r}_i(t + \Delta t) = \vec{r}_i(t) + \vec{v}_i(t + \Delta t) \, \Delta t$$

---

## 4. Computational Complexity
For each time step, computing the interaction of every body $i$ with every other body $j$ requires $N(N - 1)$ pairwise force evaluations, giving a time complexity of **$O(N^2)$ per step**. As $N$ grows large, this nested loop becomes the primary bottleneck—motivating parallelization with OpenMP and MPI.
