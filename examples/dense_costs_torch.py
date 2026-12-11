"""Build squared distances in 10,000 dimensions on CUDA and solve on the CPU."""

import deblais
import torch

torch.manual_seed(42)
d = 10_000
x = torch.rand(1024, d, device="cuda", dtype=torch.float64)
y = torch.rand(768, d, device="cuda", dtype=torch.float64)

C = (x @ y.T).mul_(-2)
C.add_(x.square().sum(1)[:, None]).add_(y.square().sum(1)).clamp_min_(0)
plan = deblais.solve_matrix(C)

# Check the objective directly from the coordinates along the returned arcs.
sq_dist = (x[plan.source] - y[plan.target]).square().sum(1)
torch.testing.assert_close(plan.cost, (plan.mass * sq_dist).sum())
print(float(plan.cost), plan.mass.device)
