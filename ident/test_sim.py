#!/usr/bin/env python
import numpy as np
import torch
import sys
import time

sys.path.insert(0, '/home/rootx/下载/钛虎电机辨识/电机测试无负载/ident')
from simulate import ParallelMotorSimulator

device = 'cuda'
data = np.load('/home/rootx/下载/钛虎电机辨识/电机测试无负载/ident/data_preprocessed.npz')
I_gpu = torch.from_numpy(data['current_A']).to(device)
P_gpu = torch.from_numpy(data['P_real']).to(device)
V_gpu = torch.from_numpy(data['V_real']).to(device)
N = int(data['N'])
P_var = float(data['P_real'].var()) + 1e-12
print(f'Data: {N} steps, P_var={P_var:.2e}, P_range=[{data["P_real"].min():.4f},{data["P_real"].max():.4f}]rad')

sim = ParallelMotorSimulator(num_envs=512, data_len=N, device=device)

import cmaes
x0 = np.array([0.45, 0.5, 0.0, 0.0, 0.444], dtype=np.float64)
pop_size = 512
cma = cmaes.CMA(mean=x0, sigma=0.15, population_size=pop_size, seed=42)
print(f'CMA-ES pop={pop_size}, dim={cma.dim}')

print('\n10-gen CMA-ES test:')
for gen in range(10):
    t0 = time.time()
    # ask() returns ONE solution; collect full population
    X_list = []
    for _ in range(pop_size):
        x = cma.ask()
        X_list.append(np.array(x, dtype=np.float64))
    X = np.stack(X_list)  # (pop_size, 5)
    Xt = torch.from_numpy(X.astype(np.float32)).to(device)

    with torch.no_grad():
        losses = sim(Xt, I_gpu, P_gpu, V_gpu)
    losses_np = losses.cpu().numpy()

    # tell() expects list of (x, loss) tuples
    solutions = [(X_list[i], float(losses_np[i])) for i in range(pop_size)]
    cma.tell(solutions)

    elapsed = time.time() - t0
    best_loss = float(losses_np.min())
    print(f'  Gen{gen:2d}: best={best_loss:.6f} mean={losses_np.mean():.6f} ({elapsed:.1f}s)')
    if gen == 9:
        best_x = cma.mean.copy()
        best_gen_loss = best_loss

p = dict(
    Kt=0.10 + best_x[0]*0.04,
    Ia=np.exp(np.log(5.964e-5*0.5) + best_x[1]*(np.log(5.964e-5*2.0)-np.log(5.964e-5*0.5))),
    d=best_x[2]*0.1,
    tau_f=best_x[3]*0.5,
    n_delay=int(round(1 + best_x[4]*9))
)
print(f'\n10-gen best: Kt={p["Kt"]:.5f} Ia={p["Ia"]:.4e} d={p["d"]:.5f} tau_f={p["tau_f"]:.5f} N={p["n_delay"]}')
print(f'  Best normalized loss: {best_gen_loss:.6f}')
print(f'\nEstimated time for 4096 env x 200 gen: ~{elapsed*8*200/60:.0f} min')
