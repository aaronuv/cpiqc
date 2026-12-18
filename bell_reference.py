"""Lindblad reference for the two-qubit Bell example.

Run `python bell_reference.py` to regenerate raw/lindblad_reference.json
and the two saved pulse arrays. The five CE runs use 200 Heun steps; the
paired 400-step check is excluded from their mean and standard deviation.

Both methods are scored with the matrix exponential of the vectorized
Lindblad generator on each pulse interval. Only the direct search uses
gradients of the infidelity-plus-fluence objective to update the pulses.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import expm
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "raw" / "lindblad_reference.json"

SX = jnp.array([[0, 1], [1, 0]], dtype=jnp.complex128)
SY = jnp.array([[0, -1j], [1j, 0]], dtype=jnp.complex128)
SZ = jnp.array([[1, 0], [0, -1]], dtype=jnp.complex128)
SP = 0.5 * (SX + 1j * SY)
SM = 0.5 * (SX - 1j * SY)
I2 = jnp.eye(2, dtype=jnp.complex128)
I4 = jnp.eye(4, dtype=jnp.complex128)
G_PAIR = jnp.array([[-1j, -1.0], [-1j, 1.0]], dtype=jnp.complex128)

TIME = 5.0
N_PULSES = 20
N_STEPS = 200
N_TRAJ = 3000
N_ITER = 150
Q = 2.0e5
LAM = 250.0
SMOOTH = 7
RATES = (6e-3, 4e-3, 7e-3, 3e-3)
# Published notebook run, then four further (pulse key, noise seed) pairs.
SEEDS = ((11, 4), (0, 1), (2, 3), (7, 8), (13, 21))
LBFGS_KEYS = (0, 1, 2, 3, 4, 5, 11)


def kron(a, b):
    return jnp.kron(a, b)


def transfer_matrix():
    g = jnp.zeros((4, 4), dtype=jnp.complex128)
    return g.at[:2, :2].set(G_PAIR).at[2:, 2:].set(G_PAIR)


def model():
    rates = jnp.asarray(RATES, dtype=jnp.float64)
    psi0 = jnp.array([1.0, 0.0, 1.0, 0.0], dtype=jnp.complex128) / jnp.sqrt(2.0)
    return dict(
        h0=kron(SZ, SZ),
        hs=jnp.stack([kron(SX, I2), kron(SY, I2), kron(I2, SX), kron(I2, SY)]),
        cs=jnp.stack([kron(SP, I2), kron(SM, I2), kron(I2, SP), kron(I2, SM)]),
        gammas=rates,
        psi0=psi0,
        target=jnp.array([1.0, 0.0, 0.0, 1.0], dtype=jnp.complex128) / jnp.sqrt(2.0),
    )


M = model()
G = transfer_matrix()
KERNEL = jnp.real(G.conj().T @ jnp.diag(1.0 / M["gammas"]) @ G)
DT_PULSE = TIME / N_PULSES
RHO0 = jnp.outer(M["psi0"], jnp.conjugate(M["psi0"]))


def _vec(rho):
    return rho.reshape(-1, order="F")


def _unvec(v):
    return v.reshape((4, 4), order="F")


def _dissipator():
    acc = jnp.zeros((16, 16), dtype=jnp.complex128)
    for b, gamma in enumerate(M["gammas"]):
        c = M["cs"][b]
        cdagc = c.conj().T @ c
        acc = acc + gamma * (
            jnp.kron(c.conj(), c)
            - 0.5 * jnp.kron(I4, cdagc)
            - 0.5 * jnp.kron(cdagc.T, I4)
        )
    return acc


L_DISS = _dissipator()


def hamiltonian_super(h):
    return -1j * (jnp.kron(I4, h) - jnp.kron(h.T, I4))


def propagate(pulses):
    """Exact expm of the vectorized Lindblad generator on each pulse interval."""

    def step(rho, ak):
        h = M["h0"] + jnp.einsum("a,aij->ij", ak, M["hs"])
        rho = _unvec(expm((L_DISS + hamiltonian_super(h)) * DT_PULSE) @ _vec(rho))
        return rho, None

    rho, _ = jax.lax.scan(step, RHO0, jnp.asarray(pulses).T)
    return rho


def fidelity_of(rho):
    return jnp.real(jnp.vdot(M["target"], rho @ M["target"]))


def fluence_of(pulses):
    return DT_PULSE * jnp.einsum("ak,ab,bk->", pulses, KERNEL, pulses)


def cost_of(pulses):
    fid = fidelity_of(propagate(pulses))
    effort = fluence_of(pulses)
    return (Q / LAM) * (1.0 - fid) + effort


COST_AND_GRAD = jax.jit(jax.value_and_grad(cost_of))
SCORE = jax.jit(
    lambda pulses: (
        cost_of(pulses),
        fidelity_of(propagate(pulses)),
        fluence_of(pulses),
    )
)


def evaluate(pulses):
    pulses = jnp.asarray(pulses, dtype=jnp.float64)
    cost, grad = COST_AND_GRAD(pulses)
    _, fid, effort = SCORE(pulses)
    grad = jnp.asarray(grad)
    return dict(
        fidelity=float(fid),
        infidelity_cost=float((Q / LAM) * (1.0 - fid)),
        fluence=float(effort),
        cost=float(cost),
        grad_norm=float(jnp.linalg.norm(grad)),
        grad_rms=float(jnp.sqrt(jnp.mean(grad**2))),
    )


def optimize_lindblad(pulses0, maxiter=300):
    """Minimize the full cost over 4 x 20 real amplitudes, without bounds."""
    x0 = np.asarray(pulses0, dtype=np.float64).ravel()

    def fun(x):
        cost, grad = COST_AND_GRAD(jnp.asarray(x.reshape(4, N_PULSES)))
        return float(cost), np.asarray(grad, dtype=np.float64).ravel()

    result = minimize(
        fun,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-8},
    )
    pulses = result.x.reshape(4, N_PULSES)
    scored = evaluate(pulses)
    scored.update(success=bool(result.success), nit=int(result.nit), message=str(result.message))
    return pulses, scored


def direct_benchmark():
    """Return the best converged pulse, its score and all eight local results."""
    starts = [("zero", jnp.zeros((4, N_PULSES)))]
    for key in LBFGS_KEYS:
        initial = 0.25 * jax.random.normal(jax.random.PRNGKey(key), (4, N_PULSES))
        starts.append((f"normal-{key}", initial))

    rows = []
    best = best_pulses = None
    for name, initial in starts:
        pulses, score = optimize_lindblad(initial)
        row = dict(start=name, **score)
        rows.append(row)
        if row["success"] and (best is None or row["cost"] < best["cost"]):
            best, best_pulses = row, pulses
    if best is None:
        raise RuntimeError("No direct Lindblad optimization converged.")
    return best_pulses, best, rows


def expand_pulses(pulses, n_steps):
    spp = n_steps // pulses.shape[-1]
    return jnp.repeat(pulses, spp, axis=-1)


def sample_noise(key, gammas, n_traj, n_steps, dt):
    k1, k2 = jax.random.split(key)
    shape = (n_traj, gammas.shape[0], n_steps)
    z = jax.random.normal(k1, shape) + 1j * jax.random.normal(k2, shape)
    return jnp.sqrt(gammas * dt / 2.0)[None, :, None] * z


def jump_generators(cs):
    return jnp.einsum("mji,mjk->mik", jnp.conjugate(cs), cs)


@jax.jit
def rollout(psi0, pulses, dw, dt, gammas, h0, hs, cs, target, q, lam):
    n_steps = dw.shape[-1]
    u_t = expand_pulses(pulses, n_steps)
    g = transfer_matrix()
    re_db = lam * jnp.real(jnp.einsum("cm,m,bmt->bct", g.conj().T, 1.0 / gammas, dw))
    cdags = jump_generators(cs)
    psi = jnp.broadcast_to(psi0, (dw.shape[0], psi0.shape[0])).astype(jnp.complex128)
    scale = jnp.ones((dw.shape[0],))

    def body(carry, inputs):
        psi_hat, scale = carry
        u, dw_t = inputs
        h = h0 + jnp.einsum("a,aij->ij", u, hs)
        ell = -1j * h - 0.5 * jnp.einsum("b,bij->ij", gammas, cdags)

        def increment(state):
            drift = dt * (ell @ state[..., None])[..., 0]
            return drift + jnp.einsum("mij,tj,tm->ti", cs, state, dw_t)

        # Stochastic Heun: reuse the same Wiener increment in both stages.
        k1 = increment(psi_hat)
        k2 = increment(psi_hat + k1)
        incr = psi_hat + 0.5 * (k1 + k2)
        nrm = jnp.maximum(jnp.linalg.norm(incr, axis=-1), 1e-30)
        return (incr / nrm[:, None], scale * nrm), None

    (psi_hat, scale), _ = jax.lax.scan(body, (psi, scale), (u_t.T, jnp.moveaxis(dw, -1, 0)))
    overlap = jnp.einsum("i,ti->t", jnp.conjugate(target), psi_hat)
    fidelity_hat = jnp.real(overlap * jnp.conjugate(overlap))
    phi = q * scale**2 * (1.0 - fidelity_hat)
    cross = 2.0 * jnp.einsum("ct,bct->b", u_t, re_db)
    return phi, cross, re_db


def boltzmann_weights(cost, lam):
    centered = cost - jnp.min(cost)
    w = jnp.exp(-centered / lam)
    w = w / jnp.sum(w)
    ess = 1.0 / jnp.sum(w**2)
    return w, ess


def pulse_update(pulses, re_db, weights, dt, lam):
    n_steps = re_db.shape[-1]
    n_pulses = pulses.shape[-1]
    spp = n_steps // n_pulses
    delta_b = re_db.reshape(re_db.shape[0], re_db.shape[1], n_pulses, spp).sum(-1)
    mean_b = jnp.einsum("b,bcp->cp", weights, delta_b) / (dt * spp)
    kernel = lam * KERNEL
    return jnp.linalg.solve(kernel, mean_b)


def train(pulses0, noise_seed, *, refine=False):
    coarse_dt = TIME / N_STEPS
    dt = coarse_dt / 2 if refine else coarse_dt
    key = jax.random.PRNGKey(noise_seed)
    pulses = jnp.asarray(pulses0)
    buffer = []
    ess_hist = []
    for _ in range(N_ITER):
        key, sub = jax.random.split(key)
        dw = sample_noise(sub, M["gammas"], N_TRAJ, N_STEPS, coarse_dt)
        if refine:
            # Brownian bridge: the two half steps sum to the original increment.
            bridge = sample_noise(jax.random.fold_in(sub, 2), M["gammas"], N_TRAJ, N_STEPS, coarse_dt)
            dw = (0.5 * jnp.stack((dw + bridge, dw - bridge), axis=-1)).reshape(*dw.shape[:-1], -1)
        phi, cross, re_db = rollout(
            M["psi0"], pulses, dw, dt, M["gammas"], M["h0"], M["hs"], M["cs"], M["target"], Q, LAM
        )
        weights, ess = boltzmann_weights(phi + cross, LAM)
        candidate = np.asarray(pulses + pulse_update(pulses, re_db, weights, dt, LAM))
        buffer.append(candidate)
        buffer = buffer[-SMOOTH:]
        pulses = jnp.asarray(np.mean(np.stack(buffer), axis=0))
        ess_hist.append(float(ess))
    ess_hist = np.asarray(ess_hist)
    return np.asarray(pulses), ess_hist


def summarize_ess(ess):
    return dict(
        final=float(ess[-1]),
        median=float(np.median(ess)),
        minimum=float(ess.min()),
        maximum=float(ess.max()),
        fraction_below_10=float(np.mean(ess < 10)),
    )


def _mean_std(rows, key):
    vals = np.array([row[key] for row in rows], dtype=np.float64)
    return dict(mean=float(vals.mean()), std=float(vals.std(ddof=0)), values=[float(v) for v in vals])


def main():
    t0 = time.perf_counter()
    zero = evaluate(jnp.zeros((4, N_PULSES)))
    print("zero", zero, flush=True)

    ce_rows = []
    published = None
    refinement = None
    for pulse_key, noise_seed in SEEDS:
        t1 = time.perf_counter()
        pulses0 = 0.25 * jax.random.normal(jax.random.PRNGKey(pulse_key), (4, N_PULSES))
        pulses, ess = train(pulses0, noise_seed)
        scored = evaluate(pulses)
        row = dict(
            pulse_key=pulse_key,
            noise_seed=noise_seed,
            published=bool(pulse_key == 11 and noise_seed == 4),
            ess=summarize_ess(ess),
            **scored,
        )
        ce_rows.append(row)
        if row["published"]:
            published = row
            np.save(ROOT / "raw" / "ce_published_pulses.npy", pulses)
            fine_pulses, fine_ess = train(pulses0, noise_seed, refine=True)
            refinement = dict(
                n_steps=2 * N_STEPS,
                coupling="Brownian bridge on the published run's increments",
                ess=summarize_ess(fine_ess),
                **evaluate(fine_pulses),
            )
            print("refined", refinement, flush=True)
        print(
            f"CE key={pulse_key} noise={noise_seed} F={scored['fidelity']:.4f} "
            f"C={scored['cost']:.2f} |g|={scored['grad_norm']:.3f} "
            f"ESS med={row['ess']['median']:.1f} final={row['ess']['final']:.1f} "
            f"({time.perf_counter() - t1:.1f}s)",
            flush=True,
        )

    best_pulses, best, direct_rows = direct_benchmark()
    for row in direct_rows:
        print(
            f"LBFGS {row['start']} F={row['fidelity']:.4f} C={row['cost']:.2f} "
            f"|g|={row['grad_norm']:.3e} nit={row['nit']} success={row['success']}",
            flush=True,
        )
    np.save(ROOT / "raw" / "lindblad_best_pulses.npy", best_pulses)

    payload = dict(
        objective="C[u]=(Q/lambda)(1-F)+fluence",
        propagator="vectorized Lindblad matrix exponential on each constant-control interval",
        sse_integrator="stochastic Heun",
        n_steps=N_STEPS,
        refinement=refinement,
        q=Q,
        lam=LAM,
        time=TIME,
        n_pulses=N_PULSES,
        n_traj=N_TRAJ,
        n_iterations=N_ITER,
        smooth=SMOOTH,
        zero=zero,
        published=published,
        ce_seeds=ce_rows,
        ce_summary={
            key: _mean_std(ce_rows, key)
            for key in ("fidelity", "infidelity_cost", "fluence", "cost", "grad_norm")
        },
        ce_ess_median=_mean_std(
            [{"ess_median": row["ess"]["median"]} for row in ce_rows], "ess_median"
        ),
        direct_starts=direct_rows,
        direct_best=best,
        seconds=time.perf_counter() - t0,
    )
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT} in {payload['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
