"""
A Lie-derivative view of a brain network built from BrainMAT data.

Input: the .npz written by examples/brainmat_prepare.py (regions, the HCP842 streamline
network W, BrainMAT's DBS electrode maps B, BrainMAT's convergent depression circuit c).

Model. The data give the wiring, the inputs and the readout; the dynamics are a choice:

    x' = f(x) + g u,    f(x) = -x + k A tanh(x),    g = b (one DBS target),    y = h(x) = c . x

A is log(1 + W) scaled to spectral radius 1, and k = 0.9 keeps rest (x = 0) stable.

What autoLie computes (autolie.jax_lie, checked against the autograd core):

  L_g L_f^j h   how the readout's (j+1)-th time derivative depends on the input. j = 0 is the
                direct effect of stimulation on the readout; j >= 1 is the effect that has
                to travel through the network first. The first nonzero one sets the
                relative degree.
  ad_f^j g      the Lie brackets of drift and input: the directions in region space that
                stimulation reaches after j steps through the network. Region i's share of
                |ad_f^j g| is how much of that step lands on region i.
  u(x, v)       the input-output linearizing feedback (autolie.feedback), here used to ask
                how much input each target needs to move the readout along the same path.

Writes a JSON file for the autoLie uses artifact.

    python examples/brainmat_network.py brainmat_network.npz brainmat_lie.json
"""

import json
import sys

import autograd.numpy as anp
import jax
import jax.numpy as jnp
import numpy as onp

from autolie import L_d, operable
from autolie.feedback import ad as ad_autograd
from autolie.jax_lie import ad, lie_derivative

jax.config.update("jax_enable_x64", True)

K = 0.9
ORDERS = 6  # brackets ad_f^0 .. ad_f^5
STATES = {
    "rest": "Rest: every region at 0, where tanh is linear.",
    "active": "Circuit active: each region at 1.5 times its depression-circuit weight (largest = 1.5), "
              "where tanh saturates the most engaged regions.",
}


def build(z):
    W = z["W"]
    A = onp.log1p(W)
    A = A / onp.max(onp.abs(onp.linalg.eigvalsh(A)))
    c = z["c"] / onp.linalg.norm(z["c"])
    return A, c


def analyse(z):
    A, c = build(z)
    n = len(c)
    Aj, cj = jnp.array(A), jnp.array(c)

    def f(x):
        return -x + K * Aj @ jnp.tanh(x)

    def h(x):
        return cj @ x

    xs = {"rest": jnp.zeros(n), "active": jnp.array(1.5 * c / onp.max(onp.abs(c)))}

    # merge targets that land on the same regions (e.g. VIM and CM-Pv-VOI are both "thalamus")
    groups = []
    for i, b in enumerate(z["B"]):
        for gidx in groups:
            if onp.allclose(z["B"][gidx[0]], b, atol=0.02):
                gidx.append(i)
                break
        else:
            groups.append([i])

    targets = []
    for gidx in groups:
        b = jnp.array(z["B"][gidx[0]])

        def g(x, b=b):
            return b

        per_state = {}
        for sname, x0 in xs.items():
            LgLf = [float(lie_derivative(lie_derivative(h, f, j), g)(x0)) for j in range(ORDERS)]
            brackets = [onp.asarray(ad(f, g, j)(x0)) for j in range(ORDERS)]
            share = [onp.abs(v) / onp.abs(v).sum() for v in brackets]
            per_state[sname] = {
                "LgLf": LgLf,
                "Lf_h": float(lie_derivative(h, f)(x0)),
                "share": [[round(float(s), 5) for s in sh] for sh in share],
                "readout": [float(cj @ v) for v in brackets],  # L_{ad_f^j g} h
                "reach": [int((sh > 0.01).sum()) for sh in share],  # regions holding > 1% of the step
            }
        targets.append({
            "label": " / ".join(str(z["targets"][i]) for i in gidx),
            "ids": [int(z["target_ids"][i]) for i in gidx],
            "assigned": float(z["assigned"][gidx[0]]),
            "b": [round(float(v), 5) for v in z["B"][gidx[0]]],
            "states": per_state,
        })

    # Same readout move for every target: y from its rest value up by 1 along a smooth ramp,
    # under the linearizing feedback u = (v - L_f h) / (L_g h), v = y_ref' - 4 (y - y_ref).
    T, dt = 3.0, 0.005
    ts = onp.arange(0, T + dt / 2, dt)
    yref = 0.5 * (1 - onp.cos(onp.pi * onp.minimum(ts / 2.0, 1)))
    dyref = onp.gradient(yref, dt)
    fj = jax.jit(f)
    for t in targets:
        b = jnp.array(t["b"])
        Lgh = float(cj @ b)
        x = jnp.zeros(n)
        ys, us = [], []
        for i in range(len(ts)):
            y = float(h(x))
            v = dyref[i] - 4.0 * (y - yref[i])
            u = (v - float(cj @ fj(x))) / Lgh
            ys.append(y)
            us.append(u)
            x = x + dt * (fj(x) + b * u)
        step = max(1, len(ts) // 150)
        t["track"] = {"t": ts[::step].round(3).tolist(), "y": onp.round(ys[::step], 4).tolist(),
                      "u": onp.round(us[::step], 3).tolist(), "Lgh": Lgh,
                      "effort": float(onp.sqrt(onp.mean(onp.square(us)) * T))}
    tref = {"t": ts[::step].round(3).tolist(), "y": onp.round(yref[::step], 4).tolist()}

    # Cross-check the JAX numbers against autoLie's autograd core on the SCC target.
    fa = operable(lambda x, a: -x + K * anp.dot(A, anp.tanh(x)))
    ga = operable(lambda x, a: anp.array(z["B"][0]) + 0 * x)
    ha = operable(lambda x, a: anp.dot(c, x))
    x0 = onp.asarray(xs["active"])
    err = max(
        abs(L_d(L_d(ha, fa, j), ga)(x0, None) - targets[0]["states"]["active"]["LgLf"][j]) for j in range(3)
    )
    err = max(err, float(onp.max(onp.abs(ad_autograd(fa, ga, 2)(x0, None) - onp.asarray(ad(f, lambda x: jnp.array(z["B"][0]), 2)(xs["active"]))))))

    edges = onp.argwhere(onp.triu(z["W"]) > 0)
    w = z["W"][edges[:, 0], edges[:, 1]]
    keep = onp.argsort(-w)[:400]

    def outline(m):
        return {"shape": list(m.shape), "rows": ["".join("1" if v else "0" for v in row) for row in m[::2, ::2]]}

    return {
        "regions": [{"name": str(nm), "xyz": [round(float(v), 1) for v in xyz], "c": round(float(cc), 4)}
                    for nm, xyz, cc in zip(z["names"], z["centroid"], c, strict=True)],
        "edges": [[int(edges[k, 0]), int(edges[k, 1]), float(w[k])] for k in keep],
        "targets": targets,
        "states": STATES,
        "track_ref": tref,
        "outline": {"axial": outline(z["outline_axial"]), "sagittal": outline(z["outline_sagittal"])},
        "affine": z["affine"].tolist(),
        "meta": {"regions": n, "edges": int(len(edges)), "bundles": int(z["bundles"]),
                 "streamlines_used": int(z["streamlines_used"]), "streamlines_total": int(z["streamlines_total"]),
                 "k": K, "orders": ORDERS, "autograd_check_max_abs_err": err},
    }


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    res = analyse(onp.load(src))
    with open(out, "w") as fh:
        json.dump(res, fh, separators=(",", ":"))
    m = res["meta"]
    print(f"{m['regions']} regions, {len(res['targets'])} targets, autograd check {m['autograd_check_max_abs_err']:.1e} -> {out}")
