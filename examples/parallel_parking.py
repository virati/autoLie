"""
Parallel parking: the Lie bracket of steer and drive moves a car sideways.

State q = (x, y, theta, phi): rear-axle position, heading, steering angle. Wheelbase L.
A car has two inputs and four coordinates, and neither input moves it sideways:

    drive  = (cos theta, sin theta, tan(phi) / L, 0)
    steer  = (0, 0, 0, 1)

Their brackets (control convention, [a, b] = (db/dq) a - (da/dq) b) supply the rest:

    wriggle = [steer, drive]   = (0, 0, 1 / (L cos^2 phi), 0)       turn in place
    slide   = [wriggle, drive] = (-sin theta, cos theta, 0, 0) / (L cos^2 phi)   sideways

so the four fields span all four directions (Chow's theorem: the car is controllable),
and a short loop of drive and steer moves the car by about eps^2 [a, b], or eps^3 for a
bracket of a bracket.

This script computes the fields with autoLie's autograd core, checks them against the
closed forms above and the JAX backend, then integrates the manoeuvres to show the net
motion matches the bracket. With an output path it writes the numbers as JSON.

    python examples/parallel_parking.py [car.json]
"""

import json
import sys

import autograd.numpy as anp
import numpy as onp

from autolie import operable
from autolie.feedback import ad

L = 2.7  # wheelbase in metres, a mid-size car

drive = operable(lambda q, a: anp.array([anp.cos(q[2]), anp.sin(q[2]), anp.tan(q[3]) / L, 0.0 * q[0]]))
steer = operable(lambda q, a: anp.array([0.0, 0.0, 0.0, 1.0]) + 0.0 * q)

wriggle = ad(steer, drive)  # [steer, drive]
slide = ad(wriggle, drive)  # [wriggle, drive]


def closed_form(q):
    th, ph = q[2], q[3]
    s = 1 / (L * onp.cos(ph) ** 2)
    return {
        "wriggle": onp.array([0, 0, s, 0]),
        "slide": onp.array([-onp.sin(th) * s, onp.cos(th) * s, 0, 0]),
    }


def flow(field, q, t, steps=400):
    """Follow a field for time t (negative t runs it backwards), RK4."""
    q = onp.array(q, float)
    h = t / steps
    for _ in range(steps):
        k1 = field(q)
        k2 = field(q + h / 2 * k1)
        k3 = field(q + h / 2 * k2)
        k4 = field(q + h * k3)
        q = q + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return q


def D(q):
    return onp.asarray(drive(q, None))


def S(q):
    return onp.asarray(steer(q, None))


def wriggle_loop(q, e):
    """steer e, drive e, steer -e, drive -e: net motion ~ e^2 [steer, drive] = e^2 wriggle."""
    for fld, t in ((S, e), (D, e), (S, -e), (D, -e)):
        q = flow(fld, q, t)
    return q


def slide_loop(q, e):
    """wriggle e, drive e, wriggle -e, drive -e, with each wriggle a loop of its own.

    Each wriggle loop costs e^2 of turning, so the net sideways step is ~ e^3 [wriggle, drive].
    Undoing a wriggle runs its loop the other way round: drive, steer, -drive, -steer.
    """

    def unwriggle(q):
        for fld, t in ((D, e), (S, e), (D, -e), (S, -e)):
            q = flow(fld, q, t)
        return q

    q = wriggle_loop(q, e)
    q = flow(D, q, e)
    q = unwriggle(q)
    q = flow(D, q, -e)
    return q


def main(out=None):
    rng = onp.random.default_rng(0)
    pts = onp.column_stack([rng.uniform(-3, 3, 50), rng.uniform(-3, 3, 50),
                            rng.uniform(-onp.pi, onp.pi, 50), rng.uniform(-0.6, 0.6, 50)])
    err = 0.0
    for q in pts:
        cf = closed_form(q)
        err = max(err, onp.abs(wriggle(q, None) - cf["wriggle"]).max(), onp.abs(slide(q, None) - cf["slide"]).max())
    rank = int(onp.linalg.matrix_rank(onp.column_stack([D(pts[0]), S(pts[0]), wriggle(pts[0], None), slide(pts[0], None)])))

    try:
        import jax
        import jax.numpy as jnp

        from autolie.jax_lie import bracket

        jax.config.update("jax_enable_x64", True)
        dj = lambda q: jnp.array([jnp.cos(q[2]), jnp.sin(q[2]), jnp.tan(q[3]) / L, 0.0])  # noqa: E731
        sj = lambda q: jnp.array([0.0, 0.0, 0.0, 1.0])  # noqa: E731
        slj = bracket(bracket(sj, dj, "control"), dj, "control")
        jax_err = max(float(onp.abs(onp.asarray(slj(jnp.array(q))) - slide(q, None)).max()) for q in pts)
    except ImportError:
        jax_err = None

    q0 = onp.zeros(4)
    loops = []
    for e in (0.1, 0.2, 0.3, 0.4, 0.5):
        w = wriggle_loop(q0, e)
        s = slide_loop(q0, e)
        loops.append({
            "eps": e,
            "wriggle_net": w.round(6).tolist(), "wriggle_pred": (e**2 * wriggle(q0, None)).round(6).tolist(),
            "slide_net": s.round(6).tolist(), "slide_pred": (e**3 * slide(q0, None)).round(6).tolist(),
        })

    res = {"L": L, "closed_form_max_err": float(err), "jax_max_err": jax_err, "rank": rank, "loops": loops}
    print(f"autograd brackets vs closed form: max error {err:.1e}; JAX vs autograd: {jax_err}; rank {rank} of 4")
    for lp in loops:
        print(f"eps {lp['eps']:.1f}: wriggle loop turns {lp['wriggle_net'][2]:+.4f} rad (bracket says {lp['wriggle_pred'][2]:+.4f}); "
              f"slide loop moves y {lp['slide_net'][1]:+.4f} m (bracket says {lp['slide_pred'][1]:+.4f})")
    if out:
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
