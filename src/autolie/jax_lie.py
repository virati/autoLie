"""
The Lie operators on JAX: jit-able, vmap-able, and GPU-ready.

lie_lib works on autograd "operables" that take (x, args). Here a vector field is
a plain function x -> array, so the results compose with jax.jit and jax.vmap:

    import jax, jax.numpy as jnp
    from autolie.jax_lie import bracket, lie_derivative

    drive = lambda q: jnp.array([jnp.cos(q[2]), jnp.sin(q[2]), jnp.tan(q[3]), 0.0])
    steer = lambda q: jnp.array([0.0, 0.0, 0.0, 1.0])
    wriggle = jax.jit(bracket(steer, drive, convention="control"))
    wriggle(jnp.zeros(4))   # [0, 0, 1, 0]: turning in place, which neither field does

Bracket order. `convention="autolie"` (the default) matches lie_lib.bracket_field:
[f, g] = (df/dx) g - (dg/dx) f. `convention="control"` is the order of the control
texts (Isidori, Khalil) and of autolie.feedback.ad: [f, g] = (dg/dx) f - (df/dx) g.

Install with `pip install "autolie[jax]"`.

@author: virati
"""

import jax
import jax.numpy as jnp


def lie_derivative(h, f, order=1):
    """L_f^order h: the rate of change of h along the flow of f.

    h may be scalar- or vector-valued; for a vector h this is (dh/dx) f.
    """
    for _ in range(order):
        h = _lie_once(h, f)
    return h


def _lie_once(h, f):
    def Lfh(x):
        _, dh = jax.jvp(h, (x,), (f(x),))  # (dh/dx) f(x), without forming the Jacobian
        return dh

    return Lfh


def bracket(f, g, convention="autolie"):
    """The Lie bracket of two vector fields, as a vector field."""
    if convention == "control":
        f, g = g, f
    elif convention != "autolie":
        raise ValueError(f"convention must be 'autolie' or 'control', not {convention!r}")

    def fg(x):
        _, Jf_g = jax.jvp(f, (x,), (g(x),))
        _, Jg_f = jax.jvp(g, (x,), (f(x),))
        return Jf_g - Jg_f

    return fg


def ad(f, g, k=1):
    """ad_f^k g in the control convention: [f, [f, ... [f, g]]]. ad_f^0 g = g."""
    for _ in range(k):
        g = bracket(f, g, convention="control")
    return g


def accessibility_matrix(f, gs, x, depth=2):
    """Columns: the input fields gs and their brackets with f and each other, up to `depth`.

    The rank of this matrix at x is the dimension of the directions the system
    can be pushed in near x (the Lie algebra rank condition). Returns (matrix, labels).
    Pass f=None for a driftless system such as the kinematic car.
    """
    inputs = {f"g{i}": g for i, g in enumerate(gs)}
    fields = inputs if f is None else {"f": f, **inputs}
    level = dict(inputs)
    cols, labels = [], []
    for name, v in level.items():
        cols.append(v(x))
        labels.append(name)
    for _ in range(depth - 1):
        nxt = {}
        for name, v in level.items():
            for other_name, w in fields.items():
                if other_name == name:
                    continue
                key = f"[{other_name},{name}]"
                nxt[key] = bracket(w, v, convention="control")
        for name, v in nxt.items():
            cols.append(v(x))
            labels.append(name)
        level = nxt
    return jnp.stack(cols, axis=1), labels
