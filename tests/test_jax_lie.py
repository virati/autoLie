"""The JAX operators agree with the autograd ones, and the kinematic car is controllable."""

import numpy as onp
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy
jax.config.update("jax_enable_x64", True)

import autograd.numpy as anp  # noqa: E402

from autolie.feedback import ad as ad_autograd  # noqa: E402
from autolie.jax_lie import accessibility_matrix, ad, bracket, lie_derivative  # noqa: E402
from autolie.lie_lib import L_d, bracket_field  # noqa: E402
from autolie.op_plus import operable  # noqa: E402

X = onp.array([0.3, -1.2, 0.7])


def f_np(x, xp):
    return xp.array([x[1], -x[0] + 0.5 * (1 - x[0] ** 2) * x[1], xp.sin(x[2]) * x[0]])


def g_np(x, xp):
    return xp.array([xp.cos(x[1]), x[2] ** 2, 1.0 + 0 * x[0]])


def h_np(x, xp):
    return x[0] * x[2] + xp.sin(x[1])


fa, ga, ha = (operable(lambda x, a, fn=fn: fn(x, anp)) for fn in (f_np, g_np, h_np))
fj, gj, hj = (lambda x, fn=fn: fn(x, jnp) for fn in (f_np, g_np, h_np))


def test_lie_derivative_matches_autograd():
    for order in (1, 2, 3):
        a = L_d(ha, fa, order)(X, None)
        j = lie_derivative(hj, fj, order)(jnp.array(X))
        onp.testing.assert_allclose(onp.asarray(j), a, rtol=1e-10)


def test_bracket_matches_autograd_in_both_conventions():
    onp.testing.assert_allclose(onp.asarray(bracket(fj, gj)(jnp.array(X))), bracket_field(fa, ga)(X, None), rtol=1e-10)
    onp.testing.assert_allclose(
        onp.asarray(bracket(fj, gj, convention="control")(jnp.array(X))), bracket_field(ga, fa)(X, None), rtol=1e-10
    )


def test_ad_matches_feedback_ad():
    for k in (0, 1, 2):
        onp.testing.assert_allclose(onp.asarray(ad(fj, gj, k)(jnp.array(X))), ad_autograd(fa, ga, k)(X, None), rtol=1e-9)


def test_jit_and_vmap():
    br = jax.jit(bracket(fj, gj))
    pts = jnp.array(onp.random.default_rng(0).normal(size=(5, 3)))
    batched = jax.vmap(br)(pts)
    for p, b in zip(pts, batched, strict=True):
        onp.testing.assert_allclose(onp.asarray(b), bracket_field(fa, ga)(onp.asarray(p), None), rtol=1e-9)


def test_car_brackets_give_the_missing_directions():
    L = 2.5

    def drive(q):
        return jnp.array([jnp.cos(q[2]), jnp.sin(q[2]), jnp.tan(q[3]) / L, 0.0])

    def steer(q):
        return jnp.array([0.0, 0.0, 0.0, 1.0])

    q0 = jnp.zeros(4)
    wriggle = bracket(steer, drive, convention="control")  # steer, drive, unsteer, undrive
    onp.testing.assert_allclose(onp.asarray(wriggle(q0)), [0, 0, 1 / L, 0], atol=1e-12)
    slide = bracket(wriggle, drive, convention="control")
    onp.testing.assert_allclose(onp.asarray(slide(q0)), [0, 1 / L, 0, 0], atol=1e-12)  # sideways

    M, labels = accessibility_matrix(None, [drive, steer], q0, depth=3)
    assert int(jnp.linalg.matrix_rank(M)) == 4
    assert len(labels) == M.shape[1]
