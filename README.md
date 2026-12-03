# autoLie
A library built on top of autograd that enables Lie derivatives and brackets on arbitrary numpy functions

![Overview of Lie Analyses](imgs/lie_analysis.png)

Setting up a network of regions, each with its own dynamics, in order to do Lie-based analysis that can tell us the optimal readout and optimal control locations given a predefinec objective function.
For a more detailed mathematical treatment head on over to the [overview notebook]()

# Installation

Python 3.11 or newer, numpy 2.

```bash
pip install "autolie @ git+https://github.com/virati/autoLie"            # core: autograd, numpy, scipy, sympy
pip install "autolie[jax] @ git+https://github.com/virati/autoLie"       # plus the JAX backend
pip install "autolie[viz] @ git+https://github.com/virati/autoLie"       # plus matplotlib, networkx, pyvista for the old plots
```

From a clone: `uv sync --extra jax`, then `uv run pytest`.

```python
from autolie import L_d, bracket_field, operable      # autograd core: fields take (x, args)
from autolie.feedback import ad, relative_degree        # feedback linearization
from autolie.koopman import gedmd                        # Koopman generator through the Lie derivative
from autolie.jax_lie import bracket, lie_derivative     # JAX: fields take x, results jit and vmap
```

## Worked examples

1. `examples/parallel_parking.py`: the bracket of steer and drive turns a car in place, and the bracket of that with drive moves it sideways. Checks the brackets against their closed forms and integrates the parking loops.
2. `examples/brainmat_prepare.py` then `examples/brainmat_network.py`: a 110-region network from BrainMAT data (HCP842 tracts, DBS electrode maps, the convergent depression circuit), with Lie brackets and Lie derivatives showing where each DBS target reaches and how fast it moves the circuit.

## More math details
For more details of the math behind Lie Controllability and autoLie, head on over to the [Jupyter Notebook](notebooks/Lie_Controllability.ipynb)

## Jump into hands-on
Run interact_lie.py to start seeing how vector fields interact with each other.
This script builds off of the autoLie library with an interactive GUI frontend to tweak with certain parameters and observe the effects on a dynamics field immediately.

## Examples and pretty pictures
Below is a simple example using two vector-valued functions $f$ and $g$

The vector fields are seen as quivers and the lie-derivative calculated at each point of the meshgrid is seen as spheres/point3d dots.

![Example Directional Derivatives](imgs/snapshot.png)

Another example, this one with the rotational components of a dynamics field a little more apparent

![Example rotational field](imgs/snapshot2.png)

Check out example notebook [here]()

## Controls by Analogy
Dynamics is the study of change.
Imagine standing somewhere in the city you live.
Where are you going to be in one minute?

Well, it depends.
Where are you going (target)?
What's the quickest way to get there (optimal trajectory)?
Quick meaning time or quick meaning distance (objective function)?
What vehicle are you in (controller)?

To help visualize how dynamics and control interact this library has a set of 3D tools.
We can work with dynamics of various forms (linear, rotational, etc.) and see how various control couplings interact with these dynamics.

![A linear field with no rotation](imgs/f_field.png)
A Linear field with no rotation

![A rotational field](imgs/2.png)
A rotational field
