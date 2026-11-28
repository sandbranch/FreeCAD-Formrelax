"""Run the whole suite with another solver method: FORMRELAX_TEST_METHOD=newton pytest.

The default (unset) runs relax() as it is, dynamic relaxation.
"""

import os

import formrelax as fr
import formrelax.solver

_method = os.environ.get("FORMRELAX_TEST_METHOD")
if _method:
    _orig = formrelax.solver.relax

    def _relax(system, *args, **kw):
        kw.setdefault("method", _method)
        return _orig(system, *args, **kw)

    fr.relax = _relax
    formrelax.solver.relax = _relax
