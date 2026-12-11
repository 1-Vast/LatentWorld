"""Exact action-contrast identification from rational transition observations.

Each output has an explicit support mask over [1,u] x [1,z]. The family uses
all affine coefficient solutions consistent with the observations and mask.
"""
import numpy as np
import sympy as sp

from contrast import exact_unrestricted


class IdentifiedTwoStep:
    def __init__(self, state, action, future, mask):
        x, u, y = (sp.Matrix(value) for value in (state, action, future))
        mask = np.asarray(mask, dtype=bool)
        if (x.rows == 0 or y.shape != x.shape or u.rows != x.rows or
                mask.shape != (u.cols+1, x.cols, x.cols+1)):
            raise ValueError("Incompatible sample, state and action dimensions")
        if any(not v.is_Rational for mat in (x, u, y) for v in mat):
            raise ValueError("Use exact rational observations")
        self.shape = mask.shape
        self.blocks = [sp.zeros(x.cols, x.cols+1) for _ in range(u.cols+1)]
        self.parameters = []
        self.ranks = []
        for out in range(x.cols):
            active = [(int(a), int(k)) for a, k in np.argwhere(mask[:,out,:])]
            if not active:
                if any(y[:, out]):
                    raise ValueError("Observed nonzero output with an empty model")
                self.ranks.append(0)
                continue
            symbols = sp.symbols(f"w{out}_0:{len(active)}")
            design = sp.Matrix([[ (1 if a == 0 else u[n,a-1]) * (1 if k == 0 else x[n,k-1])
                                  for a,k in active] for n in range(x.rows)])
            solution = sp.linsolve((design, y[:,out]), symbols)
            if solution == sp.EmptySet:
                raise ValueError("No mechanism fits the stated training equations exactly")
            row = next(iter(solution))
            self.ranks.append(design.rank())
            self.parameters.extend(s for s in symbols if any(s in term.free_symbols for term in row))
            for (a,k), val in zip(active, row):
                self.blocks[a][out,k] = val

    def terminal(self, initial, schedule, readout):
        z = sp.Matrix(initial)
        readout = sp.Matrix(readout)
        controls = [tuple(u) for u in schedule]
        if (z.shape != (self.shape[1],1) or z.shape != readout.shape or len(controls) != 2
                or any(len(u) != self.shape[0]-1 for u in controls)):
            raise ValueError("Two actions and aligned state and linear readout required")
        if any(not sp.sympify(v).is_Rational for v in [*z,*readout,*(v for u in controls for v in u)]):
            raise ValueError("Use rational query inputs")
        for action in controls:
            operator = self.blocks[0] + sum((val*block for val,block in zip(action,self.blocks[1:])),
                                             sp.zeros(*self.blocks[0].shape))
            z = operator @ sp.Matrix([1,*z])
        return sp.expand(readout.dot(z))

    def compare(self, initial, first_schedule, second_schedule, readout):
        a = self.terminal(initial, first_schedule, readout)
        b = self.terminal(initial, second_schedule, readout)
        delta = sp.expand(a-b)
        return delta, exact_unrestricted(delta, self.parameters)
