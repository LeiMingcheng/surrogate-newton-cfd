#!/usr/bin/env python3
'''Verify the archived airfoil pressure recovery on the supplied grid.'''
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()
    spec = json.loads((args.case / 'case.json').read_text())
    with np.load(args.case / 'fields.npz', allow_pickle=False) as data:
        initial, reference, corrected = (data[k] for k in ('initial_fsb', 'reference_cfd', 'corrected'))
        assert initial.shape == reference.shape == corrected.shape == (5, 84, 304)
        assert all(np.isfinite(field).all() for field in (initial, reference, corrected))
        errors = [float(np.mean((field[3].astype(float) - reference[3]) ** 2)) for field in (initial, corrected)]
        assert 0 <= errors[1] < errors[0], errors
        names = ('prediction_pressure_mse', 'corrected_pressure_mse')
        assert np.allclose(errors, [spec['expected'][name] for name in names], rtol=1e-10, atol=0)
        print(json.dumps({'shape': list(reference.shape), **dict(zip(names, errors))}, indent=2))
        if args.plot:
            import matplotlib
            matplotlib.use('Agg')
            from matplotlib import pyplot as plt
            fig, axis = plt.subplots(figsize=(5, 3.2))
            axis.spines[['top', 'right']].set_visible(False)
            axis.bar(['FSB', 'FSB–NK'], errors, color=['#54738b', '#a96744'])
            axis.set_yscale('log')
            axis.set_ylabel('Pressure mean squared error')
            fig.tight_layout()
            fig.savefig(args.plot, dpi=160)


if __name__ == '__main__':
    main()
