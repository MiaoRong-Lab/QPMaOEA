# PlatEMO Adapter

This folder follows the official PlatEMO repository layout:

- `PlatEMO/Algorithms/Multi-objective optimization/QPMaOEA/`
- `PlatEMO/Problems/Multi-objective optimization/QPMaOEA/`

It provides a PlatEMO-compatible adapter while keeping the standalone
QPMaOEA implementation in the repository root.

## How to Use

1. Add a PlatEMO checkout to the MATLAB path.
2. Add the QPMaOEA repository root to the MATLAB path.
3. Add or copy these adapter folders into the corresponding PlatEMO folders.

Command-line example:

```matlab
addpath(genpath('path/to/PlatEMO/PlatEMO'));
addpath('path/to/QPMaOEA');
addpath('path/to/QPMaOEA/PlatEMO/Algorithms/Multi-objective optimization/QPMaOEA');
addpath('path/to/QPMaOEA/PlatEMO/Problems/Multi-objective optimization/QPMaOEA');

Algorithm = QPMaOEA_PlatEMO('save', 1);
Problem   = QPM_D1_C1_DTLZ1('N', 100);
Algorithm.Solve(Problem);
```

The algorithm class is named `QPMaOEA_PlatEMO` rather than `QPMaOEA` to avoid
colliding with the standalone `QPMaOEA.m` entry point in the repository root.

## Included Problem Wrappers

- `QPM_D1_C1_DTLZ1`
- `QPM_D1_C2_DTLZ2`
- `QPM_D2_C1_DTLZ1`
- `QPM_D2_C2_DTLZ2`
- `QPM_D3_C1_DTLZ1`
- `QPM_D3_C2_DTLZ2`
- `QPM_PortfolioOptimization`

The wrappers delegate objective and constraint calculations to the standalone
problem classes, so the repository root must remain on the MATLAB path.
