# Data

Download the datasets from [OneDrive](https://yaleedu-my.sharepoint.com/:f:/g/personal/lu_lu_yale_edu/IgAfKIDwYh04QYaxdDErscP3AYjedAjj2KKfijnNC0DySl0?e=mT5UJm) into this folder. The scripts read them from the paths below.

```
data/
├── meshCellCenters.txt                 # FireFOAM cell centres, used by level one
├── demo/McCaffrey58/                   # in this repository: 2 snapshots of 58 kW, t = 20-25 s (--demo)
├── pool_fire_2d/                       # 2D pool fire (Section 4.1)
│   └── rte2d_pool_22801_5000_{train,test,Gtrain,Gtest}.npz
├── McCaffrey_single_hrr/               # 3D McCaffrey fire, fixed HRR (Section 4.2)
│   └── McCaffrey{hrr}/
│       └── McCaffrey{hrr}_{level}_{s}_{e}.npz
└── McCaffrey_variable_hrr/             # 3D McCaffrey fire, variable HRR (Section 4.3)
    └── firefoam_{level}_{s}_{e}.npz
```

- `level` = `four`, `three`, `two`, `one` (coarsest to finest).
- Fixed HRR: `{s}_{e}` = `20_25`, `25_30`, ..., `55_60` (eight 5 s windows).
- Variable HRR: `{s}_{e}` = `10_15`, `15_20`, ..., `245_250` (50 windows).
- Keys of the 3D files: `X_branch1` (absorption coefficient κ, 1/m), `X_branch2` (temperature T, K), `X_trunk` (the 16 discrete directions), `Is` (radiative intensity of the 16 directions, W/m²/sr), `Gs` (incident radiation G, W/m²). Keys of the 2D files: `X_branch1` (κ), `X_branch2` (T), `X_trunk` (spatial coordinates and direction), `I` (radiative intensity), and `G` (incident radiation) in the `G*` files.
