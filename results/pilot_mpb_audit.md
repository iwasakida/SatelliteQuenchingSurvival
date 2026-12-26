# Phase 1B Pilot MPB Audit

- Pilot satellites: 100 across 6 FoF groups (+ 6 host centrals)
- Unique MPB targets requested: 106
- Downloaded: 105, Cached: 0, Failed: 1
- Pilot MPB total size: 20.38 MB (mean 189.6 KB/file)
- Elapsed: 456.9 s (rate: 0.23 files/s)
- Projected full sample (9257 unique subhalos): ~1.67 GB, ~671.3 min
- Disk free: 90.38 GiB

## MPB HDF5 Schema
```text
Sample file: mpb_140721.hdf5 (196608 bytes)
  DescendantID: shape=(100,), dtype=int64
  FirstProgenitorID: shape=(100,), dtype=int64
  FirstSubhaloInFOFGroupID: shape=(100,), dtype=int64
  GroupBHMass: shape=(100,), dtype=float32
  GroupBHMdot: shape=(100,), dtype=float32
  GroupCM: shape=(100, 3), dtype=float32
  GroupFirstSub: shape=(100,), dtype=int32
  GroupGasMetalFractions: shape=(100, 10), dtype=float32
  GroupGasMetallicity: shape=(100,), dtype=float32
  GroupLen: shape=(100,), dtype=int32
  GroupLenType: shape=(100, 6), dtype=int32
  GroupMass: shape=(100,), dtype=float32
  GroupMassType: shape=(100, 6), dtype=float32
  GroupNsubs: shape=(100,), dtype=int32
  GroupPos: shape=(100, 3), dtype=float32
  GroupSFR: shape=(100,), dtype=float32
  GroupStarMetalFractions: shape=(100, 10), dtype=float32
  GroupStarMetallicity: shape=(100,), dtype=float32
  GroupVel: shape=(100, 3), dtype=float32
  GroupWindMass: shape=(100,), dtype=float32
  Group_M_Crit200: shape=(100,), dtype=float32
  Group_M_Crit500: shape=(100,), dtype=float32
  Group_M_Mean200: shape=(100,), dtype=float32
  Group_M_TopHat200: shape=(100,), dtype=float32
  Group_R_Crit200: shape=(100,), dtype=float32
  Group_R_Crit500: shape=(100,), dtype=float32
  Group_R_Mean200: shape=(100,), dtype=float32
  Group_R_TopHat200: shape=(100,), dtype=float32
  LastProgenitorID: shape=(100,), dtype=int64
  MainLeafProgenitorID: shape=(100,), dtype=int64
  Mass: shape=(100,), dtype=float32
  MassHistory: shape=(100,), dtype=float32
  NextProgenitorID: shape=(100,), dtype=int64
  NextSubhaloInFOFGroupID: shape=(100,), dtype=int64
  NumParticles: shape=(100,), dtype=uint32
  RootDescendantID: shape=(100,), dtype=int64
  SnapNum: shape=(100,), dtype=int16
  SubfindID: shape=(100,), dtype=int32
  SubhaloBHMass: shape=(100,), dtype=float32
  SubhaloBHMdot: shape=(100,), dtype=float32
  SubhaloBfldDisk: shape=(100,), dtype=float32
  SubhaloBfldHalo: shape=(100,), dtype=float32
  SubhaloCM: shape=(100, 3), dtype=float32
  SubhaloGasMetalFractions: shape=(100, 10), dtype=float32
  SubhaloGasMetalFractionsHalfRad: shape=(100, 10), dtype=float32
  SubhaloGasMetalFractionsMaxRad: shape=(100, 10), dtype=float32
  SubhaloGasMetalFractionsSfr: shape=(100, 10), dtype=float32
  SubhaloGasMetalFractionsSfrWeighted: shape=(100, 10), dtype=float32
  SubhaloGasMetallicity: shape=(100,), dtype=float32
  SubhaloGasMetallicityHalfRad: shape=(100,), dtype=float32
  SubhaloGasMetallicityMaxRad: shape=(100,), dtype=float32
  SubhaloGasMetallicitySfr: shape=(100,), dtype=float32
  SubhaloGasMetallicitySfrWeighted: shape=(100,), dtype=float32
  SubhaloGrNr: shape=(100,), dtype=int32
  SubhaloHalfmassRad: shape=(100,), dtype=float32
  SubhaloHalfmassRadType: shape=(100, 6), dtype=float32
  SubhaloID: shape=(100,), dtype=int64
  SubhaloIDMostbound: shape=(100,), dtype=uint64
  SubhaloIDRaw: shape=(100,), dtype=int64
  SubhaloLen: shape=(100,), dtype=int32
  SubhaloLenType: shape=(100, 6), dtype=int32
  SubhaloMass: shape=(100,), dtype=float32
  SubhaloMassInHalfRad: shape=(100,), dtype=float32
  SubhaloMassInHalfRadType: shape=(100, 6), dtype=float32
  SubhaloMassInMaxRad: shape=(100,), dtype=float32
  SubhaloMassInMaxRadType: shape=(100, 6), dtype=float32
  SubhaloMassInRad: shape=(100,), dtype=float32
  SubhaloMassInRadType: shape=(100, 6), dtype=float32
  SubhaloMassType: shape=(100, 6), dtype=float32
  SubhaloParent: shape=(100,), dtype=int32
  SubhaloPos: shape=(100, 3), dtype=float32
  SubhaloSFR: shape=(100,), dtype=float32
  SubhaloSFRinHalfRad: shape=(100,), dtype=float32
  SubhaloSFRinMaxRad: shape=(100,), dtype=float32
  SubhaloSFRinRad: shape=(100,), dtype=float32
  SubhaloSpin: shape=(100, 3), dtype=float32
  SubhaloStarMetalFractions: shape=(100, 10), dtype=float32
  SubhaloStarMetalFractionsHalfRad: shape=(100, 10), dtype=float32
  SubhaloStarMetalFractionsMaxRad: shape=(100, 10), dtype=float32
  SubhaloStarMetallicity: shape=(100,), dtype=float32
  SubhaloStarMetallicityHalfRad: shape=(100,), dtype=float32
  SubhaloStarMetallicityMaxRad: shape=(100,), dtype=float32
  SubhaloStellarPhotometrics: shape=(100, 8), dtype=float32
  SubhaloStellarPhotometricsMassInRad: shape=(100,), dtype=float32
  SubhaloStellarPhotometricsRad: shape=(100,), dtype=float32
  SubhaloVel: shape=(100, 3), dtype=float32
  SubhaloVelDisp: shape=(100,), dtype=float32
  SubhaloVmax: shape=(100,), dtype=float32
  SubhaloVmaxRad: shape=(100,), dtype=float32
  SubhaloWindMass: shape=(100,), dtype=float32
  TreeID: shape=(100,), dtype=int64
```

## Failures (first 10)
- 69797: HTTP 404 for https://www.tng-project.org/api/TNG100-1/snapshots/99/subhalos/69797/sublink/mpb.hdf5
