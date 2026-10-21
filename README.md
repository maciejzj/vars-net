# VarS-Net

A network for realistic synthetic multi-image super-resolution (MISR) training
data generation.

## Content

This work is split into two parts:

- The VarS-Net experiments with data ganeration in `./data-simulation`.
- Supre-resolution training on simulated data in `./super-resolution`

These folders contain snapshots of internal repositories. The `data-simulation`
directory contains `f7c59bd00e7cb72f1801b0426a0a803605adc216` commit of VarS-Net
repository.

Although `data-simulation` contains SR training code too, it was used only in
preliminary manner and is not basis of the CVPR NTIRE paper (though the SR
results from this codebase follow the same trends as presented in the paper. The
SR results in the publication are produced with code in `super-resolution` using
simulated data exported from `data-simulation`.
