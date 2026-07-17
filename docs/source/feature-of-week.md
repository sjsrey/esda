# Feature of the Week: `Moran`

*Week 29, 2026 — auto-generated; do not edit by hand.*

Each week a randomly selected class or function from `esda` is highlighted here.
The goal is to surface corners of the package that are easy to overlook, and to
help users discover functionality they might not find through the main user guide.

---

**Class** from `esda.moran`

Moran's I Global Autocorrelation Statistic

```python
Moran(y, w, transformation='r', permutations=999, two_tailed=True)
```



## User Guide

The following notebooks demonstrate `Moran`:

- [Correlogram](user-guide/correlogram)
- [Exploratory Analysis of Spatial Data: Spatial Autocorrelation](user-guide/getting_started)
- [Global Spatial Autocorrelation with Moran's I](user-guide/global_morans_i)
- [Local Multi-Variable Moran Statistics](user-guide/multivariable_moran)

## Parameters

- **`y`** : *array*  
  variable measured across n spatial units
- **`w`** : *W | Graph*  
  spatial weights instance as W or Graph aligned with y
- **`transformation`** : *{'R', 'B', 'D', 'U', 'V'}*  
  weights transformation, default is row-standardized "r". Other options include "B": binary, "D": doubly-standardized, "O": restore original transformation (applicable only if ``w`` is  passed as ``W``), "V": variance-stabilizing.
- **`permutations`** : *int*  
  number of random permutations for calculation of pseudo-p_values
- **`two_tailed`** : *boolean*  
  If True (default) analytical p-values for Moran are two tailed, otherwise if False, they are one-tailed.

## Attributes

- **`y`** : *array*  
  original variable
- **`w`** : *W | Graph*  
  original w object
- **`z`** : *array*  
  zero-mean, unit standard deviation normalized y
- **`permutations`** : *int*  
  number of permutations
- **`I`** : *float*  
  value of Moran's I
- **`EI`** : *float*  
  expected value under normality assumption
- **`VI_norm`** : *float*  
  variance of I under normality assumption
- **`seI_norm`** : *float*  
  standard deviation of I under normality assumption
- **`z_norm`** : *float*  
  z-value of I under normality assumption
- **`p_norm`** : *float*  
  p-value of I under normality assumption
- **`VI_rand`** : *float*  
  variance of I under randomization assumption
- **`seI_rand`** : *float*  
  standard deviation of I under randomization assumption
- **`z_rand`** : *float*  
  z-value of I under randomization assumption
- **`p_rand`** : *float*  
  p-value of I under randomization assumption
- **`two_tailed`** : *boolean*  
  If True p_norm and p_rand are two-tailed, otherwise they are one-tailed.
- **`sim`** : *array*  
  (if permutations>0) vector of I values for permuted samples
- **`p_sim`** : *array*  
  (if permutations>0) p-value based on permutations (one-tailed) null: spatial randomness alternative: the observed I is extreme if it is either extremely greater or extremely lower than the values obtained based on permutations
- **`EI_sim`** : *float*  
  (if permutations>0) average value of I from permutations
- **`VI_sim`** : *float*  
  (if permutations>0) variance of I from permutations
- **`seI_sim`** : *float*  
  (if permutations>0) standard deviation of I under permutations.
- **`z_sim`** : *float*  
  (if permutations>0) standardized I based on permutations
- **`p_z_sim`** : *float*  
  (if permutations>0) p-value based on standard normal approximation from permutations

## Notes

Technical details and derivations can be found in :cite:`cliff81`.


## Examples

```python
>>> import libpysal, numpy
>>> w = libpysal.io.open(libpysal.examples.get_path("stl.gal")).read()
>>> f = libpysal.io.open(libpysal.examples.get_path("stl_hom.txt"))
>>> y = numpy.array(f.by_col['HR8893'])
>>> from esda import Moran
>>> mi = Moran(y,  w)
>>> round(mi.I, 3)
np.float64(0.244)
>>> mi.EI
-0.012987012987012988
>>> round(mi.p_norm, 6)
np.float64(0.000271)

SIDS example replicating OpenGeoda

>>> w = libpysal.io.open(libpysal.examples.get_path("sids2.gal")).read()
>>> f = libpysal.io.open(libpysal.examples.get_path("sids2.dbf"))
>>> SIDR = numpy.array(f.by_col("SIDR74"))
>>> mi = Moran(SIDR,  w)
>>> round(mi.I, 3)
np.float64(0.248)
>>> mi.p_norm
np.float64(0.00011583307814905095)

One-tailed

>>> mi_1 = Moran(SIDR,  w, two_tailed=False)
>>> round(mi_1.I, 3)
np.float64(0.248)
>>> round(mi_1.p_norm, 4)
np.float64(0.0001)
```
