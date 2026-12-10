# Bundled SciPy special-function headers

Copied unmodified from SciPy 1.15.3 (`scipy/special/xsf/`, as installed in LCG_108a):
`config.h`, `error.h` and `cephes/{hyp2f1,const,gamma,rgamma,psi,polevl,trig,chbevl}.h`.

They give the C++ kernels the routine `scipy.special.hyp2f1` runs for real arguments
(`xsf::cephes::hyp2f1`), so `fn.h` reproduces the Python kernel (`funlib_math.h::hyp2f1`,
used by GaussHyper).  `SP_SPECFUN_ERROR` is left undefined: `set_error` is the no-op inline of
`error.h`.  Only the headers `cephes/hyp2f1.h` includes are copied; update them together.

Some of these functions are not `inline`, so `funlib_math.h` (which includes `cephes/hyp2f1.h`) may be compiled
into exactly one translation unit: today `cpp/funlib.cpp` via `funlib_all.h`.  A second translation unit, or a
cling `Declare` of `funlib_all.h`, would define them twice.

Licences: SciPy, BSD-3-Clause (`LICENSE_SciPy.txt`); the Cephes routines are by Stephen L. Moshier
(copyright lines in each header), redistributed by SciPy under that licence; `cephes/psi.h` contains
code by John Maddock under the Boost Software License 1.0 (`LICENSE_Boost.txt`).
