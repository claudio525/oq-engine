# -*- coding: utf-8 -*-
# vim: tabstop=4 shiftwidth=4 softtabstop=4
#
# Copyright (C) 2026 GEM Foundation
#
# OpenQuake is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# OpenQuake is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with OpenQuake. If not, see <http://www.gnu.org/licenses/>.
"""
Revised nonlinear site term from nonlinear site-response analyses of New
Zealand strong-motion stations (de la Torre et al., draft 2027), model
v3.0 of 15 December 2026. With P = PGAr in g at the Vs30 = 760 m/s
reference condition, V = Vs30 and b = -1, 0, +1 for the "lower", "central"
and "upper" branches:

    ln F_NL = f2(T, V) ln(1 + P / f3) + b d(T, V) ln(1 + P / s)
    f2(T, V) = f4(T) [1 - exp(-f5(T) ln(760 / Vc) ** f6(T))]
    d(T, V) = sigma_c(T) clip(ln(V2(T) / V) / ln(V2(T) / V1), 0, 1)

with Vc = max(V, Vs30 floor), V1 = 200 m/s, and f2 = d = 0 for
V >= 760 m/s. f3 and s are constant. f4, f5, f6, sigma_c and ln(V2 / V1)
are a cubic B-spline in ln(T) for SA (T clipped to 0.01-10 s), with
separate values for PGA. The model also gives the signed derivative
d ln F_NL / d ln P, which replaces f2 P / (P + f3) in the nonlinear sigma.
"""

import numpy as np
from scipy.interpolate import BSpline

F3 = 0.1668279523915193  # g
S = 0.01  # g, PGA scale of the dispersion term
VREF = 760.0
VS30_FLOOR = 116.51347348274949
V1 = 200.0
BRANCHES = {"lower": -1, "central": 0, "upper": 1}
NAMES = ("f4", "f5", "f6", "sigma_c", "log_v2_over_v1")
PGA_COEFFS = (-2.14020394020359, 0.38252698701527205, 1.573422096190574,
              0.08936003012684443, 1.3350010667323398)
LOG_PERIOD_KNOTS = [
    -4.605170185988091, -4.605170185988091, -4.605170185988091,
    -4.605170185988091, -3.837641821656743, -3.070113457325394,
    -2.3025850929940455, -1.6094379124341003, -0.7675283643313485, 0.0,
    0.7675283643313486, 2.302585092994046, 2.302585092994046,
    2.302585092994046, 2.302585092994046]
SA_COEFFS = {
    "f4": [-2.14020394020359, -2.14020394020359, -1.653033226273516,
           -1.7567376359119284, -1.4629168399522579, -1.3470244569908105,
           -0.9070621453080917, -0.9629682950305785, -7.858717143998646e-16,
           -1.443827019133485e-14, -1.4771554759509067e-13],
    "f5": [0.38252698701527205, 0.38252698701527205, 0.43526189410208915,
           0.1827478995663807, 0.4807043936578305, 0.685803892690792,
           0.514750149005592, 0.05000000000000001, 0.05000000000000004,
           0.05000000000000093, 0.050000000000016455],
    "f6": [1.573422096190574, 1.573422096190574, 2.167848230248858,
           2.7124962992795227, 1.7259904478998558, 2.25009540361918,
           3.999999999999946, 3.9999999999999876, 3.9999999932013117,
           1.0000000000000009, 1.0000000000016513],
    "sigma_c": [0.08936003012684443, 0.08936003012684443, 0.08257374540439559,
                0.11034596953180485, 0.11704236601511667, 0.13142281595064778,
                0.1315570298672058, 0.117723072700612, 0.03099628644248352,
                0.0514150700756854, 0.04876830093676864],
    "log_v2_over_v1": [1.3350010667323398, 1.3350010667323398,
                       1.3350010667323398, 1.3350010667323398,
                       1.3350010667323398, 1.3350010667323398,
                       1.3350010667264722, 1.0529265082617116,
                       1.0414000307068731, 1.215406150586834,
                       1.0133785412949452]}
SPLINE = BSpline(LOG_PERIOD_KNOTS, np.array([SA_COEFFS[n] for n in NAMES]).T,
                 3)


def get_period_coeffs(imt):
    """
    Returns f4, f5, f6, sigma_c and V2 for PGA or SA. The SA coefficients
    are held constant outside 0.01-10 s.
    """
    if imt.string == "PGA":
        f4, f5, f6, sigma_c, log_end = PGA_COEFFS
    elif imt.string.startswith("SA("):
        x = np.clip(np.log(imt.period), LOG_PERIOD_KNOTS[0],
                    LOG_PERIOD_KNOTS[-1])
        f4, f5, f6, sigma_c, log_end = SPLINE(x)
    else:
        raise ValueError("de la Torre (2027) NL site term is defined "
                         "for PGA and SA only, not %s" % imt)
    return f4, f5, f6, sigma_c, min(V1 * np.exp(log_end), VREF)


def get_nl_site_term(branch, imt, vs30, pgar):
    """
    Returns ln F_NL and its signed derivative d ln F_NL / d ln PGAr for
    the given branch ("lower", "central" or "upper"), IMT, Vs30 values and
    PGAr values (in g, at Vs30 = 760 m/s).
    """
    b = BRANCHES[branch]
    f4, f5, f6, sigma_c, v2 = get_period_coeffs(imt)
    vs30 = np.asarray(vs30, float)
    soil = vs30 < VREF
    contrast = np.log(VREF / np.maximum(vs30, VS30_FLOOR))
    f2 = np.where(soil, -f4 * np.expm1(-f5 * np.maximum(contrast, 0) ** f6),
                  0.)
    d = np.where(soil, sigma_c * np.clip(
        np.log(v2 / vs30) / np.log(v2 / V1), 0., 1.), 0.)
    ln_fnl = f2 * np.log1p(pgar / F3) + b * d * np.log1p(pgar / S)
    dln_fnl = f2 * pgar / (pgar + F3) + b * d * pgar / (pgar + S)
    return ln_fnl, dln_fnl
