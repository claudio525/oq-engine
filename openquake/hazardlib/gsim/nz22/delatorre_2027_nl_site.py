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
Revised nonlinear site-response coefficients from nonlinear site-response
analyses of New Zealand strong-motion stations (de la Torre et al., draft
2027). The functional form is that of Seyhan and Stewart (2014):

    ln(F_NL) = f2 * ln((PGAr + f3) / f3)

with PGAr in g on the Vs30 = 760 m/s reference condition. Only f2 and f3
change. Coefficients are given per representative Vs30 value of the
TS1170.5 site classes (175, 225, 275, 375, 600 m/s), per IM (PGA and 15
SA periods) and per branch ("lower", "mean", "upper").
"""

import csv
from pathlib import Path
import numpy as np

COEFFS_FILE = Path(__file__).parent / "delatorre2027_nl_site_coeffs.csv"

with COEFFS_FILE.open() as f:
    COEFFS = {(float(row["Vs30"]), row["IM"], row["branch"]):
              (float(row["f2"]), float(row["f3"]))
              for row in csv.DictReader(f)}


def get_f2_f3(branch, imt, vs30):
    """
    Returns arrays of f2 and f3 (in g) for the given branch, IMT and
    Vs30 values. Raises a ValueError if any (Vs30, IMT, branch)
    combination is not in the coefficient table, i.e. there is no
    interpolation in Vs30 or period.
    """
    im = "PGA" if imt.string == "PGA" else "%g" % imt.period
    uvs30, inv = np.unique(vs30, return_inverse=True)
    try:
        f2_f3 = np.array([COEFFS[v, im, branch] for v in uvs30])
    except KeyError as exc:
        raise ValueError(
            "No de la Torre (2027) NL site coefficients for "
            "(Vs30, IM, branch) = %s" % (exc.args[0],)) from exc
    return f2_f3[inv, 0], f2_f3[inv, 1]
