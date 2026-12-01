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
Tests the de la Torre et al. (2027) nonlinear site coefficients as
implemented in A22, BSSA14 and the NZ NSHM 2022 version of P22.
"""
import unittest
import numpy as np

from openquake.hazardlib.contexts import RuptureContext, get_mean_stds
from openquake.hazardlib.imt import PGA, SA, from_string
from openquake.hazardlib.gsim.boore_2014 import BooreEtAl2014
from openquake.hazardlib.gsim.nz22.atkinson_2022 import (
    Atkinson2022Crust, Atkinson2022SInter, Atkinson2022SSlab)
from openquake.hazardlib.gsim.nz22.nz_nshm2022_parker import (
    NZNSHM2022_ParkerEtAl2020SInter, NZNSHM2022_ParkerEtAl2020SSlab)
from openquake.hazardlib.gsim.nz22.delatorre_2027_nl_site import get_f2_f3

GSIMS = [Atkinson2022Crust, Atkinson2022SInter, Atkinson2022SSlab,
         BooreEtAl2014, NZNSHM2022_ParkerEtAl2020SInter,
         NZNSHM2022_ParkerEtAl2020SSlab]
IMTS = [PGA()] + [SA(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5,
                                  2.0, 3.0, 4.0, 5.0, 6.0, 7.5, 10.0)]
VS30S = [175., 225., 275., 375., 600.]
RRUP = [1., 10., 50.]


def _ctx(vs30):
    # M7.5 rupture at RRUP for each vs30 value
    n = len(VS30S) * len(RRUP)
    ctx = RuptureContext()
    ctx.mag = 7.5
    ctx.sids = np.arange(n)
    ctx.vs30 = np.repeat(vs30, len(RRUP)) * np.ones(n)
    ctx.rrup = ctx.rjb = np.tile(RRUP, len(VS30S))
    ctx.rake = np.full(n, 90.)
    ctx.hypo_depth = np.full(n, 20.)
    ctx.backarc = np.zeros(n, bool)
    return ctx


class DelaTorre2027NLSiteTestCase(unittest.TestCase):

    def test_lookup(self):
        # values copied from Chris's NZwide_SMS_SS14_FNL coefficients file
        for branch, imt, vs30, expected in [
                ("mean", "PGA", 175., (-0.702034995611, 0.0725836146082)),
                ("lower", "SA(7.5)", 225., (-0.0499032399, 0.0318540058)),
                ("upper", "SA(1.0)", 600., (0.146653290017, 0.512037957031))]:
            f2, f3 = get_f2_f3(branch, from_string(imt), np.array([vs30]))
            np.testing.assert_allclose([f2[0], f3[0]], expected)

    def test_no_interpolation(self):
        with self.assertRaises(ValueError):
            get_f2_f3("mean", PGA(), np.array([175., 250.]))
        with self.assertRaises(ValueError):
            get_f2_f3("mean", SA(0.15), np.array([175.]))

    def test_branch_difference(self):
        # only the NL term differs between branches, so the difference in
        # ln(mean) must equal the difference in f2 * ln((PGAr + f3) / f3),
        # with PGAr the GMM's own PGA prediction for Vs30 = 760 m/s
        ctx, ctx760 = _ctx(VS30S), _ctx([760.] * len(VS30S))
        for gsim_cls in GSIMS:
            pgar = np.exp(get_mean_stds(gsim_cls(), ctx760, [PGA()])[0, 0])
            lower = get_mean_stds(gsim_cls(nl_branch="lower"), ctx, IMTS)[0]
            upper = get_mean_stds(gsim_cls(nl_branch="upper"), ctx, IMTS)[0]
            for m, imt in enumerate(IMTS):
                f2l, f3l = get_f2_f3("lower", imt, ctx.vs30)
                f2u, f3u = get_f2_f3("upper", imt, ctx.vs30)
                expected = (f2u * np.log((pgar + f3u) / f3u)
                            - f2l * np.log((pgar + f3l) / f3l))
                np.testing.assert_allclose(
                    upper[m] - lower[m], expected, atol=1e-8,
                    err_msg="%s %s" % (gsim_cls.__name__, imt))
