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
Tests the de la Torre et al. (2027) nonlinear site term (model v3.0) as
implemented in A22, BSSA14 and the NZ NSHM 2022 version of P22.
"""
import unittest
import numpy as np

from openquake.hazardlib.contexts import RuptureContext, get_mean_stds
from openquake.hazardlib.imt import PGA, SA
from openquake.hazardlib.gsim.boore_2014 import BooreEtAl2014
from openquake.hazardlib.gsim.nz22.atkinson_2022 import (
    Atkinson2022Crust, Atkinson2022SInter, Atkinson2022SSlab)
from openquake.hazardlib.gsim.nz22.nz_nshm2022_parker import (
    NZNSHM2022_ParkerEtAl2020SInter, NZNSHM2022_ParkerEtAl2020SSlab)
from openquake.hazardlib.gsim.nz22.delatorre_2027_nl_site import (
    get_nl_site_term)

GSIMS = [Atkinson2022Crust, Atkinson2022SInter, Atkinson2022SSlab,
         BooreEtAl2014, NZNSHM2022_ParkerEtAl2020SInter,
         NZNSHM2022_ParkerEtAl2020SSlab]
IMTS = [PGA()] + [SA(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5,
                                  2.0, 3.0, 4.0, 5.0, 6.0, 7.5, 10.0)]
VS30S = [150., 175., 225., 275., 375., 600., 760., 900.]
RRUP = [1., 10., 50.]

# (period, vs30, PGAr, branch, ln F_NL, d ln F_NL / d ln PGAr), copied
# from reference_cases.csv of Chris de la Torre's v3.0 handoff
REFERENCE = [
    (0.0, 175.0, 0.4, "lower", -1.649915602059735, -0.8476609386222244),
    (0.0, 175.0, 0.4, "upper", -0.9862257785419253, -0.6732999042283815),
    (0.2, 375.0, 0.1, "lower", -0.30942083463060865, -0.17859262251945746),
    (0.2, 375.0, 0.1, "upper", 0.01680718941643508, -0.054912937957689104),
    (1.0, 225.0, 0.8, "lower", -0.7795759689159742, -0.26175501474459884),
    (1.0, 225.0, 0.8, "upper", 0.07646668519899658, -0.06935906327763677)]


def _ctx(vs30):
    # M7.5 rupture at RRUP for each vs30 value
    n = len(vs30) * len(RRUP)
    ctx = RuptureContext()
    ctx.mag = 7.5
    ctx.sids = np.arange(n)
    ctx.vs30 = np.repeat(vs30, len(RRUP))
    ctx.rrup = ctx.rjb = np.tile(RRUP, len(vs30))
    ctx.rake = np.full(n, 90.)
    ctx.hypo_depth = np.full(n, 20.)
    ctx.backarc = np.zeros(n, bool)
    return ctx


class DelaTorre2027NLSiteTestCase(unittest.TestCase):

    def test_reference(self):
        for period, vs30, pgar, branch, ln_fnl, dln_fnl in REFERENCE:
            imt = PGA() if period == 0 else SA(period)
            out = get_nl_site_term(branch, imt, [vs30], np.array([pgar]))
            np.testing.assert_allclose(
                [out[0][0], out[1][0]], [ln_fnl, dln_fnl], rtol=1e-12)

    def test_rock_and_derivative(self):
        vs30 = np.array(VS30S)
        pgar, h = np.full(len(vs30), 0.3), 1e-6
        for imt in IMTS:
            for branch in ("lower", "central", "upper"):
                ln_fnl, dln_fnl = get_nl_site_term(branch, imt, vs30, pgar)
                # no NL term at or above 760 m/s
                np.testing.assert_array_equal(ln_fnl[vs30 >= 760], 0.)
                np.testing.assert_array_equal(dln_fnl[vs30 >= 760], 0.)
                # derivative against central finite differences in ln PGAr
                hi = get_nl_site_term(branch, imt, vs30, pgar * np.exp(h))[0]
                lo = get_nl_site_term(branch, imt, vs30, pgar * np.exp(-h))[0]
                np.testing.assert_allclose(
                    dln_fnl, (hi - lo) / (2 * h), atol=1e-8)

    def test_unknown_branch(self):
        with self.assertRaises(KeyError):
            get_nl_site_term("mean", PGA(), [175.], np.array([0.1]))

    def test_modified_sigma_bool(self):
        # a quoted "false" in a logic tree file is a truthy string
        for cls in (Atkinson2022Crust, NZNSHM2022_ParkerEtAl2020SSlab):
            with self.assertRaises(TypeError):
                cls(modified_sigma="false")

    def test_branch_difference(self):
        # only the NL term differs between branches, so the difference in
        # ln(mean) must equal 2 d ln(1 + PGAr / s), with PGAr the GMM's
        # own PGA prediction for Vs30 = 760 m/s
        ctx, ctx760 = _ctx(VS30S), _ctx([760.] * len(VS30S))
        for gsim_cls in GSIMS:
            pgar = np.exp(get_mean_stds(gsim_cls(), ctx760, [PGA()])[0, 0])
            lower = get_mean_stds(gsim_cls(nl_branch="lower"), ctx, IMTS)[0]
            upper = get_mean_stds(gsim_cls(nl_branch="upper"), ctx, IMTS)[0]
            for m, imt in enumerate(IMTS):
                width = (get_nl_site_term("upper", imt, ctx.vs30, pgar)[0] -
                         get_nl_site_term("lower", imt, ctx.vs30, pgar)[0])
                np.testing.assert_allclose(
                    upper[m] - lower[m], width, atol=1e-8,
                    err_msg="%s %s" % (gsim_cls.__name__, imt))
