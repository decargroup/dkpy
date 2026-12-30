"""Test :mod:`controller_synthesis`."""

import control
import numpy as np
import pytest
import scipy.linalg

import dkpy
from dkpy.controller_synthesis import (
    _FACTORIZATION_METHODS,
    _split_change_of_variables,
)


def _scherer1997_plant():
    """Return Example 7 generalized plant from [SGC97]_."""
    eg = dkpy.example_scherer1997_p907()
    return eg["P"], eg["n_y"], eg["n_u"]


class TestControllerSynthesis:
    """Compare :class:`HinfSynSlicot` and :class:`HinfSynLmi` solutions.

    Based on Example 7 from [SGC97]_.
    """

    def test_compare_gamma(self):
        """Compare :class:`HinfSynSlicot` and :class:`HinfSynLmi` solutions."""
        P, n_y, n_u = _scherer1997_plant()
        # Compare controllers
        _, _, gamma_exp, _ = control.hinfsyn(P, n_y, n_u)
        _, _, gamma_slicot, _ = dkpy.HinfSynSlicot().synthesize(P, n_y, n_u)
        _, _, gamma_lmi, _ = dkpy.HinfSynLmi().synthesize(P, n_y, n_u)
        _, _, gamma_bisect, _ = dkpy.HinfSynLmiBisection().synthesize(P, n_y, n_u)
        np.testing.assert_allclose(gamma_slicot, gamma_exp)
        np.testing.assert_allclose(gamma_lmi, gamma_exp, atol=1e-4)
        np.testing.assert_allclose(gamma_bisect, gamma_exp, atol=1e-3)

    @pytest.mark.parametrize("method", _FACTORIZATION_METHODS)
    def test_split_change_of_variables_exact_and_structured(self, method):
        """Verify ``X2 @ Y2.T == I - X1 @ Y1`` and structural properties."""
        # Construct SPD X1, Y1 with [[X1, I], [I, Y1]] >> 0
        X1 = np.array(
            [
                [3.0, 0.5, -0.2],
                [0.5, 2.5, 0.4],
                [-0.2, 0.4, 4.0],
            ]
        )
        Y1 = np.array(
            [
                [2.0, -0.3, 0.1],
                [-0.3, 3.2, -0.5],
                [0.1, -0.5, 1.8],
            ]
        )
        Z = np.eye(3) - X1 @ Y1
        X2, Y2 = _split_change_of_variables(X1, Y1, method=method)

        assert X2.shape == (3, 3)
        assert Y2.shape == (3, 3)
        np.testing.assert_allclose(X2 @ Y2.T, Z, atol=1e-12)
        assert np.isfinite(np.linalg.cond(X2))
        assert np.isfinite(np.linalg.cond(Y2))
        assert abs(np.linalg.det(X2)) > 1e-8
        assert abs(np.linalg.det(Y2)) > 1e-8

        if method == "svd":
            s_z = scipy.linalg.svdvals(Z)
            np.testing.assert_allclose(
                scipy.linalg.svdvals(X2), np.sqrt(s_z), atol=1e-12
            )
            np.testing.assert_allclose(
                scipy.linalg.svdvals(Y2), np.sqrt(s_z), atol=1e-12
            )
        elif method == "lu":
            np.testing.assert_allclose(np.tril(Y2.T, -1), 0.0, atol=1e-12)
        elif method == "qr":
            np.testing.assert_allclose(X2.T @ X2, np.eye(3), atol=1e-12)
            np.testing.assert_allclose(np.tril(Y2.T, -1), 0.0, atol=1e-12)
        elif method == "cholesky":
            np.testing.assert_allclose(np.triu(X2, 1), 0.0, atol=1e-12)
        elif method == "identity_left":
            np.testing.assert_allclose(X2, np.eye(3), atol=1e-12)
            np.testing.assert_allclose(Y2, Z.T, atol=1e-12)
        elif method == "identity_right":
            np.testing.assert_allclose(X2, Z, atol=1e-12)
            np.testing.assert_allclose(Y2, np.eye(3), atol=1e-12)

    @pytest.mark.parametrize("method", _FACTORIZATION_METHODS)
    def test_hinf_syn_lmi_factorization_methods(self, method):
        """All :class:`HinfSynLmi` factorization methods match closed-loop behavior."""
        P, n_y, n_u = _scherer1997_plant()
        _, N_ref, gamma_ref, _ = dkpy.HinfSynLmi(factorization_method="svd").synthesize(
            P, n_y, n_u
        )
        K, N, gamma, info = dkpy.HinfSynLmi(factorization_method=method).synthesize(
            P, n_y, n_u
        )

        assert K is not None and N is not None
        assert info["factorization_method"] == method
        assert np.isfinite(info["cond_M_left"]) and info["cond_M_left"] >= 1.0
        assert np.isfinite(info["cond_M_right"]) and info["cond_M_right"] >= 1.0
        np.testing.assert_allclose(gamma, gamma_ref, rtol=1e-6, atol=1e-6)
        assert np.max(np.real(control.poles(N))) < 0.0

        omega = np.logspace(-2, 2, 25)
        fr_ref = np.array([N_ref(1j * w) for w in omega])
        fr = np.array([N(1j * w) for w in omega])
        np.testing.assert_allclose(fr, fr_ref, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("method", _FACTORIZATION_METHODS)
    def test_hinf_syn_lmi_bisection_factorization_methods(self, method):
        """All :class:`HinfSynLmiBisection` methods match closed-loop behavior."""
        P, n_y, n_u = _scherer1997_plant()
        _, N_ref, gamma_ref, _ = dkpy.HinfSynLmiBisection(
            factorization_method="svd"
        ).synthesize(P, n_y, n_u)
        K, N, gamma, info = dkpy.HinfSynLmiBisection(
            factorization_method=method
        ).synthesize(P, n_y, n_u)

        assert K is not None and N is not None
        assert info["factorization_method"] == method
        assert np.isfinite(info["cond_M_left"]) and info["cond_M_left"] >= 1.0
        assert np.isfinite(info["cond_M_right"]) and info["cond_M_right"] >= 1.0
        np.testing.assert_allclose(gamma, gamma_ref, rtol=1e-4, atol=1e-4)
        assert np.max(np.real(control.poles(N))) < 0.0

        omega = np.logspace(-2, 2, 25)
        fr_ref = np.array([N_ref(1j * w) for w in omega])
        fr = np.array([N(1j * w) for w in omega])
        np.testing.assert_allclose(fr, fr_ref, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("method", _FACTORIZATION_METHODS)
    def test_hinf_syn_lmi_mimo_factorization_methods(self, method):
        """All factorization methods produce consistent MIMO closed-loop responses."""
        eg = dkpy.example_skogestad2006_p325()
        P, n_y, n_u = eg["P"], eg["n_y"], eg["n_u"]
        _, N_ref, gamma_ref, _ = dkpy.HinfSynLmi(factorization_method="svd").synthesize(
            P, n_y, n_u
        )
        K, N, gamma, info = dkpy.HinfSynLmi(factorization_method=method).synthesize(
            P, n_y, n_u
        )

        assert K is not None and N is not None
        assert info["factorization_method"] == method
        np.testing.assert_allclose(gamma, gamma_ref, rtol=1e-6, atol=1e-6)
        assert np.max(np.real(control.poles(N))) < 0.0

        omega = np.logspace(-2, 2, 20)
        fr_ref = np.array([N_ref(1j * w) for w in omega])
        fr = np.array([N(1j * w) for w in omega])
        np.testing.assert_allclose(fr, fr_ref, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("method", ("svd", "lu", "qr", "cholesky"))
    def test_hinf_syn_lmi_nonzero_d22(self, method):
        """Controller reconstruction handles nonzero ``D22`` across factorizations."""
        P_base, n_y, n_u = _scherer1997_plant()
        D_mod = P_base.D.copy()
        D_mod[-n_y:, -n_u:] = 0.25
        P = control.StateSpace(P_base.A, P_base.B, P_base.C, D_mod)

        _, _, gamma_exp, _ = control.hinfsyn(P, n_y, n_u)
        K, N, gamma, info = dkpy.HinfSynLmi(factorization_method=method).synthesize(
            P, n_y, n_u
        )

        assert K is not None and N is not None
        assert info["factorization_method"] == method
        np.testing.assert_allclose(gamma, gamma_exp, atol=1e-4)
        assert np.max(np.real(control.poles(N))) < 0.0

    def test_hinf_syn_lmi_bisection_nonzero_d22(self):
        """Bisection controller reconstruction handles nonzero ``D22``."""
        P_base, n_y, n_u = _scherer1997_plant()
        D_mod = P_base.D.copy()
        D_mod[-n_y:, -n_u:] = 0.25
        P = control.StateSpace(P_base.A, P_base.B, P_base.C, D_mod)

        _, _, gamma_exp, _ = control.hinfsyn(P, n_y, n_u)
        K, N, gamma, info = dkpy.HinfSynLmiBisection(
            factorization_method="qr"
        ).synthesize(P, n_y, n_u)

        assert K is not None and N is not None
        assert info["factorization_method"] == "qr"
        np.testing.assert_allclose(gamma, gamma_exp, atol=1e-3)
        assert np.max(np.real(control.poles(N))) < 0.0

    def test_invalid_factorization_method_raises(self):
        """Unsupported factorization method raises ``ValueError``."""
        with pytest.raises(ValueError, match="factorization_method"):
            dkpy.HinfSynLmi(factorization_method="invalid")
        with pytest.raises(ValueError, match="factorization_method"):
            dkpy.HinfSynLmiBisection(factorization_method="SVD")
        with pytest.raises(ValueError, match="factorization_method"):
            _split_change_of_variables(np.eye(2), 2.0 * np.eye(2), method="unknown")
        synth = dkpy.HinfSynLmi()
        synth.factorization_method = "bad"
        P, n_y, n_u = _scherer1997_plant()
        with pytest.raises(ValueError, match="factorization_method"):
            synth.synthesize(P, n_y, n_u)
