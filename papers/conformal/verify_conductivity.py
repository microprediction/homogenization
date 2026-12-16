"""Pooled coverage for two network sizes in the Gaussian limit. No simulation."""
from math import erf, exp, inf, log, pi, sqrt

from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betaincc


def G(z):
    return erf(z / sqrt(2))


def main():
    p, target, ratio = 0.05, 0.95, 10
    a = ratio ** (-3 / 2)
    n, k = 999, 950
    print(f"3D, sides L and {ratio}L, shares {p:.0%} and {1-p:.0%}, SD ratio {1/a:.5f}")
    print(f"target {target:.0%}, calibration n={n}, rank {k} of {n+1}")
    assert k / (n + 1) == target

    def average(u, v):
        return p * u + (1 - p) * v

    # r is the conditional SD. z is an absolute residual in units of that SD.
    # Return the pooled CDF at the test score for the specified rule.
    def percentile(rule, r, z):
        if rule == "raw":
            return average(G(r*z), G(r*z/a))
        if rule == "scaled":
            return G(z)
        return average(G(sqrt(max(0, z*z + 2*log(r)))),
                       G(sqrt(max(0, z*z + 2*log(r/a)))))

    def finite(rule, r):
        # Given the test score, count calibration scores below it.
        def integrand(z):
            u = percentile(rule, r, z)
            return sqrt(2/pi) * exp(-z*z/2) * betaincc(k, n+1-k, u)

        value, err = quad(integrand, 0, inf, epsabs=1e-11, epsrel=1e-11, limit=200)
        assert err < 1e-9
        return value

    z95 = brentq(lambda z: G(z) - target, 0, 8)
    reference = average(z95, a*z95)
    print("rule      population by side and pooled       mean half-width   saving    finite by side and pooled")
    for rule in ("raw", "scaled", "density"):
        u, v = [brentq(lambda z: percentile(rule, r, z) - target, 0, 8) for r in (1, a)]
        width = average(u, a*v)
        small, large = finite(rule, 1), finite(rule, a)
        print(f"{rule:8} {G(u):7.2%} {G(v):7.2%} {average(G(u), G(v)):7.2%}"
              f"          {width:.6f}        {1-width/reference:6.2%}"
              f"    {small:7.2%} {large:7.2%} {average(small, large):7.2%}")
        assert abs(average(G(u), G(v)) - target) < 1e-10
        assert abs(average(small, large) - target) < 1e-9
        if rule == "raw":
            assert abs(u - a*v) < 1e-10 and abs(G(u) - 0.07285412) < 1e-7
        elif rule == "scaled":
            assert max(abs(u-z95), abs(v-z95), abs(small-target), abs(large-target)) < 1e-9
        else:
            assert abs(v*v - u*u - 3*log(ratio)) < 1e-10
            assert abs(G(u) - 0.1594155) < 1e-6

    cutoff = 1 - target / G(sqrt(3*log(ratio)))
    print(f"Critical small-specimen share {cutoff:.4%}. At 4% the density rule covers 0% of that group.")
    assert 0.04 < cutoff < p
    print("PASS")


if __name__ == "__main__":
    main()
