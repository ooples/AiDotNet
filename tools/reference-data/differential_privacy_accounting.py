"""Reference values for DifferentialPrivacyReferenceTests.

Needs dp-accounting (Google, Apache-2.0) and mpmath; opacus (Meta, Apache-2.0) is optional. Prints C# InlineData rows.
"""
import mpmath as mp
import dp_accounting
from dp_accounting import dp_event
from dp_accounting.pld import accountant as pld_accountant
from dp_accounting.pld import common
from dp_accounting.rdp import RdpAccountant

mp.mp.dps = 40

CALIBRATIONS = [(0.01, 1e-5), (0.1, 1e-6), (0.5, 1e-5), (1.0, 1e-5), (1.0, 1e-9), (3.0, 1e-5), (8.0, 1e-6), (50.0, 1e-5)]
COMPOSITIONS = [(1.0, 1, 1e-5), (1.0, 10, 1e-5), (4.0, 100, 1e-5), (3.7303, 3, 1e-6), (20.0, 5000, 1e-7), (0.5, 1, 1e-5)]
SHUFFLES = [(0.5, 10_000, 1e-6), (1.0, 100_000, 1e-6), (2.0, 1_000_000, 1e-8), (4.0, 1_000_000, 1e-6)]


def exact_multiplier(eps, delta):
    """Balle and Wang 2018, Theorem 8, solved in 40 digits."""
    eps, delta = mp.mpf(eps), mp.mpf(delta)
    phi = lambda x: mp.erfc(-x / mp.sqrt(2)) / 2
    f = lambda z: phi(1 / (2 * z) - eps * z) - mp.e ** eps * phi(-1 / (2 * z) - eps * z) - delta
    low, high = mp.mpf("1e-3"), mp.mpf("1e5")
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if f(middle) > 0 else (low, middle)
    return high


print("// epsilon, delta, noise multiplier (40 digits)   | dp-accounting")
for eps, delta in CALIBRATIONS:
    google = pld_accountant.get_smallest_gaussian_noise(common.DifferentialPrivacyParameters(eps, delta), 1, 1.0)
    print(f"[InlineData({eps!r}, {delta!r}, {mp.nstr(exact_multiplier(eps, delta), 15)})] // {google!r}")

print("// noise multiplier, rounds, delta, epsilon by dp-accounting's RDP accountant | opacus")
for z, rounds, delta in COMPOSITIONS:
    accountant = RdpAccountant(neighboring_relation=dp_accounting.NeighboringRelation.ADD_OR_REMOVE_ONE)
    accountant.compose(dp_event.GaussianDpEvent(z), rounds)
    try:
        from opacus.accountants import RDPAccountant
        o = RDPAccountant()
        o.history = [(z, 1.0, rounds)]
        opacus = o.get_epsilon(delta)
    except ImportError:
        opacus = None
    print(f"[InlineData({z!r}, {rounds}, {delta!r}, {accountant.get_epsilon(delta)!r})] // {opacus!r}")

print("// local epsilon, clients, delta, central epsilon (Feldman, McMillan, Talwar 2021, Theorem 3.1)")
for e0, n, delta in SHUFFLES:
    e = mp.e ** mp.mpf(e0)
    assert e0 <= mp.log(n / (16 * mp.log(2 / mp.mpf(delta))))
    eps = mp.log(1 + (e - 1) / (e + 1) * (8 * mp.sqrt(e * mp.log(4 / mp.mpf(delta))) / mp.sqrt(n) + 8 * e / n))
    print(f"[InlineData({e0!r}, {n}, {delta!r}, {mp.nstr(eps, 15)})]")
