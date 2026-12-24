"""Enumerate the declared finite location/price grid."""

import itertools


def enumerate_policies(candidates, prices, max_sites=2):
    yield {}
    for count in range(1, min(max_sites, len(candidates)) + 1):
        for sites in itertools.combinations(candidates, count):
            for amounts in itertools.product(prices, repeat=count):
                yield dict(zip(sites, amounts))
