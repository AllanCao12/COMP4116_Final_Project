"""Small analytical checks independent of archived Ottawa results."""

import unittest

import networkx as nx
import numpy as np

from traffic.assignment import assign_traffic
from traffic.model import Demand, Network, Road


def two_routes():
    roads = [Road("a", "o", "a", "highway", 10, 1000, True),
             Road("a_exit", "a", "d", "connector", 1, 1000),
             Road("b", "o", "b", "arterial", 10, 1000),
             Road("b_exit", "b", "d", "connector", 1, 1000)]
    graph = nx.DiGraph()
    for index, road in enumerate(roads):
        graph.add_edge(road.source, road.target, index=index)
    return Network(graph, roads, [Demand("o", "d", 2000)])


class CoreChecks(unittest.TestCase):
    def test_known_symmetric_equilibrium(self):
        result = assign_traffic(two_routes())
        self.assertTrue(result.converged)
        np.testing.assert_allclose(result.flows, [1000] * 4, atol=1e-4)
        self.assertAlmostEqual(float(result.travel_minutes[:2].sum()), 12.65, places=6)

    def test_toll_response_and_equal_generalized_cost(self):
        result = assign_traffic(two_routes(), {"a": 1})
        self.assertTrue(result.converged)
        self.assertLess(result.flows[0], 1000)
        self.assertGreater(result.flows[2], 1000)
        self.assertAlmostEqual(float(result.travel_minutes[:2].sum()) + 3,
                               float(result.travel_minutes[2:].sum()), places=5)

    def test_nonnegative_flows_conserve_every_nodes_demand(self):
        network = two_routes()
        result = assign_traffic(network, {"a": 1})
        self.assertTrue(np.all(result.flows >= 0))
        for node in network.graph:
            actual = sum(flow * ((road.source == node) - (road.target == node))
                         for road, flow in zip(network.roads, result.flows))
            expected = sum(d.vehicles_per_hour * ((d.origin == node) - (d.destination == node))
                           for d in network.demand)
            self.assertAlmostEqual(actual, expected, places=6)


if __name__ == "__main__":
    unittest.main()
