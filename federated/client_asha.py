"""
AAROGYA-DHRUVA Federated Learning Client
===========================================
ASHA / PHC Node client using Flower (flwr) to train models on local data.
Ensures zero exposure of patient vitals/images outside local premises.
"""

from __future__ import annotations

import os
import logging
from typing import Dict, List, Tuple
import flwr as fl
import numpy as np

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("federated-client")


class AshaFlowerClient(fl.client.NumPyClient):
    """Flower client representing an ASHA worker node."""

    def __init__(self, node_id: str, local_data_path: str):
        self.node_id = node_id
        self.local_data_path = local_data_path
        # Scaffold dummy parameters representing model weights
        self.parameters = [np.random.randn(3, 3) for _ in range(2)]
        logger.info("Client %s initialized with data path %s", node_id, local_data_path)

    def get_parameters(self, config: Dict[str, fl.common.Scalar]) -> List[np.ndarray]:
        logger.info("[Client %s] Get parameters requested", self.node_id)
        return self.parameters

    def fit(
        self, parameters: List[np.ndarray], config: Dict[str, fl.common.Scalar]
    ) -> Tuple[List[np.ndarray], int, Dict[str, fl.common.Scalar]]:
        logger.info("[Client %s] Fitting weights on local dataset...", self.node_id)
        
        # Simulate local training rounds
        self.parameters = [p + 0.01 * np.random.randn(*p.shape) for p in parameters]
        num_examples = 100  # Local sample count
        metrics = {"loss": 0.25, "accuracy": 0.92}
        
        logger.info("[Client %s] Local training complete. Loss: 0.25", self.node_id)
        return self.parameters, num_examples, metrics

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict[str, fl.common.Scalar]
    ) -> Tuple[float, int, Dict[str, fl.common.Scalar]]:
        logger.info("[Client %s] Evaluating global weights...", self.node_id)
        
        loss = 0.28
        num_examples = 20
        metrics = {"accuracy": 0.90}
        
        logger.info("[Client %s] Evaluation complete. Accuracy: 90%%", self.node_id)
        return loss, num_examples, metrics


def start_fl_client(server_address: str, node_id: str, data_path: str) -> None:
    """Start the Flower client and connect to the server."""
    client = AshaFlowerClient(node_id, data_path)
    logger.info("Connecting client %s to FL server at %s...", node_id, server_address)
    fl.client.start_numpy_client(server_address=server_address, client=client)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Aarogya-Dhruva FL Client")
    parser.add_argument("--server", type=str, default="localhost:8080", help="FL Server IP:Port")
    parser.add_argument("--node-id", type=str, default="phc-kolar-01", help="Unique client node ID")
    parser.add_argument("--data-path", type=str, default="./data/local_vitals.json", help="Path to local data")
    args = parser.parse_args()
    
    start_fl_client(args.server, args.node_id, args.data_path)