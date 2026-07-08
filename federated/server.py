"""
AAROGYA-DHRUVA Federated Learning Server
===========================================
Coordinates privacy-preserving global updates across PHC edge servers.
Uses Flower (flwr) FedAvg strategy to aggregate model weights.
"""

from __future__ import annotations

import logging
import flwr as fl

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("federated-server")


def start_fl_server(server_address: str = "0.0.0.0:8080", rounds: int = 3) -> None:
    """Start the Flower federated learning server."""
    logger.info("Initializing Aarogya-Dhruva Federated Learning Server...")
    logger.info("Using Federated Averaging (FedAvg) strategy.")
    
    # Configure strategy
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,             # Sample 100% of available clients for training
        fraction_evaluate=1.0,        # Sample 100% of available clients for evaluation
        min_fit_clients=2,            # Minimum clients to train
        min_evaluate_clients=2,       # Minimum clients to evaluate
        min_available_clients=2,      # Wait for at least 2 clients to be connected
    )
    
    logger.info("Starting server on %s with %d rounds of training...", server_address, rounds)
    
    # Start Flower server
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Aarogya-Dhruva Federated Learning Server")
    parser.add_argument("--port", type=int, default=8080, help="Port to run server on")
    parser.add_argument("--rounds", type=int, default=3, help="Number of FL rounds")
    args = parser.parse_args()
    
    start_fl_server(server_address=f"0.0.0.0:{args.port}", rounds=args.rounds)