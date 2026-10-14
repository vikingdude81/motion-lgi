"""
ZMQ Entropy Backbone: Distributed noise for the cluster.

Architecture:
    Hub (Threadripper/5090):
        - PUB socket: broadcasts shaped entropy packets at ~1kHz
        - PULL socket: receives ξ feedback from nodes

    Nodes (3060/4070/A2000):
        - SUB socket: receives zone-specific entropy
        - PUSH socket: sends local ξ reports to hub

Key design decisions:
    1. Hub broadcasts PRE-SHAPED entropy (thermal gradient baked in)
    2. Nodes subscribe to their zone topic: b"CORE", b"MID", b"EDGE"
    3. Each packet has a monotonic counter for temporal alignment
    4. Separate feedback channel (PUSH/PULL) for thermostat reports

Bandwidth: 64x64x3 float32 @ 1kHz = ~48 MB/s per zone
Your Intel I350-T2 NICs handle this easily.

Stage 5 of the research plan.
"""

import zmq
import numpy as np
import struct
import time
import threading
from typing import Optional, Callable
from dataclasses import dataclass

from src.entropy.qrng_source import EntropySource, PRNGSource, QRNGJsonSource
from src.entropy.thermal_gradient import ThermalGradient, ThermalGradientConfig


@dataclass
class BackboneConfig:
    """Configuration for the ZMQ entropy backbone."""
    # Network
    pub_port: int = 5555            # Entropy broadcast port
    feedback_port: int = 5556       # ξ feedback port
    hub_address: str = "0.0.0.0"    # Hub bind address
    # Entropy
    field_shape: tuple = (64, 64, 3)  # 3D entropy field for Hopfions
    broadcast_hz: int = 1000        # Broadcast frequency
    # Packet
    packet_dtype: np.dtype = np.float32


class EntropyPacket:
    """
    Versioned entropy packet with temporal alignment.
    
    Format: [counter: uint64][timestamp: float64][data: float32[...]]
    
    The counter is monotonic — when trajectories hand off between nodes,
    the receiving node verifies it's applying entropy from the correct
    temporal window.
    """
    HEADER_SIZE = 16  # 8 bytes counter + 8 bytes timestamp

    def __init__(self, counter: int, data: np.ndarray, timestamp: float = None):
        self.counter = counter
        self.data = data
        self.timestamp = timestamp or time.time()

    def serialize(self) -> bytes:
        header = struct.pack('Qd', self.counter, self.timestamp)
        return header + self.data.tobytes()

    @classmethod
    def deserialize(cls, raw: bytes, shape: tuple,
                    dtype=np.float32) -> 'EntropyPacket':
        counter, timestamp = struct.unpack('Qd', raw[:cls.HEADER_SIZE])
        data = np.frombuffer(
            raw[cls.HEADER_SIZE:], dtype=dtype
        ).reshape(shape)
        return cls(counter=counter, data=data, timestamp=timestamp)


class EntropyHub:
    """
    The entropy broadcast hub — runs on the Threadripper/5090 node.
    
    Responsibilities:
        1. Generate raw entropy (QRNG or PRNG)
        2. Apply thermal gradient (shape noise per zone)
        3. Broadcast versioned packets via ZMQ PUB
        4. Receive ξ feedback via ZMQ PULL
        5. Adjust thermal gradient (meta-thermostat)
    """

    def __init__(self, config: BackboneConfig = None,
                 entropy_source: EntropySource = None,
                 gradient: ThermalGradient = None):
        self.config = config or BackboneConfig()
        self.entropy_source = entropy_source or PRNGSource(seed=42)
        self.gradient = gradient or ThermalGradient()

        self._counter = 0
        self._running = False
        self._pub_thread = None
        self._feedback_thread = None

        # ZMQ context
        self._ctx = zmq.Context()

        # Stats
        self._packets_sent = 0
        self._feedback_received = 0

    def start(self):
        """Start the entropy broadcast and feedback listener."""
        self._running = True

        # PUB socket for entropy broadcast
        self._pub_socket = self._ctx.socket(zmq.PUB)
        self._pub_socket.bind(
            f"tcp://{self.config.hub_address}:{self.config.pub_port}"
        )
        # Set high water mark to drop old packets rather than queue
        self._pub_socket.setsockopt(zmq.SNDHWM, 10)

        # PULL socket for ξ feedback
        self._feedback_socket = self._ctx.socket(zmq.PULL)
        self._feedback_socket.bind(
            f"tcp://{self.config.hub_address}:{self.config.feedback_port}"
        )

        # Start broadcast thread
        self._pub_thread = threading.Thread(
            target=self._broadcast_loop, daemon=True
        )
        self._pub_thread.start()

        # Start feedback thread
        self._feedback_thread = threading.Thread(
            target=self._feedback_loop, daemon=True
        )
        self._feedback_thread.start()

        print(f"[HUB] Entropy backbone started")
        print(f"  PUB: tcp://*:{self.config.pub_port}")
        print(f"  PULL: tcp://*:{self.config.feedback_port}")
        print(f"  Source: {self.entropy_source.name()}")
        print(f"  Field shape: {self.config.field_shape}")
        print(f"  Rate: {self.config.broadcast_hz} Hz")

    def stop(self):
        """Stop the backbone."""
        self._running = False
        if self._pub_thread:
            self._pub_thread.join(timeout=2)
        if self._feedback_thread:
            self._feedback_thread.join(timeout=2)
        self._pub_socket.close()
        self._feedback_socket.close()
        print(f"[HUB] Stopped. Sent {self._packets_sent} packets, "
              f"received {self._feedback_received} feedback reports.")

    def _broadcast_loop(self):
        """Main broadcast loop — runs at configured Hz."""
        interval = 1.0 / self.config.broadcast_hz
        zones = ["CORE", "MID", "EDGE"]

        while self._running:
            start = time.monotonic()

            # Generate raw entropy
            raw = self.entropy_source.generate(self.config.field_shape)

            # Shape for each zone and broadcast
            for zone in zones:
                # Apply thermal gradient
                # Find a representative node for this zone
                zone_nodes = [
                    nid for nid, z in self.gradient.topology.items()
                    if z.name == zone
                ]
                if zone_nodes:
                    shaped = self.gradient.shape_entropy(raw.copy(), zone_nodes[0])
                else:
                    shaped = raw * 0.1  # Default fallback

                # Create versioned packet
                packet = EntropyPacket(
                    counter=self._counter,
                    data=shaped.astype(self.config.packet_dtype),
                )

                # Broadcast with zone topic prefix
                topic = zone.encode().ljust(5)  # b"CORE " or b"MID  " etc
                self._pub_socket.send(topic + packet.serialize(), zmq.NOBLOCK)

            self._counter += 1
            self._packets_sent += 1

            # Periodically adjust thermal gradient
            if self._counter % 100 == 0:
                self.gradient.adjust_gradient()

            # Sleep to maintain target frequency
            elapsed = time.monotonic() - start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _feedback_loop(self):
        """Receive ξ reports from nodes."""
        while self._running:
            try:
                msg = self._feedback_socket.recv(zmq.NOBLOCK)
                # Feedback format: [node_id(32 bytes)][xi(float64)]
                node_id = msg[:32].decode().strip('\x00')
                xi_value = struct.unpack('d', msg[32:40])[0]
                self.gradient.receive_xi_report(node_id, xi_value)
                self._feedback_received += 1
            except zmq.Again:
                time.sleep(0.01)  # No feedback available, short sleep


class EntropySubscriber:
    """
    Entropy subscriber — runs on each cluster node.
    
    Subscribes to zone-specific entropy and feeds it into
    the local SDE solver's noise source.
    """

    def __init__(self, hub_address: str = "localhost",
                 config: BackboneConfig = None,
                 zone: str = "MID",
                 node_id: str = "unknown"):
        self.config = config or BackboneConfig()
        self.hub_address = hub_address
        self.zone = zone
        self.node_id = node_id

        self._running = False
        self._latest_packet: Optional[EntropyPacket] = None
        self._packets_received = 0

        self._ctx = zmq.Context()

    def start(self):
        """Start receiving entropy."""
        self._running = True

        # SUB socket — subscribe to our zone
        self._sub_socket = self._ctx.socket(zmq.SUB)
        self._sub_socket.connect(
            f"tcp://{self.hub_address}:{self.config.pub_port}"
        )
        topic = self.zone.encode().ljust(5)
        self._sub_socket.setsockopt(zmq.SUBSCRIBE, topic)
        # Only keep latest packet
        self._sub_socket.setsockopt(zmq.RCVHWM, 1)
        self._sub_socket.setsockopt(zmq.CONFLATE, 1)

        # PUSH socket for ξ feedback
        self._push_socket = self._ctx.socket(zmq.PUSH)
        self._push_socket.connect(
            f"tcp://{self.hub_address}:{self.config.feedback_port}"
        )

        # Receive thread
        self._recv_thread = threading.Thread(
            target=self._receive_loop, daemon=True
        )
        self._recv_thread.start()

        print(f"[{self.node_id}] Subscribed to zone {self.zone} "
              f"from {self.hub_address}")

    def stop(self):
        self._running = False
        if self._recv_thread:
            self._recv_thread.join(timeout=2)
        self._sub_socket.close()
        self._push_socket.close()

    def _receive_loop(self):
        """Continuously receive entropy packets."""
        while self._running:
            try:
                raw = self._sub_socket.recv(zmq.NOBLOCK)
                # Strip 5-byte topic prefix
                data = raw[5:]
                self._latest_packet = EntropyPacket.deserialize(
                    data, self.config.field_shape, self.config.packet_dtype
                )
                self._packets_received += 1
            except zmq.Again:
                time.sleep(0.0005)  # 0.5ms sleep

    def get_entropy(self) -> Optional[np.ndarray]:
        """
        Get the latest entropy field.
        
        Returns None if no packet received yet.
        The SDE solver calls this to get noise for the current step.
        """
        if self._latest_packet is not None:
            return self._latest_packet.data
        return None

    def get_packet_counter(self) -> int:
        """Get the counter of the latest packet (for temporal alignment)."""
        if self._latest_packet is not None:
            return self._latest_packet.counter
        return -1

    def report_xi(self, xi_value: float):
        """
        Send local thermostat ξ back to the hub.
        
        Called periodically by the node's SDE solver.
        """
        node_bytes = self.node_id.encode().ljust(32, b'\x00')[:32]
        xi_bytes = struct.pack('d', xi_value)
        try:
            self._push_socket.send(node_bytes + xi_bytes, zmq.NOBLOCK)
        except zmq.Again:
            pass  # Drop if can't send — feedback is best-effort


# =============================================================================
# CLI for testing
# =============================================================================

def run_hub_demo(entropy_source: EntropySource = None):
    """Run the entropy hub for testing."""
    hub = EntropyHub(entropy_source=entropy_source)
    hub.start()
    try:
        while True:
            time.sleep(5)
            status = hub.gradient.get_status()
            print(f"\n[HUB] Status: packets={hub._packets_sent}, "
                  f"T_core={status['T_core_effective']:.3f}")
            for nid, info in status['node_temperatures'].items():
                xi = status['node_xi_reports'].get(nid, 'N/A')
                print(f"  {nid}: T={info['temperature']:.4f}, "
                      f"σ={info['sigma']:.4f}, ξ={xi}")
    except KeyboardInterrupt:
        hub.stop()


def run_node_demo(hub_address: str = "localhost", zone: str = "MID",
                  node_id: str = "test-node"):
    """Run a subscriber node for testing."""
    sub = EntropySubscriber(
        hub_address=hub_address, zone=zone, node_id=node_id
    )
    sub.start()
    try:
        while True:
            time.sleep(1)
            entropy = sub.get_entropy()
            if entropy is not None:
                counter = sub.get_packet_counter()
                print(f"[{node_id}] Packet #{counter}: "
                      f"mean={entropy.mean():.4f}, "
                      f"std={entropy.std():.4f}, "
                      f"shape={entropy.shape}")
                # Simulate ξ feedback
                fake_xi = float(np.random.normal(0.5, 0.1))
                sub.report_xi(fake_xi)
            else:
                print(f"[{node_id}] Waiting for entropy...")
    except KeyboardInterrupt:
        sub.stop()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ZMQ Entropy Backbone")
    parser.add_argument("--mode", choices=["hub", "node"], required=True)
    parser.add_argument("--hub-address", default="localhost")
    parser.add_argument("--zone", default="MID", choices=["CORE", "MID", "EDGE"])
    parser.add_argument("--node-id", default="test-node")
    parser.add_argument("--source", default="prng",
                        choices=["prng", "qrng_json"],
                        help="Entropy source for hub")
    parser.add_argument("--qrng-glob", default=None,
                        help="Glob pattern for QRNG JSON stream files")
    args = parser.parse_args()

    if args.mode == "hub":
        if args.source == "qrng_json" and args.qrng_glob:
            source = QRNGJsonSource(args.qrng_glob)
        else:
            source = PRNGSource(seed=42)
        run_hub_demo(entropy_source=source)
    else:
        run_node_demo(args.hub_address, args.zone, args.node_id)
