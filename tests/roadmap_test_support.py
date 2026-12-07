"""Load real ROADMAP logic with external transports replaced for unit tests."""

import importlib.util
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

# Import the scientific stack before patch.dict restores sys.modules. Removing
# freshly imported NumPy extension modules can prevent later tests reloading them.
from pse.gp import Gp


def load_broker_worker():
    transport_names = (
        'aio_pika', 'roadmap_broker_client',
        'roadmap_broker_client.connection', 'roadmap_broker_client.consumer',
        'roadmap_broker_client.envelope', 'roadmap_broker_client.publisher',
        'roadmap_broker_client.topology', 'roadmap_broker_client.topics',
    )
    path = Path(__file__).resolve().parents[1] / 'pse/roadmap/broker_worker.py'
    spec = importlib.util.spec_from_file_location('_test_real_broker_worker', path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: MagicMock() for name in transport_names}):
        spec.loader.exec_module(module)
    return module
