import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH.parent / "plugins" / "emeans_diversity"))
# The sidecar's CPU and GPU functions (emeans-core based) for the gpu_dedup / gpu_recall tests.
sys.path.insert(0, str(BENCH.parent / "emeans-server" / "src"))
