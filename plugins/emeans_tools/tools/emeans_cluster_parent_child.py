from typing import Literal

import tools.emeans_cluster as base


class EmeansClusterParentChild(base.EmeansCluster):
    kind: Literal["general", "parent_child"] = "parent_child"
