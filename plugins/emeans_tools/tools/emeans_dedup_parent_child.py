from typing import Literal

import tools.emeans_dedup as base


class EmeansDedupParentChild(base.EmeansDedup):
    kind: Literal["general", "parent_child"] = "parent_child"
