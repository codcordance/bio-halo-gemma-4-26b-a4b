"""Task records and their public/private separation.

``public_view`` is the only path from a task to an observation.  A test asserts that no
reference solution, split label, scaffold id, cluster id or underpowered flag appears
anywhere in a serialized public view, over the entire shipped task set.
"""

from biosynthleadenv.tasks.records import (
    MODE_DESIGN,
    MODE_FIXED_TARGET,
    PrivateTask,
    PublicTask,
    ReferenceSolution,
    TaskRecord,
    public_view,
)
from biosynthleadenv.tasks.store import (
    TaskStoreError,
    load_tasks,
    read_task,
    write_tasks,
)

__all__ = [
    "MODE_DESIGN",
    "MODE_FIXED_TARGET",
    "PrivateTask",
    "PublicTask",
    "ReferenceSolution",
    "TaskRecord",
    "TaskStoreError",
    "load_tasks",
    "public_view",
    "read_task",
    "write_tasks",
]
