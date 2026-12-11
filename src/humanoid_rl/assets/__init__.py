"""Robot models."""

# mjlab first. Importing mjlab registers this repo's tasks, which import these asset modules. Were an
# asset module the first to import mjlab, the tasks would get it half-initialized (a circular import,
# which mjlab reports as "Failed to load task package"). This file runs before any asset module, so
# here mjlab, and the tasks with it, finish loading before any asset module starts.
import mjlab  # noqa: F401
