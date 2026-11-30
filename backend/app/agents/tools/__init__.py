"""The Evidence Agent's tool surface: six fixed, read-only, tenant-scoped tools.

``registry.TOOLS`` is the complete list, ``executor.ToolExecutor`` is the only way to run them, and
``context.ToolContext`` carries the identity the *server* injected. See docs/09 section 4.
"""
