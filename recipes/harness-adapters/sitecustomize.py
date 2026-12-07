"""Auto-register the Darkwing Harbor seam in OpenEnv subprocesses when PYTHONPATH includes this directory."""

try:
    from darkwing.integrations.harbor_agent import register_openenv_seam

    register_openenv_seam()
except Exception:
    pass
