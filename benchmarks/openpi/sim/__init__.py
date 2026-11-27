"""OpenPI policy execution and evaluation in Isaac Sim."""

import sys
import traceback


def close_simulation_resources(env, simulation_app):
    """Preserve fatal errors when Kit exits the interpreter during shutdown."""
    if isinstance(sys.exc_info()[1], Exception):
        traceback.print_exc()
        simulation_app.app.post_quit(1)
    try:
        if env is not None:
            from scripts.tools.common.camera_teardown import detach_camera_annotators

            detach_camera_annotators(env)
            env.close()
    except Exception:
        traceback.print_exc()
        simulation_app.app.post_quit(1)
        raise
    finally:
        simulation_app.close()
