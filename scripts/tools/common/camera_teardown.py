"""Release Isaac camera annotators while physics views are still valid."""


def detach_camera_annotators(env):
    """Isaac Lab / Sim 5.1 teardown: detach before rigid-body callbacks die.

    TiledCamera.__del__ otherwise detaches during clear_all_callbacks, after the
    scene's physics views have died, and Sim's weakref prim-deletion callback can
    abort the process. All data/video writers have finished before this is called.
    """
    from isaaclab.sensors import TiledCamera

    cameras = []
    for sensor in env.scene.sensors.values():
        for candidate in (sensor, getattr(sensor, "camera", None)):
            if isinstance(candidate, TiledCamera) and all(candidate is not old for old in cameras):
                cameras.append(candidate)
    for camera in cameras:
        for annotator in camera._annotators.values():
            annotator.detach(camera.render_product_paths)
        camera._annotators.clear()
    print(f"[CameraTeardown] Detached {len(cameras)} tiled cameras before scene destruction", flush=True)
