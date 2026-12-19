"""Configuration for UMI XENSE tactile sensor (camera spawned under link, no pre-existing Camera prim)."""

from isaaclab.utils import configclass

from .gelsight_sensor_cfg import GelSightSensorCfg
from .xense_sensor import XenseSensor


@configclass
class XenseSensorCfg(GelSightSensorCfg):
    """XENSE sensor config. Same as GelSight but uses XenseSensor which spawns the camera under the link prim."""

    class_type: type = XenseSensor

    align_pad_collision: bool = False
    """Align the depth range to the UMI pad collision faces."""
