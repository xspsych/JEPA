"""NAVSIM submission entry with image loading restricted to the four history frames."""
from dataclasses import asdict, replace

from navhard_semantic_planner import QinMengSemanticAgent


class CameraHistoryAgent(QinMengSemanticAgent):
    def get_sensor_config(self):
        config = super().get_sensor_config()
        # NAVSIM requests the sensor configuration before it initializes the model.
        history = list(range(int(self._load_cfg()["data"]["num_history_image_frames"])))
        return replace(config, **{key: history for key,value in asdict(config).items() if value is True})
