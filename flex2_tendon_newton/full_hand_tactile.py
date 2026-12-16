"""Native Newton 1.9 SensorTactile readout for all Flex2 skin modules."""
import numpy as np
from newton.sensors import SensorTactile

from tactile_skin import load_full_hand_pads


class FullHandTactile:
    def __init__(self, model, pipeline, names, pairs):
        pads = load_full_hand_pads()
        if len(names) != len(pads) or set(names) != set(pads):
            raise ValueError("Expected all Flex2 tactile modules exactly once")
        self.sensors = []
        self.slices = {}
        start = 0
        for name, (shape, counterpart) in zip(names, pairs, strict=True):
            pad = pads[name]
            # The CAD-derived top passes through the nominal taxel center. Limit
            # its reference projection to the front of the 1.5 mm skin.
            sensor = SensorTactile(model, pipeline, [shape], pad.points, pad.normals,
                                   counterpart_shapes=[counterpart], reference_search=0.0005)
            if sensor.counterpart_indices != [[counterpart]] or not np.all(sensor._reference_valid.numpy() == 1):
                raise ValueError(f"{name}: incomplete tactile references or collision pair")
            self.sensors.append(sensor)
            end = start + len(pad.points)
            self.slices[name] = (start, end)
            start = end

    def read(self, state):
        for sensor in self.sensors:
            sensor.update(state)
        depth = np.concatenate([sensor.deformation.numpy()[0] for sensor in self.sensors])
        status = np.concatenate([sensor.status.numpy()[0] for sensor in self.sensors])
        return depth, status
