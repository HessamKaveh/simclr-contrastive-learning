"""sensoraug: camera corruptions for training and stress-testing robot vision models.

    from sensoraug import SensorAugment, stress_test, corrupt
    tf = SensorAugment(p=0.5)                         # training-time augmentation (torchvision-compatible)
    y = corrupt(image, "low_light", severity=3)       # one corruption, any image size
    print(stress_test(predict, images, labels))       # accuracy under 7 corruptions x 3 severities

For a frozen encoder (DINOv2, CLIP), `SensorAdapter` learns from unlabelled images to undo the damage in
embedding space, so heads trained on clean embeddings keep working (see the README, part 2).
"""
from .corruptions import ALL, HELDOUT, SENSOR
from .corruptions import apply as corrupt
from .corruptions import random_sensor
from .stress import stress_test
from .transforms import SensorAugment

__version__ = "2.0.0"
__all__ = ["SensorAugment", "stress_test", "corrupt", "random_sensor", "SensorAdapter", "load_encoder",
           "SENSOR", "HELDOUT", "ALL"]


def __getattr__(name):  # torch-dependent parts are imported lazily
    if name == "SensorAdapter":
        from .adapter import SensorAdapter
        return SensorAdapter
    if name == "load_encoder":
        from .encoders import load_encoder
        return load_encoder
    raise AttributeError(name)
