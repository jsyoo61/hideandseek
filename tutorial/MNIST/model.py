import logging

import torch.nn as nn
import torchvision

log = logging.getLogger(__name__)

# %%
def Resnet(version=18, pretrained=False, progress=True, info=None):
    if info is None:
        input_shape=None
        in_channels=3
        n_classes=10
    else:
        input_shape = info['input_shape']
        in_channels = info['in_channels']
        n_classes = info['n_classes']

    log.info(f'input_shape: {input_shape}')
    allowed_version = [18, 34, 50, 101, 152]
    assert int(version) in allowed_version, f'version must be one of: {allowed_version}'

    resnet_fn = getattr(torchvision.models, f'resnet{version}')
    weights_enum = getattr(torchvision.models, f'ResNet{version}_Weights')
    weights = weights_enum.DEFAULT if pretrained else None
    model = resnet_fn(weights=weights, progress=progress)

    if in_channels != 3:
        model.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=model.conv1.out_channels, kernel_size=model.conv1.kernel_size,
                stride=model.conv1.stride, padding=model.conv1.padding, bias=model.conv1.bias is not None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model
