"""Lazy model loader — loads once, caches in memory."""
import os
import torch

_cache = {}


def get_model(name: str):
    if name in _cache:
        return _cache[name]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if name == "erfnet":
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../models/erfnet"))
        from erfnet import ERFNet
        model = ERFNet(num_classes=5).to(device)
        weight_path = os.path.join(os.path.dirname(__file__), "../../weights/erfnet.pth")
        if os.path.exists(weight_path):
            state = torch.load(weight_path, map_location=device, weights_only=False)
            state = {k.replace("conv3x1d", "conv3x1_d").replace("conv1x3d", "conv1x3_d"): v
                     for k, v in state.items()}
            model.load_state_dict(state, strict=False)
        model.eval()
        _cache[name] = (model, device)

    elif name == "polylane":
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../models/polylane"))
        from polylane import PolyLaneNet
        model = PolyLaneNet(num_lanes=4, num_points=5).to(device)
        weight_path = os.path.join(os.path.dirname(__file__), "../../weights/polylane.pth")
        if os.path.exists(weight_path):
            state = torch.load(weight_path, map_location=device)
            model.load_state_dict(state, strict=False)
        model.eval()
        _cache[name] = (model, device)

    elif name == "scnn":
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../models/scnn"))
        from scnn import SCNN
        model = SCNN().to(device)
        weight_path = os.path.join(os.path.dirname(__file__), "../../weights/scnn.pth")
        if os.path.exists(weight_path):
            state = torch.load(weight_path, map_location=device)
            model.load_state_dict(state, strict=False)
        model.eval()
        _cache[name] = (model, device)

    return _cache[name]
