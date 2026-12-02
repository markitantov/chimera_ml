from io import BytesIO
from time import monotonic

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

from ambivalence_recognition.inference.utils import report, require_file


class FaceEncoderLayer(nn.Module):
    def __init__(self, dim, heads, positions):
        super().__init__()
        # Preserve the parameter names used in best_face_model.pt.
        self.self_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.feed_forward = nn.Module()
        self.feed_forward.layer_1 = nn.Linear(dim, dim)
        self.feed_forward.layer_2 = nn.Linear(dim, dim)
        self.add_norm_after_attention = nn.Module()
        self.add_norm_after_attention.norm = nn.LayerNorm(dim)
        self.add_norm_after_ff = nn.Module()
        self.add_norm_after_ff.norm = nn.LayerNorm(dim)
        self.positional_encoding = nn.Module()
        self.positional_encoding.register_buffer("pe", torch.empty_like(positions))

    def forward(self, x):
        x = x + self.positional_encoding.pe[:x.size(1)]
        attention, _ = self.self_attention(x, x, x, need_weights=False)
        x = self.add_norm_after_attention.norm(x + attention)
        hidden = nn.functional.gelu(self.feed_forward.layer_1(x))
        return self.add_norm_after_ff.norm(x + self.feed_forward.layer_2(hidden))


class FlowMatchingMLP(nn.Module):
    def __init__(self, x_dim, hidden):
        super().__init__()
        # Identity keeps the layer indices of dropout slots in the checkpoint.
        self.net = nn.Sequential(
            nn.Linear(x_dim + hidden + 1, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(hidden, x_dim),
        )

    def forward(self, x, condition, steps):
        for i in range(steps):
            time = x.new_full((*x.shape[:-1], 1), (i + 0.5) / steps)
            x = x + (1.0 / steps) * self.net(torch.cat((x, condition, time), dim=-1))
        return x


class FaceModel(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        cfg = checkpoint["config"]["model"]
        dim = cfg["hidden_dim"]
        self.temporal = nn.Module()
        self.temporal.proj = nn.Sequential(nn.Linear(cfg["input_dim"], dim), nn.LayerNorm(dim))
        state = checkpoint["model"]
        self.temporal.layers = nn.ModuleList(
            FaceEncoderLayer(dim, cfg["num_heads"], state[f"temporal.layers.{i}.positional_encoding.pe"])
            for i in range(cfg["tr_layers"])
        )
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(dim, cfg["out_dim"]),
        )
        self.feature_flow = FlowMatchingMLP(dim, dim)
        self.head_flow = FlowMatchingMLP(cfg["out_dim"], dim)
        self.steps = cfg["flow_matching_steps"]
        self.load_state_dict(state)

    def forward(self, features):
        x = self.temporal.proj(features)
        for layer in self.temporal.layers:
            x = x + layer(x)
        temporal = self.feature_flow(torch.zeros_like(x), x, self.steps)
        logits = self.head(temporal.mean(dim=1))
        return temporal, self.head_flow(logits, x.mean(dim=1), self.steps)


def face_crops(frames, detector, device, config):
    processed = 0
    detected = 0
    last_report = monotonic()
    for frame in frames:
        processed += 1
        result = detector.predict(frame, conf=config["min_face_conf"], device=device, verbose=False)[0]
        if len(result.boxes):
            boxes = result.boxes.xyxy
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            x1, y1, x2, y2 = boxes[areas.argmax()].int().tolist()
            height, width = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 > x1 and y2 > y1:
                detected += 1
                yield frame[y1:y2, x1:x2]
        now = monotonic()
        if now - last_report >= 5:
            report(f"  Frames processed {processed}, frames with faces {detected}")
            last_report = now
    if processed == 0:
        raise ValueError("Could not decode any of the selected face frames")
    report(f"  Video scan complete. Frames processed {processed}, frames with faces {detected}")


def preprocess_face(crop: np.ndarray, size: int) -> torch.Tensor:
    rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    # Match the JPEG crops used by the checkpoint, entirely in memory.
    with BytesIO() as buffer:
        rgb.save(buffer, format="JPEG", quality=95)
        buffer.seek(0)
        with Image.open(buffer) as image:
            resized = image.resize((size, size), Image.Resampling.NEAREST)
            bgr = np.array(resized)[:, :, ::-1].copy()
    tensor = torch.from_numpy(bgr).permute(2, 0, 1).float()
    return tensor - tensor.new_tensor([91.4953, 103.8827, 131.0912])[:, None, None]


def extract_face_sequence(frames, detector, extractor, device, config):
    features = []
    images = []
    batch_size = config["features"]["batch_size"]
    for crop in face_crops(frames, detector, device, config["data"]):
        images.append(preprocess_face(crop, config["data"]["image_size"]))
        if len(images) == batch_size:
            batch = torch.stack(images).to(device)
            features.append(extractor.extract_features(batch).relu().cpu())
            images.clear()
    if images:
        batch = torch.stack(images).to(device)
        features.append(extractor.extract_features(batch).relu().cpu())
    if not features:
        return None
    sequence = torch.cat(features)
    limit = int(config["train"]["frames_per_video"])
    if len(sequence) > limit:
        indices = np.linspace(0, len(sequence) - 1, limit, dtype=np.int64)
        sequence = sequence[indices]
    return sequence.unsqueeze(0).to(device)



def load_face_models(weights, device):
    from ultralytics import YOLO

    detector = YOLO(str(require_file(weights / "yolov8n-face.pt")), task="detect")
    extractor = torch.jit.load(
        str(require_file(weights / "torchscript_model_0_66_37_wo_gl.pth")), map_location=device,
    ).eval()
    checkpoint = torch.load(require_file(weights / "best_face_model.pt"), map_location="cpu", weights_only=True)
    return detector, extractor, checkpoint


def extract_temporal_features(sequence, checkpoint, device):
    return FaceModel(checkpoint).to(device).eval()(sequence)
