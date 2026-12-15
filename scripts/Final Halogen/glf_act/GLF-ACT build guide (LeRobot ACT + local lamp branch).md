# GLF-ACT build guide (LeRobot ACT + local lamp branch)

Base code: the `modeling_act.py`, `configuration_act.py`, `processor_act.py` you uploaded (LeRobot). Status: the design is a reasoned hypothesis, not a proven improvement. The code below was **not run** against your LeRobot version, so check names with `grep` before pasting.

## 1. Frozen design (v1)

| Item | Decision |
| --- | --- |
| Global branch | Unchanged ACT: 3 cameras, ResNet-18 (stride 32), 1x1 conv, 2D sin/cos pos, 900 tokens |
| Detector | YOLOv8s, frozen, input 256x256 (squashed, same as training), conf >= theta, NMS. Runs on `cam_head` only, once per policy call (once per action chunk) |
| Slots | K = 6 max. Keep top-K by confidence, then sort by cx (left to right). v2 option: fixed table-position slots |
| Window | Fixed square, centered on the box center, **shifted (not cut)** at image borders. Start at 96 px, then set to about 2x the measured median lamp size (Step 0) |
| Crop to network | `roi_align` to 192x192 (2x upsample) -> local ResNet-18 -> 6x6 grid = 36 tokens per lamp |
| Local backbone | Separate weights, ImageNet init, FrozenBN, attribute named `backbone_local` (so it lands in the backbone LR group) |
| Tokens | 1x1 conv 512->512, then add slot embedding + type embedding + `Linear([conf, valid])`. Positions (q/k only): the same sin/cos formula as global, evaluated at true `cam_head` pixel coordinates |
| Box tokens | **Not** in the main model. Only the `box_only` control arm uses them |
| Missed lamp | Mask the slot (`key_padding_mask`) in the encoder **and** the decoder cross-attention. No full-frame fallback |
| Regularisation | Branch dropout p = 0.15 (mask all local tokens per sample), window jitter +-8 px in training |
| Budget at K=6 | S = 2 + 900 + 6x36 = 1118 tokens. Encoder attention about 1.5x. Extra backbone compute about +24% if all 6 are valid (pay only for valid crops). +11.5M params (YOLO 11.2M is separate) |

Why these choices: crop in pixel space and coordinate positions follow the global-local literature (GLUE arXiv 2509.23220, EyeRobot arXiv 2506.10968, Seeker arXiv 2608.13422, VIOLA arXiv 2210.11339). Slots, window size, masking and branch dropout are my own choices: tune and ablate them.

## 2. Step 0: measure before coding

1. Hand-label 200-300 `cam_head` frames from your demonstrations (include gripper occlusion and held lamps). Compute mAP50-95 of your YOLO on them. The phone-photo test set does not certify this.
2. On the same frames compute (a) median lamp box size in pixels, (b) Spearman correlation between YOLO confidence and box center error. Rules: window = about 2 x max(w, h) rounded to a multiple of 16; if |rho| < 0.2, set `local_use_conf=False`.
3. Train plain ACT first. Record `sum(p.numel() for p in model.parameters())`. This is your Objective 5 baseline (LeRobot ACT is about 52M by my hand count, not 80M).

## 3. Offline box cache

Run YOLO once over all frames and store the selected slots, so training sees the same boxes (including misses) that inference will see.

`glf_act/boxes.py` (shared by cache script and inference, one source of truth):

```python
import numpy as np

def select_slots(xywhn, conf, K=6):
    """xywhn: (n,4) normalised cx,cy,w,h ; conf: (n,) -> (K,6) [cx,cy,w,h,conf,valid]"""
    out = np.zeros((K, 6), dtype=np.float32)
    if len(conf) == 0:
        return out
    keep = np.argsort(-conf)[:K]
    keep = keep[np.argsort(xywhn[keep, 0])]      # left -> right
    n = len(keep)
    out[:n, :4] = xywhn[keep]
    out[:n, 4] = conf[keep]
    out[:n, 5] = 1.0
    return out
```

Cache script (outline):

```python
ds = LeRobotDataset(REPO_ID)                       # no delta_timestamps needed
dl = DataLoader(ds, batch_size=128, num_workers=8, shuffle=False)
det = YOLO("lamp_v8s.pt")
rows = {}                                          # global index -> (K,6)
for b in dl:
    x = b["observation.images.cam_head"]           # (B,3,480,640) float 0-1
    x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
    for idx, r in zip(b["index"].tolist(), det.predict(x, imgsz=256, conf=THETA, iou=0.5, verbose=False)):
        rows[idx] = select_slots(r.boxes.xywhn.cpu().numpy(), r.boxes.conf.cpu().numpy())
np.save("lamp_boxes.npy", np.stack([rows[i] for i in range(len(ds))]).astype(np.float16))
```

Because the frame is squashed to 256x256, normalised box coordinates are the same in the original frame.

Getting boxes into batches (pick one):

- **A (recommended):** add a column `lamp_boxes` (shape `[K,6]`, float32) to the dataset parquet and `meta/info.json`. **Do not** name it `observation.*`: LeRobot classifies unknown `observation.*` keys as robot state. Check `dataset_to_policy_features` in your version.
- **B:** wrap the dataset in a `torch.utils.data.Dataset` that adds `item["lamp_boxes"] = boxes[item["index"]]`, and use your own train loop.

## 4. Config

`configuration_glf_act.py`:

```python
@PreTrainedConfig.register_subclass("glf_act")
@dataclass
class GLFACTConfig(ACTConfig):
    local_mode: str = "crop"        # none | crop | random_crop | box_only | full_frame
    local_camera_key: str = "observation.images.cam_head"
    local_boxes_key: str = "lamp_boxes"
    local_max_lamps: int = 6
    local_window_px: int = 96
    local_input_px: int = 192       # must be a multiple of 32; grid g = input/32
    local_use_conf: bool = True
    local_branch_dropout: float = 0.15
    local_jitter_px: float = 8.0

    def __post_init__(self):
        super().__post_init__()
        assert self.local_input_px % 32 == 0
        assert not self.replace_final_stride_with_dilation
```

Copy the `act` policy folder to `glf_act`, rename classes (`GLFACTPolicy`, `name = "glf_act"`), and add `glf_act` branches wherever `"act"` appears in `lerobot/policies/factory.py` (policy class lookup and pre/post-processor factory; names vary by version, so grep for `"act"`). Reuse `make_act_pre_post_processors`.

## 5. Model changes (`modeling_glf_act.py`)

### 5.1 Helpers

```python
import math, torch
from torchvision.ops import roi_align

def sincos_from_idx(idx_y, idx_x, h_feat, w_feat, dim, temperature=10000.0):
    """Same maths as ACTSinusoidalPositionEmbedding2d but for arbitrary float cell indices.
    Global convention: cell i of the stride-32 map has idx = i + 1 = px/32 + 0.5.
    idx_*: (...,) ; returns (..., 2*dim)."""
    two_pi = 2 * math.pi
    y = idx_y / (h_feat + 1e-6) * two_pi
    x = idx_x / (w_feat + 1e-6) * two_pi
    inv = temperature ** (2 * (torch.arange(dim, device=idx_y.device, dtype=torch.float32) // 2) / dim)
    x = x.unsqueeze(-1) / inv
    y = y.unsqueeze(-1) / inv
    px = torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), dim=-1).flatten(-2)
    py = torch.stack((y[..., 0::2].sin(), y[..., 1::2].cos()), dim=-1).flatten(-2)
    return torch.cat((py, px), dim=-1)

def make_windows(boxes, H, W, win, mode, training, jitter):
    cx, cy = boxes[..., 0] * W, boxes[..., 1] * H
    if training and jitter > 0:
        cx = cx + (torch.rand_like(cx) * 2 - 1) * jitter
        cy = cy + (torch.rand_like(cy) * 2 - 1) * jitter
    if mode == "random_crop":
        cx, cy = torch.rand_like(cx) * W, torch.rand_like(cy) * H
    x0 = (cx - win / 2).clamp(0, W - win)      # shift, do not cut
    y0 = (cy - win / 2).clamp(0, H - win)
    return x0, y0
```

### 5.2 `ACT.__init__` additions (after the global backbone block)

```python
if config.local_mode != "none":
    D, K = config.dim_model, config.local_max_lamps
    lb = getattr(torchvision.models, config.vision_backbone)(
        replace_stride_with_dilation=[False, False, False],
        weights=config.pretrained_backbone_weights, norm_layer=FrozenBatchNorm2d)
    # name starts with "backbone" -> picked up by get_optim_params backbone group
    self.backbone_local = IntermediateLayerGetter(lb, return_layers={"layer4": "feature_map"})
    self.local_img_proj = nn.Conv2d(lb.fc.in_features, D, kernel_size=1)
    self.local_slot_embed = nn.Embedding(K, D)
    self.local_type_embed = nn.Parameter(torch.zeros(D))
    if config.local_use_conf:
        self.local_conf_proj = nn.Linear(2, D)          # (conf, valid)
    if config.local_mode == "box_only":
        self.local_box_mlp = nn.Sequential(nn.Linear(6, D), nn.ReLU(), nn.Linear(D, D))
```

### 5.3 Local tokens

```python
def _local_tokens(self, img, boxes):
    """img (B,3,H,W) already normalised; boxes (B,K,6).
    Returns tokens (S_l,B,D), pos (S_l,B,D), pad (B,S_l) with True = ignore."""
    c = self.config
    B, _, H, W = img.shape
    K, D, win, inp = c.local_max_lamps, c.dim_model, c.local_window_px, c.local_input_px
    boxes = boxes.to(img.dtype)
    valid = boxes[..., 5] > 0.5                                   # (B,K)
    x0, y0 = make_windows(boxes, H, W, win, c.local_mode, self.training, c.local_jitter_px)

    if c.local_mode == "box_only":
        tok = self.local_box_mlp(boxes) + self.local_slot_embed.weight       # (B,K,D)
        pos = self.local_slot_embed.weight.expand(B, K, D)
        return tok.permute(1, 0, 2), pos.permute(1, 0, 2), self._drop(~valid)

    g = inp // 32
    tokens = img.new_zeros(B, K, g * g, D)
    b_idx, k_idx = valid.nonzero(as_tuple=True)
    if b_idx.numel() > 0:                                        # pay only for real lamps
        rois = torch.stack([b_idx.to(img.dtype), x0[b_idx, k_idx], y0[b_idx, k_idx],
                            x0[b_idx, k_idx] + win, y0[b_idx, k_idx] + win], dim=1)
        crops = roi_align(img, rois, output_size=(inp, inp), spatial_scale=1.0,
                          sampling_ratio=1, aligned=True)
        f = self.local_img_proj(self.backbone_local(crops)["feature_map"])   # (N,D,g,g)
        tokens[b_idx, k_idx] = einops.rearrange(f, "n d h w -> n (h w) d")

    tokens = tokens + self.local_slot_embed.weight.view(1, K, 1, D) + self.local_type_embed
    if c.local_use_conf:
        cv = torch.stack([boxes[..., 4], boxes[..., 5]], dim=-1)
        tokens = tokens + self.local_conf_proj(cv).unsqueeze(2)

    # coordinates of every local cell centre, in native cam_head pixels
    cell = win / g
    ar = (torch.arange(g, device=img.device, dtype=torch.float32) + 0.5) * cell
    px_x = x0.float()[..., None, None] + ar.view(1, 1, 1, g)
    px_y = y0.float()[..., None, None] + ar.view(1, 1, g, 1)
    px_x, px_y = torch.broadcast_tensors(px_x, px_y)             # (B,K,g,g)
    pos = sincos_from_idx(px_y / 32 + 0.5, px_x / 32 + 0.5, H / 32, W / 32, D // 2)
    pos = pos.flatten(2, 3).to(tokens.dtype)                     # (B,K,g*g,D)

    pad = (~valid).unsqueeze(-1).expand(B, K, g * g)
    tokens = tokens.flatten(1, 2).permute(1, 0, 2)               # (S_l,B,D)
    pos = pos.flatten(1, 2).permute(1, 0, 2)
    return tokens, pos, self._drop(pad.flatten(1, 2))

def _drop(self, pad):                                            # branch dropout
    if self.training and self.config.local_branch_dropout > 0:
        drop = torch.rand(pad.shape[0], 1, device=pad.device) < self.config.local_branch_dropout
        pad = pad | drop
    return pad
```

`full_frame` arm: one slot, `F.interpolate(img, (inp, inp))` instead of `roi_align`, positions from cell centers over the whole frame, conf = valid = 1.

### 5.4 `ACT.forward` patch (replace the stack / encoder / decoder lines)

```python
encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)        # (S,B,D)
encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)  # (S,1,D)  <- note the 1
key_padding_mask = None
if self.config.local_mode != "none":
    lt, lp, lpad = self._local_tokens(batch[self.config.local_camera_key],
                                      batch[self.config.local_boxes_key])
    S_g = encoder_in_tokens.shape[0]
    encoder_in_pos_embed = encoder_in_pos_embed.expand(-1, batch_size, -1)   # global pos is batch-agnostic, local is not
    encoder_in_tokens = torch.cat([encoder_in_tokens, lt], dim=0)
    encoder_in_pos_embed = torch.cat([encoder_in_pos_embed, lp], dim=0)
    key_padding_mask = torch.cat(
        [torch.zeros(batch_size, S_g, dtype=torch.bool, device=lpad.device), lpad], dim=1)

encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed,
                           key_padding_mask=key_padding_mask)
...
decoder_out = self.decoder(decoder_in, encoder_out,
                           encoder_pos_embed=encoder_in_pos_embed,
                           decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
                           encoder_key_padding_mask=key_padding_mask)
```

### 5.5 Decoder mask patch (easy to miss)

`ACTDecoder.forward` and `ACTDecoderLayer.forward` have **no** mask argument, so masked lamps would still leak into the decoder cross-attention. Add `encoder_key_padding_mask: Tensor | None = None` to both, pass it down, and change the cross-attention call to:

```python
x = self.multihead_attn(
    query=self.maybe_add_pos_embed(x, decoder_pos_embed),
    key=self.maybe_add_pos_embed(encoder_out, encoder_pos_embed),
    value=encoder_out,
    key_padding_mask=encoder_key_padding_mask,
)[0]
```

`nn.MultiheadAttention` mask semantics: shape `(B, S)`, `True` means ignore.

### 5.6 Policy glue

`GLFACTPolicy.forward` and `predict_action_chunk` already pass the whole `batch` to `self.model`, so `lamp_boxes` and the head image reach `_local_tokens` unchanged. `get_optim_params` needs no change because of the `backbone_local` name (lr is `optimizer_lr_backbone`).

## 6. Inference

Sequence per policy call: raw frame -> detector -> boxes; observation -> preprocessor -> batch; add boxes; `select_action`.

```python
class LampDetector:
    def __init__(self, weights, theta, K=6, device="cuda"):
        self.m, self.theta, self.K, self.dev = YOLO(weights), theta, K, device
    @torch.no_grad()
    def __call__(self, frame):                      # (3,H,W) float 0-1 RGB, raw (not normalised)
        x = F.interpolate(frame[None], size=(256, 256), mode="bilinear", align_corners=False)
        r = self.m.predict(x, imgsz=256, conf=self.theta, iou=0.5, verbose=False)[0]
        s = select_slots(r.boxes.xywhn.cpu().numpy(), r.boxes.conf.cpu().numpy(), self.K)
        return torch.from_numpy(s)[None].to(self.dev)        # (1,K,6)

boxes = detector(obs["observation.images.cam_head"])
batch = preprocessor(obs)
batch["lamp_boxes"] = boxes
action = policy.select_action(batch)
```

If you prefer a LeRobot `ProcessorStep`, wrap the same code (check the `lerobot.processor` base class in your version). Use the **same** `select_slots`, `theta` and 256x256 squash as the cache script, otherwise train and test boxes differ.

## 7. Tests to write first

1. **Position parity:** `sincos_from_idx(i+1, j+1, 15, 20, 256)` over all i, j equals `ACTSinusoidalPositionEmbedding2d(256)(torch.zeros(1,512,15,20))` (atol 1e-5). Also check that pixel `(i+0.5)*32` maps to idx `i+1`.
2. **Crop correctness:** with integer-aligned boxes and `inp == win`, `roi_align` output equals plain slicing.
3. **Mask invariance:** put random garbage into masked slots' tokens; encoder and decoder outputs must not change.
4. **Equivalence to ACT:** same seed, `load_state_dict(strict=False)`, eval mode, all slots invalid -> output equals original ACT (atol 1e-5). This also catches the decoder-mask leak.
5. **Shapes and counts:** S = 1118 at K=6 / 6x6 grid with all valid; parameter count of ACT vs GLF-ACT (expect +11.5M).
6. **Empty batch:** no valid lamp in the whole batch runs without error.

## 8. Experiments

Split by **episode**, never by frame. Equal training steps for every arm. At least 3 seeds. Offline metric: masked L1 on held-out episodes, compared with a paired bootstrap over episodes.

| Arm | `local_mode` | Other | Isolates |
| --- | --- | --- | --- |
| A0 | `none` |  | Baseline ACT |
| A1 | `crop` | `use_conf=True` | Full design |
| A2 | `crop` | `use_conf=False` | Value of confidence |
| A3 | `random_crop` |  | Lamp-specific appearance |
| A4 | `box_only` |  | Location cue only |
| A5 | `full_frame` |  | Extra parameters/compute, no zoom |
| A6 | `crop` | `input_px` in {96, 192, 288} with `window_px=96` | 1x / 2x / 3x upsample |
| A7 | `crop` | `local_max_lamps` in {3, 6} | Slot count |

Real-robot trials: use only for A0 vs A1 (and maybe A3). With 10 trials per arm you can only resolve gaps of about 60 percentage points; 80% vs 90% needs about 199 trials per arm. Offline loss is a proxy for success, so report it as such.

## 9. Pitfall checklist

- Global pos embed is `(S,1,D)`, local is `(S,B,D)`: `expand` the global one before `cat`, otherwise `torch.stack`/`cat` fails.
- Pass the mask to the encoder **and** decoder (Section 5.5).
- Crop from the already-normalised head image (bilinear sampling commutes with the affine normalisation).
- Keep image height/width multiples of 32 (480x640 gives 15x20).
- Use `select_slots`, `theta` and the 256x256 squash identically in cache and inference.
- Do not use `torch.compile` (variable number of valid crops).
- Multi-GPU DDP: a batch with no valid lamp leaves `backbone_local` unused; set `find_unused_parameters=True`.
- Window must be a multiple of 16 so `input_px / window_px` is clean and cells align.
- Phone-to-robot domain gap: report YOLO metrics on your labeled `cam_head` frames, not only on the phone test set.

## 10. Open assumptions

- Lamp size in `cam_head` (about 52x37 px) was inferred from phone-dataset box fractions; measure it.
- Whether YOLO confidence predicts localisation error is untested; Step 0 checks it.
- Slot choice (sort by cx) is a baseline; fixed table-position slots may be more stable but need fixed tray positions in the image.
- LeRobot API names (`dataset_to_policy_features`, factory functions, processor classes) vary by version; verify before relying on them.
