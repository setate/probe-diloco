"""
ProbeDiLoCo Binary Wire Protocol
- FP16 weight snapshot serialization (compact ~400 MB for 201M model)
- INT8 block-quantized pseudo-gradient delta serialization (~195 MB for 201M model, 2x smaller for external domains!)
- 32 MB chunked upload support (Cloudflare Tunnel 100 MB per-request limit safe)
"""

import io
import torch

UPLOAD_CHUNK_BYTES = 32 * 1024 * 1024  # 32 MB per HTTP POST (Cloudflare 100 MB limit safe)
INT8_BLOCK_SIZE = 1024


def serialize_state_fp16(state_dict: dict[str, torch.Tensor]) -> bytes:
    """Serialize model weights as compact FP16 CPU tensors."""
    packed = {k: v.detach().to(device='cpu', dtype=torch.float16) for k, v in state_dict.items()}
    buf = io.BytesIO()
    torch.save(packed, buf)
    return buf.getvalue()


def deserialize_state(raw: bytes) -> dict[str, torch.Tensor]:
    buf = io.BytesIO(raw)
    return torch.load(buf, map_location='cpu', weights_only=True)


def pack_delta(old_state: dict[str, torch.Tensor], new_state: dict[str, torch.Tensor], quant: str = 'int8') -> bytes:
    """
    Compute pseudo-gradient delta = old_w - new_w and serialize cleanly.
    quant='int8': per-block (1024) symmetric INT8 quantization (~2x smaller than FP16).
    quant='fp16': raw FP16 delta.
    """
    payload = {'quant': quant, 'tensors': {}}
    for k, old_v in old_state.items():
        if k not in new_state:
            continue
        diff = (old_v.detach().float().cpu() - new_state[k].detach().float().cpu())
        if quant == 'int8' and diff.numel() >= INT8_BLOCK_SIZE:
            flat = diff.reshape(-1)
            pad = (INT8_BLOCK_SIZE - (flat.numel() % INT8_BLOCK_SIZE)) % INT8_BLOCK_SIZE
            if pad > 0:
                flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32)])
            blocks = flat.view(-1, INT8_BLOCK_SIZE)
            scales = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
            q = torch.round(blocks / scales).clamp(-127, 127).to(torch.int8)
            payload['tensors'][k] = {
                'q': q,
                's': scales.squeeze(1).to(torch.float16),
                'shape': tuple(diff.shape),
                'numel': diff.numel(),
            }
        else:
            payload['tensors'][k] = {
                'fp16': diff.to(torch.float16),
            }

    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def unpack_delta(raw: bytes) -> dict[str, torch.Tensor]:
    """Unpack FP16 or INT8 block-quantized delta back to FP32 CPU tensors."""
    buf = io.BytesIO(raw)
    payload = torch.load(buf, map_location='cpu', weights_only=True)
    out = {}
    for k, item in payload['tensors'].items():
        if 'fp16' in item:
            out[k] = item['fp16'].float()
        else:
            q = item['q'].float()
            s = item['s'].float().unsqueeze(1)
            flat = (q * s).reshape(-1)[: item['numel']]
            out[k] = flat.reshape(item['shape'])
    return out
