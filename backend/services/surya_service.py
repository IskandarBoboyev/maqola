"""
Surya OCR (0.16) — rasm/PDF dan matn, asl joylashuvni saqlab.

Og'irliklar: models/OCR/ (MODEL_CACHE_DIR).
Internetga chiqilmaydi — fayllar oldindan yuklangan bo'lishi kerak.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from backend.config import (
    IMAGE_EXTENSIONS,
    OCR_DIR,
    SURYA_DET_CHECKPOINT,
    SURYA_REC_CHECKPOINT,
    detect_device,
    empty_accelerator_cache,
    surya_models_ready,
)

# Worker ba'zan models/OCR ni beradi — og'irliklar models/ocr da.
os.environ["MODEL_CACHE_DIR"] = str(OCR_DIR)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# Kichik skrinshotlarda quti qirralari so'zni kesmasin (surya.settings importidan oldin).
os.environ.setdefault("DETECTOR_BOX_Y_EXPAND_MARGIN", "0.14")
os.environ.setdefault("DETECTOR_TEXT_THRESHOLD", "0.45")

_OCR_MIN_LONG_SIDE = int(os.environ.get("DOC_OCR_MIN_LONG_SIDE", "1400"))
_OCR_HIGHRES_MAX = int(os.environ.get("DOC_OCR_HIGHRES_MAX", "3200"))

logger = logging.getLogger(__name__)


class SuryaService:
    """Detection + recognition ni bir marta yuklab, xotirada ushlab turadi."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._device = detect_device()
        self._foundation = None
        self._detector = None
        self._recognizer = None
        self._load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._recognizer is not None and self._detector is not None

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "backend": "surya" if self.is_ready else None,
            "device": self._device,
            "model_dir": str(OCR_DIR),
            "error": self._load_error,
        }

    def ensure_loaded(self) -> None:
        if self.is_ready:
            return
        with self._lock:
            if self.is_ready:
                return
            self._device = detect_device()
            self._load_error = None
            if not surya_models_ready():
                raise FileNotFoundError(
                    "Surya modellari topilmadi. "
                    "`models/OCR/` ga yuklang: "
                    f"`python -u scripts/download_models.py surya`"
                )
            try:
                self._load()
            except Exception as exc:
                self._load_error = str(exc)[:800]
                raise

    def unload(self) -> None:
        with self._lock:
            self._foundation = None
            self._detector = None
            self._recognizer = None
            empty_accelerator_cache()

    def extract(self, filepath: str | Path) -> str:
        """Rasm yoki PDF dan layout saqlangan matn."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Fayl topilmadi: {path}")
        self.ensure_loaded()
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            pages = self._pdf_to_images(path)
        elif suffix in IMAGE_EXTENSIONS:
            from PIL import Image

            pages = [Image.open(str(path)).convert("RGB")]
        else:
            raise ValueError(f"Surya faqat rasm/PDF: {suffix}")

        parts: list[str] = []
        for idx, image in enumerate(pages, start=1):
            logger.info("Surya OCR %s/%s (%s)", idx, len(pages), path.name)
            parts.append(self._ocr_image(image))
        # Sahifalar oralig‘ida cache tozalash sekin — faqat oxirida
        empty_accelerator_cache()
        from backend.services.ocr_quality import collapse_ocr_repeats

        text = "\n\n".join(p for p in parts if p).strip()
        return collapse_ocr_repeats(text.replace("\x00", "")).strip()

    def _load(self) -> None:
        from surya.detection import DetectionPredictor
        from surya.foundation import FoundationPredictor
        from surya.recognition import RecognitionPredictor

        OCR_DIR.mkdir(parents=True, exist_ok=True)
        _patch_torchvision_nms()
        _patch_surya_transformers()
        logger.info("Surya yuklanmoqda: %s", OCR_DIR)
        self._foundation = FoundationPredictor()
        _materialize_foundation(self._foundation.model, self._device)
        self._detector = DetectionPredictor()
        self._recognizer = RecognitionPredictor(self._foundation)
        logger.info("Surya yuklandi (qurilma=%s)", self._device)

    def _ocr_image(self, image) -> str:
        from surya.common.surya.schema import TaskNames

        from backend.services.ocr_quality import collapse_ocr_repeats

        assert self._recognizer is not None and self._detector is not None
        low, high = _pair_for_surya(image)
        try:
            preds = self._recognizer(
                [low],
                task_names=[TaskNames.ocr_with_boxes],
                det_predictor=self._detector,
                highres_images=[high],
                math_mode=False,
                drop_repeated_text=True,
                sort_lines=True,
            )
        except Exception as exc:
            msg = str(exc).lower()
            if "cudnn" in msg or "cuda" in msg or "out of memory" in msg:
                logger.warning("Surya CUDA/cuDNN xatosi — CPU ga o‘tamiz: %s", exc)
                self._move_to_cpu()
                preds = self._recognizer(
                    [low],
                    task_names=[TaskNames.ocr_with_boxes],
                    det_predictor=self._detector,
                    highres_images=[high],
                    math_mode=False,
                    drop_repeated_text=True,
                    sort_lines=True,
                )
            else:
                raise
        if not preds:
            return ""
        return collapse_ocr_repeats(lines_to_layout_text(preds[0].text_lines))

    def _move_to_cpu(self) -> None:
        """Detection/recognition ni CPU ga ko‘chiradi (cuDNN buzilganda)."""
        import torch

        empty_accelerator_cache()
        for attr in ("_foundation", "_detector", "_recognizer"):
            obj = getattr(self, attr, None)
            if obj is None:
                continue
            try:
                if hasattr(obj, "model") and hasattr(obj.model, "to"):
                    obj.model.to("cpu")
                elif hasattr(obj, "to"):
                    obj.to("cpu")
            except Exception as exc:
                logger.debug("Surya %s CPU ga o‘tmadi: %s", attr, exc)
        self._device = "cpu"
        if torch.cuda.is_available():
            empty_accelerator_cache()

    @staticmethod
    def _pdf_to_images(path: Path) -> list:
        try:
            import pypdfium2 as pdfium
        except Exception as exc:
            raise RuntimeError("PDF uchun pypdfium2 kerak") from exc

        images = []
        pdf = pdfium.PdfDocument(str(path))
        try:
            limit = min(len(pdf), 40)
            for index in range(limit):
                page = pdf[index]
                try:
                    bitmap = page.render(scale=2.4)
                    images.append(bitmap.to_pil().convert("RGB"))
                finally:
                    try:
                        page.close()
                    except Exception:
                        pass
        finally:
            pdf.close()
        return images


def _pair_for_surya(image):
    """Kichik skrinshotni kattalashtiradi; recognition uchun 2x highres."""
    from PIL import Image

    rgb = image.convert("RGB") if getattr(image, "mode", "RGB") != "RGB" else image
    width, height = rgb.size
    long_side = max(width, height)
    if long_side < _OCR_MIN_LONG_SIDE:
        scale = _OCR_MIN_LONG_SIDE / max(long_side, 1)
        rgb = rgb.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
    high = rgb.resize((rgb.width * 2, rgb.height * 2), Image.Resampling.LANCZOS)
    if max(high.size) > _OCR_HIGHRES_MAX:
        cap = _OCR_HIGHRES_MAX / max(high.size)
        high = high.resize(
            (max(1, int(high.width * cap)), max(1, int(high.height * cap))),
            Image.Resampling.LANCZOS,
        )
    return rgb, high


def _patch_torchvision_nms() -> None:
    """
    CUDA torchvision NMS yo'q / buzilgan bo'lsa (Error 304, circular import)
    CPU PyTorch NMS ishlatiladi — Surya detection shu operatorga tayanadi.
    """
    import torch

    def _cpu_nms(boxes, scores, iou_threshold: float):
        boxes = boxes.detach().to("cpu")
        scores = scores.detach().to("cpu")
        if boxes.numel() == 0:
            return torch.zeros(0, dtype=torch.long)
        order = scores.argsort(descending=True)
        keep: list[int] = []
        while order.numel() > 0:
            i = int(order[0].item())
            keep.append(i)
            if order.numel() == 1:
                break
            rest = order[1:]
            xx1 = torch.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = torch.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = torch.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = torch.minimum(boxes[i, 3], boxes[rest, 3])
            inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
            area_i = (boxes[i, 2] - boxes[i, 0]).clamp(min=0) * (
                boxes[i, 3] - boxes[i, 1]
            ).clamp(min=0)
            area_r = (boxes[rest, 2] - boxes[rest, 0]).clamp(min=0) * (
                boxes[rest, 3] - boxes[rest, 1]
            ).clamp(min=0)
            iou = inter / (area_i + area_r - inter + 1e-8)
            order = rest[iou <= float(iou_threshold)]
        return torch.tensor(keep, dtype=torch.long, device=boxes.device)

    try:
        import torchvision.ops as ops

        if _nms_works(ops.nms):
            return
        ops.nms = _cpu_nms  # type: ignore[method-assign]
        logger.info("torchvision.ops.nms ishlamadi — CPU NMS ishlatiladi")
    except Exception as exc:
        logger.warning("torchvision.ops.nms yamoqlanmadi: %s", exc)


def _nms_works(nms) -> bool:
    """Haqiqiy torchvision NMS ishlayotgan bo'lsa sekin CPU nusxasi kerak emas."""
    import torch

    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]])
    scores = torch.tensor([0.9, 0.8])
    try:
        nms(boxes, scores, 0.5)
        return True
    except Exception:
        return False


def _patch_surya_decoder_config() -> None:
    """Transformers 5 da decoder.pad_token_id atribut bo'lmasa — ota configdan olamiz."""
    from surya.common.surya.config import SuryaModelConfig
    from surya.common.surya.decoder.config import SuryaDecoderConfig

    if getattr(SuryaDecoderConfig, "_pad_token_patched", False):
        return

    orig_dec = SuryaDecoderConfig.__init__
    orig_model = SuryaModelConfig.__init__

    def _dec_init(self, *args, **kwargs):
        pad = kwargs.get("pad_token_id")
        eos = kwargs.get("eos_token_id")
        orig_dec(self, *args, **kwargs)
        if getattr(self, "pad_token_id", None) is None:
            self.pad_token_id = 66556 if pad is None else pad
        if eos is not None and getattr(self, "eos_token_id", None) is None:
            self.eos_token_id = eos

    def _model_init(self, *args, **kwargs):
        decoder = kwargs.get("decoder")
        if isinstance(decoder, dict):
            decoder = dict(decoder)
            if decoder.get("pad_token_id") is None:
                decoder["pad_token_id"] = kwargs.get("pad_token_id", 66556)
            if decoder.get("eos_token_id") is None and kwargs.get("eos_token_id") is not None:
                decoder["eos_token_id"] = kwargs["eos_token_id"]
            kwargs["decoder"] = decoder
        orig_model(self, *args, **kwargs)
        dec = getattr(self, "decoder", None)
        if dec is not None and getattr(dec, "pad_token_id", None) is None:
            dec.pad_token_id = getattr(self, "pad_token_id", 66556)

    SuryaDecoderConfig.__init__ = _dec_init
    SuryaModelConfig.__init__ = _model_init
    SuryaDecoderConfig._pad_token_patched = True


def _patch_surya_transformers() -> None:
    """Surya 0.16 + transformers 5: pad_token va default RoPE."""
    import json

    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    _patch_surya_decoder_config()

    candidates = [
        OCR_DIR / SURYA_REC_CHECKPOINT / "config.json",
        OCR_DIR.parent / "OCR" / SURYA_REC_CHECKPOINT / "config.json",
    ]
    for cfg_path in candidates:
        if not cfg_path.is_file():
            continue
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        pad_id = data.get("pad_token_id", 66556)
        decoder = data.setdefault("decoder", {})
        changed = False
        if decoder.get("pad_token_id") is None:
            decoder["pad_token_id"] = pad_id
            changed = True
        if decoder.get("eos_token_id") is None and data.get("eos_token_id") is not None:
            decoder["eos_token_id"] = data["eos_token_id"]
            changed = True
        if changed:
            cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            logger.info("Surya decoder configiga pad_token_id yozildi: %s", cfg_path)

    if "default" not in ROPE_INIT_FUNCTIONS:

        def _default_rope(config, device=None, seq_len=None, **_kwargs):
            base = float(getattr(config, "rope_theta", 10000.0) or 10000.0)
            heads = int(getattr(config, "num_attention_heads", 1) or 1)
            dim = int(getattr(config, "head_dim", 0) or (int(config.hidden_size) // heads))
            inv_freq = 1.0 / (
                base
                ** (
                    torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float)
                    / dim
                )
            )
            return inv_freq, 1.0

        ROPE_INIT_FUNCTIONS["default"] = _default_rope

    from surya.common.surya import SuryaModel

    # Transformers 5 dict kutadi; Surya 0.16 hali list beradi.
    SuryaModel._tied_weights_keys = {
        "lm_head.weight": "embedder.token_embed.weight"
    }

    if not getattr(SuryaModel, "_tied_keys_patched", False):
        _orig_init = SuryaModel.__init__
        _orig_tie = SuryaModel.tie_weights

        def _init(self, *args, **kwargs):
            _orig_init(self, *args, **kwargs)
            if not hasattr(self, "all_tied_weights_keys"):
                self.all_tied_weights_keys = {
                    "lm_head.weight": "embedder.token_embed.weight"
                }

        def _tie(self, *args, **kwargs):
            return _orig_tie(self)

        def _tie_or_clone_weights(self, output_embeddings, input_embeddings):
            output_embeddings.weight = input_embeddings.weight
            if getattr(output_embeddings, "bias", None) is not None:
                pad = output_embeddings.weight.shape[0] - output_embeddings.bias.shape[0]
                if pad > 0:
                    output_embeddings.bias.data = torch.nn.functional.pad(
                        output_embeddings.bias.data, (0, pad), "constant", 0
                    )
            if hasattr(output_embeddings, "out_features") and hasattr(
                input_embeddings, "num_embeddings"
            ):
                output_embeddings.out_features = input_embeddings.num_embeddings

        SuryaModel.__init__ = _init
        SuryaModel.tie_weights = _tie
        SuryaModel._tie_or_clone_weights = _tie_or_clone_weights
        SuryaModel._tied_keys_patched = True


def _materialize_foundation(model, device: str) -> None:
    """Transformers 5 ba'zi og'irliklarni meta da qoldiradi — lm_head ni bog'laymiz."""
    import torch

    if model is None:
        return
    if hasattr(model, "lm_head") and hasattr(model, "embedder"):
        src = model.embedder.token_embed.weight
        if src.device.type != "meta":
            model.lm_head.weight = src
        try:
            model.tie_weights()
        except Exception as exc:
            logger.warning("Surya tie_weights: %s", exc)
        tied = (
            model.lm_head.weight.data_ptr() == model.embedder.token_embed.weight.data_ptr()
        )
        logger.info(
            "Surya lm_head bog'landi=%s shape=%s",
            tied,
            tuple(model.lm_head.weight.shape),
        )
    leftover = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if leftover:
        logger.warning("Surya meta parametrlar qoldi: %s", leftover[:12])
    model.to(device)
    # Vision RoPE inv_freq buffer emas — meta da qoladi, CPU ga qayta yozamiz
    for module in model.modules():
        inv = getattr(module, "inv_freq", None)
        if not torch.is_tensor(inv):
            continue
        if inv.device.type == "meta":
            dim = int(inv.shape[0]) * 2
            module.inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim)
            )
        elif inv.device.type != "cpu":
            module.inv_freq = inv.detach().to("cpu")


def lines_to_layout_text(text_lines: list) -> str:
    """
    Qatorlarni y/x bo'yicha tartiblab, asl sahifa shaklini saqlaydi.

    - bir qatordagi bo'laklar bo'shliq bilan
    - katta gorizontal tirqish — bir necha bo'shliq (ustun)
    - katta vertikal tirqish — bo'sh qator (abzats)
    """
    if not text_lines:
        return ""
    try:
        from surya.recognition.util import sort_text_lines

        ordered = sort_text_lines(list(text_lines))
    except Exception:
        ordered = list(text_lines)

    rows: list[list[Any]] = []
    for line in ordered:
        bbox = _bbox(line)
        text = (getattr(line, "text", None) or "").strip()
        if not text or not bbox:
            continue
        y_mid = (bbox[1] + bbox[3]) / 2.0
        height = max(bbox[3] - bbox[1], 8.0)
        placed = False
        for row in rows:
            sample = _bbox(row[0])
            row_mid = (sample[1] + sample[3]) / 2.0
            row_h = max(sample[3] - sample[1], 8.0)
            if abs(y_mid - row_mid) <= 0.55 * max(height, row_h):
                row.append(line)
                placed = True
                break
        if not placed:
            rows.append([line])

    blocks: list[str] = []
    prev_bottom: float | None = None
    for row in rows:
        row.sort(key=lambda item: _bbox(item)[0])
        pieces: list[str] = []
        prev_right: float | None = None
        heights = [_bbox(item)[3] - _bbox(item)[1] for item in row]
        avg_h = sum(heights) / max(len(heights), 1)
        top = min(_bbox(item)[1] for item in row)
        bottom = max(_bbox(item)[3] for item in row)
        if prev_bottom is not None and top - prev_bottom > 1.35 * max(avg_h, 8.0):
            blocks.append("")
        prev_bottom = bottom
        for item in row:
            box = _bbox(item)
            word = (getattr(item, "text", None) or "").strip()
            if not word:
                continue
            if prev_right is not None:
                gap = box[0] - prev_right
                if gap > 1.8 * avg_h:
                    pieces.append("    ")
                elif gap > 0.25 * avg_h:
                    pieces.append(" ")
            pieces.append(word)
            prev_right = box[2]
        line_text = "".join(pieces).strip()
        if line_text:
            blocks.append(line_text)
    return "\n".join(blocks).strip()


def _bbox(line: Any) -> list[float]:
    box = getattr(line, "bbox", None)
    if box and len(box) >= 4:
        return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
    return []


surya_service = SuryaService()
