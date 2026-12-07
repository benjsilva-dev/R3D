"""Validação de imagens importadas."""
from pathlib import Path

class MediaError(ValueError):
    pass

class MediaCancelled(Exception):
    pass

def validate_media(path: Path, kind: str, *, cancel_event=None) -> dict:
    if kind != "image":
        raise MediaError("Somente imagens JPG/PNG são aceitas.")
    if cancel_event is not None and cancel_event.is_set():
        raise MediaCancelled("Validação cancelada pelo usuário.")
    try:
        import cv2
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    except ImportError as exc:
        raise MediaError("OpenCV Python está indisponível no ambiente.") from exc
    if cancel_event is not None and cancel_event.is_set():
        raise MediaCancelled("Validação cancelada pelo usuário.")
    if image is None or image.size == 0:
        raise MediaError("A imagem não pôde ser decodificada; arquivo corrompido ou formato inválido.")
    height, width = image.shape[:2]
    return {"decodable": True, "width": int(width), "height": int(height), "channels": int(image.shape[2]) if image.ndim == 3 else 1}
