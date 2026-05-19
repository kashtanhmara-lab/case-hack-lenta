\
import cv2
import numpy as np


def decode_qr(image_bgr: np.ndarray) -> str:
    if image_bgr.size == 0:
        return ""

    # pyzbar лучше читает QR/штрихкоды, но зависит от системного zbar.
    try:
        from pyzbar.pyzbar import decode

        decoded = decode(image_bgr)
        if decoded:
            return decoded[0].data.decode("utf-8", errors="ignore")
    except Exception:
        pass

    # Fallback без внешних системных библиотек.
    detector = cv2.QRCodeDetector()
    try:
        data, _, _ = detector.detectAndDecode(image_bgr)
        return data or ""
    except Exception:
        return ""
