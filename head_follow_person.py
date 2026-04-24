"""专注识别「握手意图」：摄像头 + MediaPipe 手部关键点启发式。

检测到稳定意图后 gTTS 播报「你好」，预览窗口可显示中文提示。
不使用头部跟随。

依赖: pip install opencv-python mediapipe pillow gTTS soundfile scipy numpy
"""

from __future__ import annotations

import argparse
import io
import pathlib
import threading
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from gtts import gTTS
from mediapipe.tasks.python.core import base_options as mp_base_options
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark, HandLandmarksConnections
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import resample
import soundfile as sf

from reachy_mini import ReachyMini

HANDSHAKE_STREAK_NEED = 6
GREET_COOLDOWN_S = 8.0
HINT_DURATION_S = 4.0

_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


def cached_hand_landmarker_model() -> pathlib.Path:
    d = pathlib.Path.home() / ".cache" / "reachy_mini_scripts"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "hand_landmarker.task"
    if path.exists() and path.stat().st_size > 10_000:
        return path
    print("首次运行：正在下载手部模型 hand_landmarker.task（约数 MB）…")
    tmp = path.with_suffix(".tmp")
    urllib.request.urlretrieve(_HAND_MODEL_URL, tmp)
    tmp.replace(path)
    return path


def tts_to_numpy(text: str, lang: str, target_rate: int) -> np.ndarray:
    tts = gTTS(text=text, lang=lang)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    samples, sr = sf.read(buf, dtype="float32")
    if sr != target_rate:
        num = int(len(samples) * target_rate / sr)
        samples = resample(samples, num).astype(np.float32)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    return samples


def _load_cn_font(size: int = 20) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_preview_hint_top_strip(vis_bgr: np.ndarray, lines: list[str]) -> None:
    """仅在顶部窄带做叠字，避免整帧走 PIL 导致发灰、发闷。"""
    if not lines:
        return
    fh, fw = vis_bgr.shape[:2]
    hstrip = min(fh // 5, 26 * len(lines) + 22)
    hstrip = max(46, min(hstrip, fh))

    top = vis_bgr[:hstrip, :].astype(np.float32)
    dim = top * 0.58 + np.array([28.0, 32.0, 30.0], dtype=np.float32)
    roi = np.clip(dim, 0, 255).astype(np.uint8)

    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font = _load_cn_font(20)
    y = 6
    for line in lines:
        draw.text((10, y), line, font=font, fill=(200, 255, 220))
        y += 24
    vis_bgr[:hstrip, :] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_hand_overlay(
    vis_bgr: np.ndarray,
    hand_landmarks: list,
    intent_lm_set: list | None,
    fw: int,
    fh: int,
) -> None:
    """非意图手画淡色骨架；意图手亮色骨架 + 包围框 + 凸包轮廓。"""
    connections = HandLandmarksConnections.HAND_CONNECTIONS
    faint_pt = drawing_utils.DrawingSpec(color=(150, 150, 150), thickness=1, circle_radius=2)
    faint_ln = drawing_utils.DrawingSpec(color=(110, 110, 110), thickness=1)
    hi_pt = drawing_utils.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=4)
    hi_ln = drawing_utils.DrawingSpec(color=(0, 220, 0), thickness=3)

    for lm_set in hand_landmarks:
        if intent_lm_set is not None and lm_set is intent_lm_set:
            continue
        drawing_utils.draw_landmarks(
            vis_bgr,
            lm_set,
            connections,
            landmark_drawing_spec=faint_pt,
            connection_drawing_spec=faint_ln,
        )

    if intent_lm_set is None:
        return

    drawing_utils.draw_landmarks(
        vis_bgr,
        intent_lm_set,
        connections,
        landmark_drawing_spec=hi_pt,
        connection_drawing_spec=hi_ln,
    )

    pts = np.array(
        [[int(lm.x * fw + 0.5), int(lm.y * fh + 0.5)] for lm in intent_lm_set],
        dtype=np.int32,
    )
    pad = 14
    x, y, bbw, bbh = cv2.boundingRect(pts)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1 = min(fw - 1, x + bbw + pad)
    y1 = min(fh - 1, y + bbh + pad)
    cv2.rectangle(vis_bgr, (x0, y0), (x1, y1), (0, 255, 255), 2)

    if len(pts) >= 3:
        hull = cv2.convexHull(pts)
        cv2.polylines(vis_bgr, [hull], isClosed=True, color=(0, 255, 0), thickness=2)


def wrist_looks_like_handshake_intent(
    wrist_nx: float,
    wrist_ny: float,
    tip_ny: float,
) -> bool:
    if not (0.26 <= wrist_nx <= 0.74 and 0.36 <= wrist_ny <= 0.90):
        return False
    if tip_ny < wrist_ny - 0.08:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="握手意图识别 + 语音你好")
    parser.add_argument("--preview", action="store_true", help="显示窗口（按 q 退出）")
    parser.add_argument(
        "--no-handshake",
        action="store_true",
        help="只做摄像头预览，不做检测与语音",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="检测到意图时只提示/打印，不播报语音",
    )
    args = parser.parse_args()

    hand_landmarker: HandLandmarker | None = None
    if not args.no_handshake:
        model_path = str(cached_hand_landmarker_model())
        hand_landmarker = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=mp_base_options.BaseOptions(model_asset_path=model_path),
                num_hands=2,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )

    stop = threading.Event()
    handshake_streak = 0
    last_greet_mono = 0.0
    hint_until_mono = 0.0
    hint_lines: list[str] = []

    def play_nihao(mini: ReachyMini) -> None:
        if args.no_audio:
            return
        rate = int(mini.media.get_output_audio_samplerate())
        audio = tts_to_numpy("你好", lang="zh", target_rate=rate)
        mini.media.push_audio_sample(audio)
        time.sleep(max(0.1, len(audio) / float(rate)))

    with ReachyMini(media_backend="default") as mini:
        if not args.no_audio:
            mini.media.start_playing()
            time.sleep(0.2)

        print(
            "握手意图检测中（不控制头部）。"
            if not args.no_handshake
            else "仅预览摄像头（检测已关）。"
        )
        print("Ctrl+C 结束。" + (" 窗口按 q。" if args.preview else ""))

        try:
            while not stop.is_set():
                frame = mini.media.get_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                fh, fw = frame.shape[0], frame.shape[1]
                intent_now = False
                intent_lm_set = None
                hr = None

                if not args.no_handshake and hand_landmarker is not None:
                    # get_frame() 为 OpenCV BGR；MediaPipe SRGB 需要 RGB
                    frame_rgb = cv2.cvtColor(
                        np.ascontiguousarray(frame), cv2.COLOR_BGR2RGB
                    )
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                    hr = hand_landmarker.detect(mp_image)
                    if hr.hand_landmarks:
                        for lm_set in hr.hand_landmarks:
                            wrist = lm_set[HandLandmark.WRIST]
                            tip = lm_set[HandLandmark.INDEX_FINGER_TIP]
                            if wrist_looks_like_handshake_intent(
                                wrist.x, wrist.y, tip.y
                            ):
                                intent_now = True
                                intent_lm_set = lm_set
                                break

                now = time.monotonic()
                if intent_now:
                    handshake_streak += 1
                else:
                    handshake_streak = 0

                if (
                    not args.no_handshake
                    and handshake_streak >= HANDSHAKE_STREAK_NEED
                    and (now - last_greet_mono) >= GREET_COOLDOWN_S
                ):
                    handshake_streak = 0
                    last_greet_mono = now
                    hint_until_mono = now + HINT_DURATION_S
                    hint_lines = [
                        "检测到握手意图",
                        "已语音：你好" if not args.no_audio else "已提示（未开语音）",
                    ]
                    if not args.no_audio:
                        threading.Thread(
                            target=play_nihao, args=(mini,), daemon=True
                        ).start()
                    print("[握手意图] 已触发")

                if args.preview:
                    # 与 cv2.imshow 一致：BGR；须可写副本（get_frame 缓冲区可能只读，draw_landmarks 会 cv2.line 原地绘制）
                    vis = np.ascontiguousarray(frame).copy()
                    if hr is not None and hr.hand_landmarks:
                        draw_hand_overlay(
                            vis, hr.hand_landmarks, intent_lm_set, fw, fh
                        )
                    if intent_now and intent_lm_set is not None:
                        cv2.putText(
                            vis,
                            "handshake intent",
                            (max(8, fw // 2 - 140), fh - 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 200, 255),
                            2,
                        )
                    if now < hint_until_mono and hint_lines:
                        draw_preview_hint_top_strip(vis, hint_lines)
                    cv2.imshow("Reachy Mini — handshake intent", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        stop.set()
                        break
                else:
                    time.sleep(0.02)
        except KeyboardInterrupt:
            stop.set()
        finally:
            if args.preview:
                cv2.destroyAllWindows()
            if not args.no_audio:
                try:
                    mini.media.stop_playing()
                except Exception:
                    pass
            if hand_landmarker is not None:
                hand_landmarker.close()

    print("已退出。")


if __name__ == "__main__":
    main()
