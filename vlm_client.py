"""Qwen3.5-VL（及同类）接入：OpenAI 兼容 chat/completions，支持图像 + 文本。

支持：numpy 图像（RGB/BGR）、或已连接的 ReachyMini 上 ``media.get_frame()`` 当前帧（BGR，与 OpenCV 一致）。

配置从 YAML 或 JSON 读取，路径默认环境变量 VLM_CONFIG，否则 ./config/vlm.yaml。

依赖: pip install requests pyyaml
（仅 JSON 配置时可不装 pyyaml）
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

if TYPE_CHECKING:
    from reachy_mini import ReachyMini
import requests

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None


def load_vlm_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"VLM config not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        if yaml is None:
            raise ImportError("YAML 配置需要安装: pip install pyyaml")
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("VLM config root must be a mapping")
    return data


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _encode_image_jpeg(
    image_rgb: np.ndarray,
    jpeg_quality: int,
    max_side: int,
) -> str:
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image must be HxWx3 uint8 RGB")

    h, w = image_rgb.shape[:2]
    if max_side > 0 and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        import cv2

        image_rgb = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_AREA)

    import cv2

    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(
        ".jpg",
        bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 1, 100))],
    )
    if not ok:
        raise RuntimeError("cv2.imencode failed for JPEG")
    b64 = base64.standard_b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_messages(
    *,
    system_prompt: str | None,
    user_text: str,
    image_data_url: str | None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if image_data_url is None:
        messages.append({"role": "user", "content": user_text})
    else:
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": user_text},
                ],
            }
        )
    return messages


def _resolve_image_for_vlm(
    image_rgb: np.ndarray | None,
    *,
    from_reachy: Any | None,
    image_layout: str | None,
) -> np.ndarray | None:
    """得到 HxWx3 uint8 RGB；无图则 None。"""
    if from_reachy is not None and image_rgb is not None:
        raise ValueError("请只传一种图像来源：image_rgb=... 或 from_reachy=...")

    frame: np.ndarray | None = image_rgb
    default_layout = "rgb"
    if from_reachy is not None:
        frame = from_reachy.media.get_frame()
        if frame is None:
            raise RuntimeError(
                "Reachy media.get_frame() 返回 None；请确认 daemon 已开且 media_backend 可用"
            )
        default_layout = "bgr"  # reachy_mini.media.MediaManager.get_frame() 文档：BGR

    if frame is None:
        return None

    layout = (image_layout if image_layout is not None else default_layout).lower().strip()
    if layout not in ("rgb", "bgr"):
        raise ValueError("image_layout 须为 'rgb' 或 'bgr'")

    arr = np.ascontiguousarray(frame)
    if layout == "bgr":
        import cv2

        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr


class QwenVLClient:
    """调用自部署 VLM（OpenAI 兼容 chat/completions）。"""

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        config: dict[str, Any] | None = None,
    ) -> None:
        if config is not None:
            self._cfg = deepcopy(config)
        else:
            p = config_path or os.environ.get("VLM_CONFIG", "config/vlm.yaml")
            self._cfg = load_vlm_config(p)

    @property
    def raw_config(self) -> dict[str, Any]:
        return deepcopy(self._cfg)

    def complete(
        self,
        prompt: str,
        image_rgb: np.ndarray | None = None,
        *,
        from_reachy: "ReachyMini | None" = None,
        image_layout: str | None = None,
        system_prompt: str | None = ...,
    ) -> str:
        """
        发送用户文本 + 可选图像。

        - ``image_rgb``：HxWx3 uint8，默认按 **RGB**；若实际是 OpenCV BGR，设 ``image_layout='bgr'``。
        - ``from_reachy``：已处于 ``with ReachyMini(media_backend=...)`` 内的实例，取 **当前帧**
          ``media.get_frame()``（``reachy_mini`` 中为 **BGR** uint8）；与 ``image_rgb`` 二选一。
          此来源下若省略 ``image_layout``，默认按 **bgr** 再转为 RGB 送 VLM。

        不传图且不用摄像头时，为纯文本请求。

        ``system_prompt``：未传时使用配置文件；传 ``None`` 表示不带 system 消息。
        """
        rgb = _resolve_image_for_vlm(
            image_rgb,
            from_reachy=from_reachy,
            image_layout=image_layout,
        )

        api = self._cfg.get("api", {})
        model = self._cfg.get("model", {})
        gen = dict(self._cfg.get("generation", {}))
        img_cfg = self._cfg.get("image", {})
        extra = dict(self._cfg.get("extra_request", {}))

        base = str(api.get("base_url", "")).rstrip("/")
        chat_path = str(api.get("chat_path", "/chat/completions"))
        if not base:
            raise ValueError("config api.base_url is required")
        url = base + (chat_path if chat_path.startswith("/") else "/" + chat_path)

        if system_prompt is ...:
            sys_default = self._cfg.get("system_prompt")
            system_prompt = str(sys_default) if sys_default else None
        elif system_prompt == "":
            system_prompt = None

        image_url: str | None = None
        if rgb is not None:
            image_url = _encode_image_jpeg(
                rgb,
                int(img_cfg.get("jpeg_quality", 85)),
                int(img_cfg.get("max_side", 1024)),
            )

        messages = _build_messages(
            system_prompt=system_prompt,
            user_text=prompt,
            image_data_url=image_url,
        )

        stream = bool(gen.pop("stream", False))
        if stream:
            raise NotImplementedError(
                "配置中 generation.stream=true 暂未实现；请改为 false 或自行扩展流式解析。"
            )

        body: dict[str, Any] = {
            "model": str(model.get("name", "")),
            "messages": messages,
            **gen,
        }
        body = _deep_merge(body, extra)

        headers = {"Content-Type": "application/json"}
        key = api.get("api_key") or ""
        if str(key).strip():
            headers["Authorization"] = f"Bearer {key}"

        timeout = float(api.get("timeout_sec", 120))
        verify = api.get("verify_tls", True)
        resp = requests.post(
            url,
            headers=headers,
            json=body,
            timeout=timeout,
            verify=verify,
        )
        if not resp.ok:
            raise RuntimeError(
                f"VLM HTTP {resp.status_code}: {resp.text[:2000]}"
            )
        data = resp.json()
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"Unexpected VLM response shape: {data!r}") from e

    def complete_from_camera(
        self,
        mini: "ReachyMini",
        prompt: str,
        *,
        image_layout: str | None = None,
        system_prompt: str | None = ...,
    ) -> str:
        """等价于 ``complete(prompt, from_reachy=mini, image_layout=image_layout, ...)``。"""
        return self.complete(
            prompt,
            None,
            from_reachy=mini,
            image_layout=image_layout,
            system_prompt=system_prompt,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="测试 VLM 配置")
    parser.add_argument(
        "--config",
        default=os.environ.get("VLM_CONFIG", "config/vlm.yaml"),
        help="YAML/JSON 配置文件路径",
    )
    parser.add_argument("--prompt", default="请简要描述这张图像。", help="用户文本")
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--image",
        default="",
        help="本地图像路径；与 --reachy 互斥；都省略则纯文本",
    )
    src.add_argument(
        "--reachy",
        action="store_true",
        help="从 Reachy Mini 摄像头取一帧（需已连 daemon，默认 media_backend=default）",
    )
    args = parser.parse_args()

    client = QwenVLClient(config_path=args.config)
    if args.reachy:
        from reachy_mini import ReachyMini

        with ReachyMini(media_backend="default") as mini:
            out = client.complete_from_camera(mini, args.prompt)
    elif args.image:
        import cv2

        bgr = cv2.imread(args.image)
        if bgr is None:
            raise SystemExit(f"无法读取图像: {args.image}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = client.complete(args.prompt, rgb)
    else:
        out = client.complete(args.prompt, None)
    print(out)


if __name__ == "__main__":
    main()
