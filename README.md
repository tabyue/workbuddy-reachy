# WorkBuddy — Reachy Mini 脚本

本仓库为在 [Reachy Mini](https://github.com/pollen-robotics/reachy_mini) 之上的小工具与配置示例。

## 依赖

- Python 3.10+（示例环境：`conda` 中 `reachy_mini`）
- 已安装并可导入的 `reachy_mini`（见官方仓库或 `pip install reachy-mini`）
- 各脚本额外依赖见 `requirements.txt`

## 文件说明

| 文件 | 说明 |
|------|------|
| `head_follow_person.py` | 握手意图检测、可选预览与语音「你好」 |
| `vlm_client.py` | 自部署 VLM（OpenAI 兼容）文本 + 图像调用 |
| `config/vlm_config.example.yaml` | VLM 配置模板，复制为 `config/vlm.yaml` 后填写 |

## 配置 VLM

```bash
cp config/vlm_config.example.yaml config/vlm.yaml
# 编辑 config/vlm.yaml 中的 base_url、模型名等
```

## 许可证

本目录内由你编写的脚本以你选择的许可证为准；`reachy_mini` 遵循其上游仓库许可证。
