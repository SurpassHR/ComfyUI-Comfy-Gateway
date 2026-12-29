# ComfyUI Comfy Gateway Nodes

标准输入/输出节点包，供 `comfy-gateway` 严格识别工作流使用。网关只认这里定义的 `CGW*` 节点类，不再猜测其他节点的标题或类型。

## 节点

输入：
- `CGWInputText` / `CGWInputInt` / `CGWInputFloat` / `CGWInputBool`
- `CGWInputImage` / `CGWInputMask` / `CGWInputAudio` / `CGWInputVideo`
- `CGWInputImages`: 有序多图输入，最多 9 张，前端按连线自动扩展 image0…image8 输出端口

输出：
- `CGWOutputImage` / `CGWOutputText` / `CGWOutputAudio` / `CGWOutputVideo`

契约版本探针：`CGWContractV1`。

所有输入节点都有 `name` 和 `value` 两个 widget；网关按 `name` 识别参数名，并按需覆盖 `value`。输出节点负责落盘并返回 ComfyUI history 输出，网关只从这些节点收集产物。

## 安装

把本目录放到 ComfyUI 的 `custom_nodes/ComfyUI-Comfy-Gateway` 下，重启 ComfyUI：

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/SurpassHR/ComfyUI-Comfy-Gateway.git
```

依赖：ComfyUI 自带环境（Pillow、numpy、torch）。`CGWInputVideo` 和 `CGWOutputVideo` 需要 `opencv-python` 与系统 `ffmpeg`；默认读取 PATH 里的 `ffmpeg`，可用环境变量 `CGW_FFMPEG` 指定路径。

## 契约

- 每个输入节点 `name` 必须唯一且非空。
- 工作流至少包含一个标准输出节点。
- 媒体输入文件放在 ComfyUI 的 `input` 目录，`value` 写文件名（可带子目录）。
- 输出文件写入 ComfyUI 的 `output/cgw` 子目录，并由节点的 `ui` 返回值交给 history。
