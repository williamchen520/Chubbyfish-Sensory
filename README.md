# Sensory World

独立的声音 / 视觉 / 人物识别实验世界。

**默认不连接 Chubbyfish；只有显式的 adapter / capture worker 才会投递 observation。**  
运行时不上传，没有云端识别，没有共享数据库。模型首次下载除外。

```text
麦克风 / 摄像头 / WAV / 图片
  → 本进程
  → 声纹 / 人脸 / 转写 / 融合
  → 本地 SQLite + JSON 观察
```

## 1. 当前状态

```text
可运行：
  人物建档
  人脸/声纹样本
  face / voice / fusion 观察
  语气（prosody）与表情（expression）弱证据
  文本/语气/表情 late fusion（弱证据）
  未知与冲突处理
  consent 开关
  SQLite 本地存储
  CLI

本机已安装：
  InsightFace buffalo_s（512 维人脸 embedding）
  Resemblyzer（256 维声纹 embedding）
  语气特征（pitch / energy / rate，numpy）
  表情弱证据（MediaPipe FaceLandmarker blendshapes）
  opencv-python-headless（摄像头截帧）
  sounddevice（麦克风采集）

本地 ASR：
  faster-whisper（可选，模型按需下载）

仍保留 fallback：
  image-fallback（图像描述子，不是人脸识别）
  spectral-fallback（频谱描述子，不是生产声纹）
```

fallback 只在真实模型不可用或检测不到人脸时兜底，不应作为真实人物识别依据。

## 2. 安装

核心依赖：

```powershell
pip install -e .
```

可选：

```powershell
pip install -r requirements-optional.txt
```

检查后端：

```powershell
python -m sensory.cli doctor
```

## 3. 快速开始

```powershell
cd D:\Sensory

python -m sensory.cli init

python -m sensory.cli consent --scope identity --mode explicit
python -m sensory.cli consent --scope vision --mode explicit
python -m sensory.cli consent --scope audio --mode explicit

python -m sensory.cli enroll `
  --name Alice `
  --face D:\path\alice.jpg `
  --voice D:\path\alice.wav
```

识别一张图：

```powershell
python -m sensory.cli look --image D:\path\alice.jpg
```

摄像头单帧（需要 opencv）：

```powershell
python -m sensory.cli look --camera
```

识别一段声音：

```powershell
python -m sensory.cli hear --wav D:\path\alice.wav --transcript "你好"
```

本地 ASR：

```powershell
python -m sensory.cli hear `
  --wav D:\path\alice.wav `
  --local-asr `
  --asr-model tiny
```

带外部 ASR：

```powershell
python -m sensory.cli hear `
  --wav D:\path\alice.wav `
  --asr-command "whisper {audio} --language zh --output_format txt"
```

麦克风一次采集（需要 sounddevice）：

```powershell
python -m sensory.cli listen --seconds 3 --asr-command "whisper {audio} --language zh"
```

融合：

```powershell
python -m sensory.cli fusion `
  --image D:\path\alice.jpg `
  --wav D:\path\alice.wav
```

建立个人基线：

```powershell
python -m sensory.cli baseline `
  --name Alice `
  --wav D:\path\neutral.wav `
  --image D:\path\neutral.jpg
```

基线只保存特征统计量，不保存原始音视频。已知人物时 adapter 会自动使用相对基线。

单独查看语气/表情：

```powershell
python -m sensory.cli prosody --wav D:\path\voice.wav
python -m sensory.cli expression --image D:\path\face.jpg
```

多模态融合会写入 observation：

```text
content.text_signal
content.affect_fusion
content.text = "表情：...；语气：...；综合：..."
```

眨眼活体：

```http
POST /v1/liveness  {"frames":6,"interval":0.35}
```

输出 `liveness.passed`，只是弱证据，不是安全级 anti-spoof。详见 `docs/liveness.md`。

显式采集：

```text
http://127.0.0.1:8770/
  拍一帧
  录 3 秒
  都来
```

```http
POST /v1/capture  {"session_id":"mao","mode":"face","seconds":3}
```

临时媒体分析后删除。详见 `docs/capture.md`。

本地状态面板：

```text
http://127.0.0.1:8770/
```

```text
ACTIVE / PAUSED
consent 列表
最近观察
暂停 / 恢复 / 删除
```

API 与边界见 `docs/consent_ux.md`。

评测：

```powershell
python -m sensory.evaluate --manifest eval.json --out eval-result.json
```

输出 identity FAR/FRR、text accuracy、expression accuracy。详见 `docs/evaluation.md`。

作为本地插件服务运行：

```powershell
python -m sensory.plugin_server `
  --db sensory.db `
  --media-root D:\Sensory\media `
  --observation-host http://127.0.0.1:8767 `
  --port 8770
```

```http
GET  /health
POST /v1/observe  {"session_id":"mao","image":"...","wav":"..."}
```

只允许 `--media-root` 内的本地文件，不接收上传。详见 `docs/plugin_server.md`。

发送到 Chubbyfish observation host：

```powershell
python -m sensory.adapter `
  --db sensory.db `
  --host http://127.0.0.1:8767 `
  --session-id mao `
  --image D:\path\alice.jpg
```

只打印，不发送：

```powershell
python -m sensory.adapter ... --print-only
```

持续投递模式：

```powershell
python -m sensory.adapter `
  --db sensory.db `
  --host http://127.0.0.1:8767 `
  --session-id mao `
  --watch-dir D:\Sensory\capture `
  --watch-interval 3
```

外部采集进程持续写入：

```text
D:\Sensory\capture\latest.jpg
D:\Sensory\capture\latest.wav
```

adapter 检测到 image/wav 的 mtime 变化后：

```text
process -> observation -> POST 8767
```

adapter 不拥有摄像头/麦克风，不保留原始文件；
采集与 consent 由外部进程负责。

独立采集 worker：

```powershell
python -m sensory.capture_worker `
  --db sensory.db `
  --out-dir D:\Sensory\capture `
  --interval 2 `
  --seconds 1.5
```

它只写：

```text
capture\latest.jpg
capture\latest.wav
```

不保留历史帧/历史音频。需要先开启：

```text
consent --scope vision --mode explicit
consent --scope audio --mode explicit
```

完整链路：

```text
capture_worker
  -> latest.jpg / latest.wav
  -> adapter --watch-dir
  -> 8767
  -> /v1/decide
```

查看：

```powershell
python -m sensory.cli persons
python -m sensory.cli observations
```

删除：

```powershell
python -m sensory.cli delete-person --name Alice
```

## 4. 隐私

```text
默认全部 off
必须先设置 consent
原始图片/音频不写入数据库
只保存 embedding、转写和元数据
临时文件由调用方删除
没有云端上传
删除 person 会级联删除 face/voice 样本
```

## 5. 数据

```text
persons
samples
observations
consent
```

观察内容示例：

```json
{
  "modality": "fusion",
  "person_id": "p_...",
  "confidence": 0.88,
  "unknown": false,
  "content": {
    "transcript": "你好",
    "temporal_overlap": true
  },
  "untrusted": true
}
```

## 6. 边界

```text
不写 Chubbyfish
不写 Mao
不生成 prompt
不修改 affect
不自动建立长期记忆
```

它只产出 Observation，未来是否接入由别的适配器决定。

## 7. 测试

```powershell
python -m unittest discover -s tests -v
```

当前：35 个测试。

## 8. 目录

```text
sensory/
  models.py         Person / Observation / Consent / IdentityClaim
  store.py          SQLite
  vectors.py        cosine / normalize
  consent.py        consent gate
  capabilities.py   后端可用性检查
  vision.py         图像描述子 / 可选人脸
  audio.py          WAV / VAD / 频谱描述子 / 可选麦克风
  identity.py       face/voice 匹配 + 融合
  observations.py   生成观察
  cli.py            命令行
  adapter.py        → Chubbyfish observation adapter
  prosody.py        语气/韵律特征
  expression.py     MediaPipe 表情弱证据 + fallback
  asr.py            faster-whisper 本地转写
  plugin_server.py  本地 HTTP 插件（8770）
  evaluate.py       FAR/FRR / 弱信号评测
  affect.py         文本词典 + 多模态 late fusion
  baseline          个人基线（SQLite baselines）
tests/
  test_sensory.py
docs/
  design.md
  privacy.md
```

系统音频（loopback）：

```powershell
python -m sensory.system_audio --list-devices
python -m sensory.system_audio --once --seconds 10 --model tiny
```

它会采集扬声器输出、转写、POST 到 8767。详见 `docs/system_audio.md`。

