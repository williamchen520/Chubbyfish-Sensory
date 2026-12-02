# 本地 ASR

状态：可选后端，已安装  
日期：2026-12-02

## 1. 作用

```text
WAV
  → faster-whisper
  → transcript + confidence
```

用于 `hear` / `listen` / `adapter`，替代外部 `--asr-command`。

## 2. 安装

```powershell
pip install "faster-whisper>=1.2" "av<19"
```

`faster-whisper` 1.2.1 与 `av 19` 不兼容，当前固定 `av<19`。

## 3. CLI

```powershell
python -m sensory.cli hear `
  --wav D:\path\voice.wav `
  --local-asr `
  --asr-model tiny
```

麦克风：

```powershell
python -m sensory.cli listen --seconds 3 --local-asr
```

Adapter：

```powershell
python -m sensory.adapter `
  --db sensory.db `
  --host http://127.0.0.1:8767 `
  --session-id mao `
  --wav voice.wav `
  --local-asr `
  --asr-model tiny
```

## 4. 模型

```text
tiny   最快，中文准确率一般
base   折中
small  更准，CPU 更慢
```

首次使用会下载到 HuggingFace cache，不提交仓库。

## 5. 输出

```json
{
  "backend": "faster-whisper:tiny",
  "language": "zh",
  "text": "你好,我是小非语,今天有点累",
  "confidence": 0.587
}
```

`tiny` 会把“小肥鱼”识别成“小非语”，这是模型限制，不是流程错误。

## 6. 隐私

```text
本地 CPU
不上传音频
模型缓存只在本地
原始 WAV 由调用方删除
```

## 7. 回退

```text
faster-whisper 不可用
  → 使用 --asr-command
  → 或只用 --transcript
```
