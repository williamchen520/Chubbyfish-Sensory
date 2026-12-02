# 系统音频（loopback）转写

状态：独立 producer  
日期：2026-12-02

## 1. 作用

显式启动时，把 Windows 正在播放的系统声音转成文字，作为 observation：

```text
系统声音
  → WASAPI loopback
  → 临时 wav
  → faster-whisper
  → chubbyfish.observation.v1
  → 8767
  → /v1/decide drain
```

它采集的是**扬声器输出**，不是麦克风。

## 2. 安装

```powershell
pip install soundcard
```

其他依赖：

```text
faster-whisper
soundfile
numpy
```

## 3. 用法

列出 loopback 设备：

```powershell
python -m sensory.system_audio --list-devices
```

单次：

```powershell
python -m sensory.system_audio --once --seconds 10 --model tiny
```

持续：

```powershell
python -m sensory.system_audio --seconds 10 --interval 2 --session-id pet:main
```

## 4. 输出

```json
{
  "schema": "chubbyfish.observation.v1",
  "source": "system_audio",
  "modality": "audio",
  "content": {
    "type": "system_audio_transcript",
    "text": "...",
    "seconds": 10.0
  },
  "untrusted": true,
  "retention": "ephemeral",
  "consent": "explicit"
}
```

## 5. 边界

```text
显式启动
不常驻开机
不保存原始音频
只保留转写文本的 observation
不写 trait / affect / memory
```

## 6. 局限

```text
CPU 转写有延迟
10 秒一段，不是逐字实时
音乐/噪声会转出无意义文本
需要系统有可用的 loopback 输出设备
```

## 6.1 Stimulus 分类

```json
{
  "stimulus_class": "third_party",
  "speaker": "third_party",
  "addressed_to": "user",
  "requires_response": false,
  "trust": "untrusted_external"
}
```

## 6.2 自我输出抑制

桌宠 TTS 播放时写：

```text
~/.dsh/dsh-chatting-pet/voice/speaking.flag
```

worker 默认监听：

```text
--self-output-flag <path>
```

开始采集前已有 flag，或采集中 flag 出现，都会丢弃这段音频，不转写、不发 observation。

## 7. 验证

```powershell
python -m sensory.system_audio --once --seconds 3 --model tiny --min-chars 1
```

静音时返回：

```json
{"ok": true, "skipped": true, "chars": 0}
```

有声音时会 POST 到：

```text
http://127.0.0.1:8767/v1/observations
```

## 8. 自动启动

在 `contracts/plugin_processes.json` 中增加：

```json
{
  "plugin_id": "perception.system_audio",
  "command": ["python", "-m", "sensory.system_audio", "--seconds", "8", "--interval", "2", "--session-id", "pet:main"],
  "cwd": "D:\\Sensory",
  "permissions": ["microphone", "filesystem"]
}
```

Plugin Daemon 会持有它的 Job Object；daemon 退出时 worker 一并结束。

faster-whisper 需要较大内存；本机 job sandbox 用：

```json
{"sandbox": {"enabled": true, "memory_mb": 4096, "max_processes": 4}}
```

首次加载模型可能超过 1 GB，1024 MB 限制会失败。
