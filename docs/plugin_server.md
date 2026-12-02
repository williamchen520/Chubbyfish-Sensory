# Sensory HTTP 插件

状态：本地插件服务  
日期：2026-12-02  
端口：`8770`

## 1. 作用

把 Sensory World 暴露成插件进程：

```text
Chubbyfish Plugin Supervisor
  → /health
  → /v1/observe
```

它不自己采集摄像头/麦克风；只分析 `--media-root` 下的本地文件，然后：

```text
Sensory analysis
  → observation
  → POST 8767 host
```

## 2. 启动

```powershell
python -m sensory.plugin_server `
  --db sensory.db `
  --media-root D:\Sensory\media `
  --observation-host http://127.0.0.1:8767 `
  --port 8770
```

## 3. API

健康：

```http
GET /health
```

观察：

```http
POST /v1/observe
{
  "session_id": "mao",
  "image": "D:\\Sensory\\media\\alice.jpg",
  "wav": "D:\\Sensory\\media\\alice.wav",
  "transcript": "",
  "local_asr": true,
  "asr_model": "tiny"
}
```

只允许 `--media-root` 内的文件。

显式采集：

```http
POST /v1/capture
{"session_id":"mao","mode":"face","seconds":3}
```

临时文件分析后删除。详见 `docs/capture.md`。

## 4. 认证

插件自身：

```powershell
$env:SENSORY_PLUGIN_TOKEN = "secret"
```

请求：

```http
Authorization: Bearer secret
```

host token：

```powershell
$env:CHUBBYFISH_PLUGIN_TOKEN = "..."
```

## 5. 返回

```json
{
  "ok": true,
  "posted": true,
  "host_result": {"ok": true, "queued": 1},
  "observation": {
    "schema": "chubbyfish.observation.v1",
    "source": "sensory.fusion",
    "content": {
      "text": "表情：...；语气：...；综合：...",
      "affect_fusion": {...}
    }
  }
}
```

## 6. Manifest

```text
contracts/perception.sensory.json
```

包含 capabilities / permissions / emits。

## 7. 安全

```text
只读 media-root
不接收原始上传
不自动采集
本地 HTTP
不写 Chubbyfish DB
```

## 8. 与 supervisor

```text
PluginProcessManager
  → 启动 sensory.plugin_server
  → 8770

PluginSupervisor
  → GET /health
  → POST /v1/observe
```

两者仍然需要显式配置，不会自动接入主实验。
