# Sensory → Chubbyfish adapter

状态：显式桥接，不自动接入  
日期：2026-12-02

## 1. 作用

```text
Sensory World observation
  → chubbyfish.observation.v1
  → out-of-process observation host
```

它不写 Chubbyfish 状态，也不自动调用 `/v1/decide`。

## 2. 转换

```json
{
  "schema": "chubbyfish.observation.v1",
  "source": "sensory.face",
  "modality": "face",
  "started_at": "...",
  "content": {
    "backend": "insightface:buffalo_s",
    "quality": 0.95,
    "sensory_person_id": "p_..."
  },
  "person_claim": {
    "person_id": "p_...",
    "confidence": 0.99,
    "unknown": false
  },
  "consent": "explicit",
  "retention": "ephemeral",
  "untrusted": true
}
```

`person_id` 是 Sensory 身份图里的 id，不会被自动映射到 Chubbyfish `user_id`。

## 3. 使用

```powershell
python -m sensory.adapter `
  --db sensory.db `
  --host http://127.0.0.1:8767 `
  --session-id mao `
  --image D:\path\alice.jpg
```

带声音：

```powershell
python -m sensory.adapter `
  --db sensory.db `
  --host http://127.0.0.1:8767 `
  --session-id mao `
  --image D:\path\alice.jpg `
  --wav D:\path\alice.wav `
  --transcript "你好"
```

只打印，不发送：

```powershell
python -m sensory.adapter ... --print-only
```

## 4. 调用方

```text
adapter
  → POST host /v1/observations

调用方
  → GET host /v1/observations
  → POST core /v1/decide {"observations": [...]}
```

core 不会自动轮询 host。

## 5. 隐私

```text
adapter 只发送 embedding 结果、person_claim、转写
不发送原始图片/音频
consent 必须显式
```

## 6. 测试

```text
to_chubbyfish 转换
POST host
token header
```
