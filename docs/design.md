# Sensory World 设计

## 1. 目标

做一个完全独立的感官世界：

```text
听觉
视觉
人物识别
多模态融合
```

不接入 Chubbyfish / Mao。

## 2. 分层

```text
采集层
  microphone / camera / file
    ↓
信号层
  VAD / 人脸检测 / 图像描述 / 频谱描述
    ↓
身份层
  face embedding / voice embedding
  identity graph
    ↓
融合层
  temporal overlap
  face + voice
    ↓
观察层
  Observation
  SQLite
```

## 3. 身份不是一次匹配

```text
Person
  person_id
  display_name
  aliases
  relationship
  consent

Sample
  modality
  vector
  backend
  quality
```

识别输出：

```json
{
  "person_id": "p_...",
  "confidence": 0.91,
  "unknown": false,
  "reason": "matched",
  "evidence": [
    {"modality": "face", "similarity": 0.91}
  ]
}
```

## 4. 未知与歧义

```text
低于阈值
  → unknown

两个候选人差距小于 margin
  → unknown / ambiguous

face 和 voice 指向不同人
  → unknown / conflict
```

默认：

```text
宁可说“你好”，不要叫错名字。
```

## 5. 融合

```text
face + voice 同一人
  → 提高置信度

只有一个 modality
  → 证据乘 0.65–0.72
  → 低于 fusion_threshold 仍 unknown

时间不重叠
  → 不强行融合
```

## 6. 为什么先 fallback

本地环境没有 torch / insightface / speechbrain。

第一版优先打通：

```text
采集 → 描述 → 匹配 → 观察 → 存储
```

真实模型通过 backend 替换：

```text
face_recognition
insightface
ECAPA-TDNN
faster-whisper
```

fallback 结果始终带：

```json
{"backend": "image-fallback", "quality": 0.25}
```

不允许把 fallback 当 production。

## 7. 阶段

```text
Phase 0  schema + store + consent
Phase 1  WAV / 图片 / CLI
Phase 2  face_recognition / 真实声纹
Phase 3  麦克风 / 摄像头
Phase 4  时间对齐 / fusion
Phase 5  ambient（默认关闭）
```

## 8. 不做的

```text
不接 Chubbyfish
不接 Mao
不上传云端
不保存原始音视频
不自动建立长期关系
不把识别结果直接写人格
```
