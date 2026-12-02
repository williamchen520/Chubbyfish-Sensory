# 语气与表情证据

状态：感知模块 Phase 2  
日期：2026-12-02

## 1. 边界

这不是情绪识别器。

```text
输出的是：
  pitch / energy / rate
  mouth-width heuristic
  confidence / quality
  weak hints

不是：
  “她很生气”
  “他在撒谎”
  “她抑郁”
```

所有结果都必须由 Chubbyfish 当作弱证据，而不是事实。

## 2. 单独使用

```powershell
python -m sensory.cli prosody --wav D:\path\voice.wav
python -m sensory.cli expression --image D:\path\face.jpg
```

## 3. 语气输出

```json
{
  "available": true,
  "kind": "prosody",
  "backend": "numpy-autocorrelation",
  "features": {
    "pitch_mean_hz": 220.4,
    "pitch_cv": 0.0068,
    "energy_cv": 0.0062,
    "rate_proxy": 0.0
  },
  "tension_hint": 0.249,
  "arousal_hint": 0.12,
  "valence_hint": 0.0,
  "confidence": 0.348
}
```

`valence_hint` 固定为 0：当前没有可靠的中文语音效价模型，不假装估了。

## 4. 表情输出

```json
{
  "available": true,
  "kind": "expression",
  "backend": "insightface:kps-heuristic",
  "features": {
    "mouth_eye_ratio": 1.0244,
    "mouth_face_ratio": 0.4786
  },
  "smile_hint": 0.213,
  "expression_hint": "neutral",
  "confidence": 0.339
}
```

使用的是 InsightFace 5 点关键点的嘴宽比例，不是 AU 检测，也不是表情分类器。

## 5. Adapter

`python -m sensory.adapter` 默认会附加：

```text
content.prosody
content.expression
content.text = "表情：...；语气：..."
```

关闭：

```text
--no-prosody
--no-expression
```

`content.text` 让现有 Chubbyfish core 直接显示：

```text
【观察】
[fusion] 表情：neutral；语气：偏低
```

core 不需要改。

## 6. 局限

```text
单一 5 点关键点
无 AU
无基线校准
无情绪分类器
强光/口罩/角度会影响
```

所以置信度上限刻意压低。

## 7. 下一阶段

```text
MediaPipe Face Mesh / OpenFace AU
person-specific baseline
prosody + text sentiment
calibration / ECE
```


## 8. 个人基线

`baseline` 表保存 prosody/expression 的特征统计量。已知人物时 adapter 自动使用相对基线，未知人物回退群体阈值。详见 `docs/baseline.md`。
