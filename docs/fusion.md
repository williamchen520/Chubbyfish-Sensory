# 多模态弱证据融合

状态：感知模块  
日期：2026-12-02

## 1. 输入

```text
text_signal   ← transcript 的词典效价
prosody       ← 音高/能量/语速
expression    ← MediaPipe blendshapes
```

三者都是弱证据。

## 2. 文本

`sensory/affect.py` 内置一个小型中文词典：

```text
正向词
负向词
否定前缀
程度副词
感叹号
```

输出：

```json
{
  "kind": "text",
  "backend": "lexicon-v1",
  "valence_hint": 0.4,
  "arousal_hint": 0.15,
  "confidence": 0.31
}
```

这不是语言模型，只是可解释的 baseline。

## 3. 融合

```text
valence:
  text 0.55
  expression 0.25

arousal:
  prosody 0.60
  text 0.20
  expression 0.15

tension:
  prosody 0.60
  expression frown 0.20
```

输出：

```json
{
  "kind": "affect_fusion",
  "valence_hint": -0.2,
  "arousal_hint": 0.6,
  "tension_hint": 0.7,
  "confidence": 0.42,
  "conflict": true,
  "conflict_reason": "negative text with smile",
  "evidence": [
    {"modality": "text", "confidence": 0.31},
    {"modality": "expression", "confidence": 0.6},
    {"modality": "prosody", "confidence": 0.4}
  ]
}
```

## 4. 冲突

```text
文本偏负 + 表情明显微笑
  → conflict

文本偏正 + 明显皱眉
  → conflict
```

冲突不是“谁对谁错”，而是提示：

```text
她可能只是在礼貌微笑
也可能在说反话
也可能文本词典错了
```

## 5. Adapter

`sensory.adapter` 自动附加：

```text
content.text_signal
content.affect_fusion
content.text = "表情：...；综合：..."
```

core 仍然只消费 `content.text`，不需要改。

## 6. 局限

```text
词典覆盖有限
否定只做前缀
反讽识别弱
表情/语气只能提供线索
```

置信度上限 0.6。

## 7. 原则

```text
不输出“用户情绪 = 愤怒”
只输出“文本偏负 / 语气偏紧 / 表情微笑 / 模态冲突”
```

最终解释权留给心智引擎和用户确认。
