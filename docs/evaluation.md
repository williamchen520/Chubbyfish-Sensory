# 评测与校准

状态：Sensory 评测工具  
日期：2026-12-02

## 1. 目标

先证明“有多准”，再加模型。

```text
identity: FAR / FRR / unknown
text signal: accuracy
expression: accuracy
latency
```

## 2. Manifest

```json
{
  "persons": {
    "Alice": {
      "face": ["alice1.jpg"],
      "voice": ["alice1.wav"]
    }
  },
  "identity_probes": [
    {"modality": "face", "path": "alice2.jpg", "expected": "Alice"},
    {"modality": "face", "path": "stranger.jpg", "expected": "unknown"}
  ],
  "text_cases": [
    {"text": "我很开心", "label": "positive"},
    {"text": "我不开心", "label": "negative"},
    {"text": "今天下雨", "label": "neutral"}
  ],
  "expression_cases": [
    {"path": "smile.jpg", "label": "smile"},
    {"path": "neutral.jpg", "label": "neutral"}
  ]
}
```

## 3. 运行

```powershell
python -m sensory.evaluate --manifest eval.json --out eval-result.json
```

可选：

```json
{"db_path": "D:\\Sensory\\out\\eval.db"}
```

不提供时使用临时 SQLite。

## 4. Identity 指标

```text
accuracy
false_reject
false_accept
frr = false_reject / known
far  = false_accept / unknown
wrong_person
latency_ms
```

## 5. 弱信号指标

文本：

```text
valence >= +0.15  → positive
valence <= -0.15  → negative
else              → neutral
```

表情：

```text
expression_hint == label
```

## 6. 重要

```text
这不是标准数据集评测
只是本地回归/校准工具
样本少时 FAR/FRR 波动很大
```

下一步才适合扩大数据集。
