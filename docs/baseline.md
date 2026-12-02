# 个人基线校准

状态：感知模块  
日期：2026-12-02

## 1. 为什么需要

同一个人的语气特征差异很大：

```text
pitch baseline
energy variability
speech rate
mouth width
```

没有基线时，所有阈值都是群体默认值。  
有基线后，可以问：

```text
“比她自己平时更紧吗？”
```

而不是：

```text
“音高超过 200Hz 就是紧张”
```

## 2. 建立基线

```powershell
python -m sensory.cli baseline `
  --name Alice `
  --wav D:\path\alice_neutral.wav `
  --image D:\path\alice_neutral.jpg
```

支持多个样本：

```powershell
python -m sensory.cli baseline --name Alice `
  --wav neutral1.wav --wav neutral2.wav `
  --image neutral1.jpg --image neutral2.jpg
```

要求：

```text
person 已存在
consent identity = explicit
```

## 3. 存储

```text
baselines(
  person_id,
  modality,        -- prosody | expression
  features JSON,
  updated_at,
  PRIMARY KEY(person_id, modality)
)
```

保存的是特征统计量，不是原始音频/图片。

## 4. 输出变化

语气：

```json
{
  "baseline_used": true,
  "baseline_delta": {
    "pitch_cv_z": 1.2,
    "energy_cv_z": 0.4,
    "rate_z": -0.2
  }
}
```

表情：

```json
{
  "baseline_used": true,
  "baseline_delta": {"mouth_eye_ratio": 0.03}
}
```

## 5. 使用

Adapter 在已知人物时自动读取基线：

```text
observe
  → person_id
  → baseline
  → relative prosody/expression
  → content.text
```

未知人物：

```text
no baseline
  → 群体默认阈值
  → 低置信度
```

## 6. 局限

```text
基线样本必须干净
情绪状态会污染基线
人物外观/设备/房间变化会漂移
需要定期重建
```

建议：

```text
中性语音 2–5 段
中性正脸 2–5 张
不同日期重建
```

## 7. 隐私

```text
原始样本不写入 DB
只保存特征均值
删除 person 时级联删除 baseline
```
