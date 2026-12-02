# 隐私与安全

## 默认

```text
audio = off
vision = off
identity = off
```

没有 consent，任何观察都会失败。

## Consent 模式

```text
off       不采集
ptt       按键说话/单次
explicit  单次明确请求
ambient   显式开启的持续模式
```

`ambient` 不会被普通单次请求自动满足。

## 原始数据

```text
原始图片：不写入 DB
原始音频：不写入 DB
临时文件：调用方删除
观察：只保存描述、embedding、转写、元数据
```

## 删除

```powershell
python -m sensory.cli delete-person --name Alice
```

删除：

```text
person
face samples
voice samples
该 person 的 observations
```

## 不做

```text
不上传原始音视频
不识别未同意的第三方
不把生物特征当普通文本
不自动把 person_id 映射到 Chubbyfish user_id
```

## 审计

每次观察保存：

```text
modality
timestamp
backend
confidence
unknown
evidence
consent
```

不保存原始像素/波形。

## 未来接入 Chubbyfish

只能通过 adapter：

```text
Observation
  → adapter
  → 未来的 sensory endpoint
```

adapter 不等于自动授权；仍需要用户确认和新的 consent。
