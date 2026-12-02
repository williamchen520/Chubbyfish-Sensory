# 眨眼活体弱证据

状态：Sensory 插件  
日期：2026-12-02

## 1. 作用

通过短帧序列检查一次眨眼：

```text
eyeBlink baseline
  → peak
  → recover
```

输出：

```json
{
  "available": true,
  "passed": true,
  "baseline": 0.05,
  "peak": 0.65,
  "recovered": true,
  "confidence": 0.44
}
```

## 2. API

```http
POST /v1/liveness
{
  "frames": 6,
  "interval": 0.35
}
```

需要：

```text
consent identity = explicit
consent vision = explicit
```

返回：

```json
{
  "ok": true,
  "liveness": {...},
  "frames": 6,
  "summary": "活体：通过"
}
```

## 3. 面板

```text
http://127.0.0.1:8770/
```

按钮：

```text
眨眼活体
```

## 4. 临时帧

```text
media-root/liveness-*.jpg
  → 分析后 finally 删除
```

## 5. 局限

```text
单次眨眼挑战
不是安全级 anti-spoof
不能防高质量视频回放
不能防 3D 面具
```

所以只作为**弱证据**，不能单独用于身份确认。

## 6. 不做的

```text
不后台持续采集
不自动判断“真人”
不把 liveness 写长期记忆
```
