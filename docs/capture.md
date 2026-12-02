# 显式采集

状态：Sensory 插件  
日期：2026-12-02

## 1. 作用

面板/HTTP 触发一次：

```text
摄像头一帧
麦克风 3 秒
或两者
```

不是 always-on。

## 2. 前提

```text
consent identity = explicit
face  → consent vision
voice → consent audio
```

缺少时直接拒绝。

## 3. API

```http
POST /v1/capture
{
  "session_id": "mao",
  "mode": "face",     // face | voice | both
  "seconds": 3,
  "local_asr": true
}
```

返回：

```json
{
  "posted": true,
  "captured": {
    "mode": "face",
    "image": true,
    "wav": false,
    "seconds": 3
  }
}
```

## 4. 面板

```text
http://127.0.0.1:8770/
```

按钮：

```text
拍一帧
录 3 秒
都来
```

## 5. 临时文件

```text
frame.jpg / capture-*.wav
  → 生成在 media-root
  → 分析后 finally 删除
```

失败也会删除。

## 6. 暂停

`PAUSED` 时：

```text
POST /v1/capture
423 Locked
```

## 7. 边界

```text
显式按钮/请求
不后台循环
不自动上传
不写 core
```

如果摄像头/麦克风不可用，返回明确错误，不会伪造数据。
