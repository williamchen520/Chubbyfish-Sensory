# Consent UX 与可见状态

状态：Sensory 插件本地面板  
日期：2026-12-02

## 1. 打开面板

插件运行后打开：

```text
http://127.0.0.1:8770/
```

面板显示：

```text
ACTIVE / PAUSED
capture = false
consent 列表
最近观察
暂停 / 恢复
删除观察
```

当前没有自动采集，所以 `capture` 始终是 `false`；它表示“没有后台摄像头/麦克风循环”。

## 2. API

```http
GET  /v1/status
POST /v1/pause
POST /v1/resume
GET  /v1/consent
POST /v1/consent   {"scope":"vision","mode":"off"}
GET  /v1/observations
DELETE /v1/observations?observation_id=...
```

暂停时：

```http
POST /v1/observe
423 Locked
```

## 3. Consent 模式

```text
off
ptt
explicit
ambient
```

面板只展示和修改，不会绕过 Media root / token 校验。

## 4. 删除

```http
DELETE /v1/observations?observation_id=obs_...
```

删除的是观察记录；person 和 baseline 需要用 CLI 删除。

## 5. 可见性

```text
浏览器面板
  → 状态
  → consent
  → 最近观察
  → 暂停/恢复
```

不是系统级悬浮指示器；那需要桌面 UI 集成。

## 6. 边界

```text
不自动开启摄像头
不自动开启麦克风
不修改 Chubbyfish
不修改 Mao
```

它只让 Sensory 插件的本地状态可见、可停、可删。
