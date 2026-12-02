# Sensory World

ç‹¬ç«‹çš„å£°éŸ³ / è§†è§‰ / äººç‰©è¯†åˆ«å®žéªŒä¸–ç•Œã€‚

**å®ƒä¸è¿žæŽ¥ Chubbyfishï¼Œä¹Ÿä¸è¿žæŽ¥ Maoã€‚**  
æ²¡æœ‰ç½‘ç»œè°ƒç”¨ï¼Œæ²¡æœ‰äº‘ç«¯ä¸Šä¼ ï¼Œæ²¡æœ‰å…±äº«æ•°æ®åº“ã€‚

```text
éº¦å…‹é£Ž / æ‘„åƒå¤´ / WAV / å›¾ç‰‡
  â†’ æœ¬è¿›ç¨‹
  â†’ å£°çº¹ / äººè„¸ / è½¬å†™ / èžåˆ
  â†’ æœ¬åœ° SQLite + JSON è§‚å¯Ÿ
```

## 1. å½“å‰çŠ¶æ€

```text
å¯è¿è¡Œï¼š
  äººç‰©å»ºæ¡£
  äººè„¸/å£°çº¹æ ·æœ¬
  face / voice / fusion è§‚å¯Ÿ
  æœªçŸ¥ä¸Žå†²çªå¤„ç†
  consent å¼€å…³
  SQLite æœ¬åœ°å­˜å‚¨
  CLI

å¯é€‰åŽç«¯ï¼š
  face_recognitionï¼ˆçœŸå®žäººè„¸ embeddingï¼‰
  sounddeviceï¼ˆéº¦å…‹é£Žé‡‡é›†ï¼‰
  opencv-python-headlessï¼ˆæ‘„åƒå¤´æˆªå¸§ï¼‰
  å¤–éƒ¨ ASR å‘½ä»¤ï¼ˆwhisper ç­‰ï¼‰

å†…ç½® fallbackï¼š
  image-fallbackï¼ˆå›¾åƒæè¿°å­ï¼Œä¸æ˜¯äººè„¸è¯†åˆ«ï¼‰
  spectral-fallbackï¼ˆé¢‘è°±æè¿°å­ï¼Œä¸æ˜¯ç”Ÿäº§å£°çº¹ï¼‰
```

fallback åªç”¨äºŽæ‰“é€šé“¾è·¯å’Œæµ‹è¯•ï¼Œä¸åº”ä½œä¸ºçœŸå®žäººç‰©è¯†åˆ«ä¾æ®ã€‚

## 2. å®‰è£…

æ ¸å¿ƒä¾èµ–ï¼š

```powershell
pip install -e .
```

å¯é€‰ï¼š

```powershell
pip install -r requirements-optional.txt
```

æ£€æŸ¥åŽç«¯ï¼š

```powershell
python -m sensory.cli doctor
```

## 3. å¿«é€Ÿå¼€å§‹

```powershell
cd D:\Sensory

python -m sensory.cli init

python -m sensory.cli consent --scope identity --mode explicit
python -m sensory.cli consent --scope vision --mode explicit
python -m sensory.cli consent --scope audio --mode explicit

python -m sensory.cli enroll `
  --name Alice `
  --face D:\path\alice.jpg `
  --voice D:\path\alice.wav
```

è¯†åˆ«ä¸€å¼ å›¾ï¼š

```powershell
python -m sensory.cli look --image D:\path\alice.jpg
```

æ‘„åƒå¤´å•å¸§ï¼ˆéœ€è¦ opencvï¼‰ï¼š

```powershell
python -m sensory.cli look --camera
```

è¯†åˆ«ä¸€æ®µå£°éŸ³ï¼š

```powershell
python -m sensory.cli hear --wav D:\path\alice.wav --transcript "ä½ å¥½"
```

å¸¦å¤–éƒ¨ ASRï¼š

```powershell
python -m sensory.cli hear `
  --wav D:\path\alice.wav `
  --asr-command "whisper {audio} --language zh --output_format txt"
```

éº¦å…‹é£Žä¸€æ¬¡é‡‡é›†ï¼ˆéœ€è¦ sounddeviceï¼‰ï¼š

```powershell
python -m sensory.cli listen --seconds 3 --asr-command "whisper {audio} --language zh"
```

èžåˆï¼š

```powershell
python -m sensory.cli fusion `
  --image D:\path\alice.jpg `
  --wav D:\path\alice.wav
```

æŸ¥çœ‹ï¼š

```powershell
python -m sensory.cli persons
python -m sensory.cli observations
```

åˆ é™¤ï¼š

```powershell
python -m sensory.cli delete-person --name Alice
```

## 4. éšç§

```text
é»˜è®¤å…¨éƒ¨ off
å¿…é¡»å…ˆè®¾ç½® consent
åŽŸå§‹å›¾ç‰‡/éŸ³é¢‘ä¸å†™å…¥æ•°æ®åº“
åªä¿å­˜ embeddingã€è½¬å†™å’Œå…ƒæ•°æ®
ä¸´æ—¶æ–‡ä»¶ç”±è°ƒç”¨æ–¹åˆ é™¤
æ²¡æœ‰äº‘ç«¯ä¸Šä¼ 
åˆ é™¤ person ä¼šçº§è”åˆ é™¤ face/voice æ ·æœ¬
```

## 5. æ•°æ®

```text
persons
samples
observations
consent
```

è§‚å¯Ÿå†…å®¹ç¤ºä¾‹ï¼š

```json
{
  "modality": "fusion",
  "person_id": "p_...",
  "confidence": 0.88,
  "unknown": false,
  "content": {
    "transcript": "ä½ å¥½",
    "temporal_overlap": true
  },
  "untrusted": true
}
```

## 6. è¾¹ç•Œ

```text
ä¸å†™ Chubbyfish
ä¸å†™ Mao
ä¸ç”Ÿæˆ prompt
ä¸ä¿®æ”¹ affect
ä¸è‡ªåŠ¨å»ºç«‹é•¿æœŸè®°å¿†
```

å®ƒåªäº§å‡º Observationï¼Œæœªæ¥æ˜¯å¦æŽ¥å…¥ç”±åˆ«çš„é€‚é…å™¨å†³å®šã€‚

## 7. æµ‹è¯•

```powershell
python -m unittest discover -s tests -v
```

å½“å‰ï¼š7 ä¸ªæµ‹è¯•ã€‚

## 8. ç›®å½•

```text
sensory/
  models.py         Person / Observation / Consent / IdentityClaim
  store.py          SQLite
  vectors.py        cosine / normalize
  consent.py        consent gate
  capabilities.py   åŽç«¯å¯ç”¨æ€§æ£€æŸ¥
  vision.py         å›¾åƒæè¿°å­ / å¯é€‰äººè„¸
  audio.py          WAV / VAD / é¢‘è°±æè¿°å­ / å¯é€‰éº¦å…‹é£Ž
  identity.py       face/voice åŒ¹é… + èžåˆ
  observations.py   ç”Ÿæˆè§‚å¯Ÿ
  cli.py            å‘½ä»¤è¡Œ
tests/
  test_sensory.py
docs/
  design.md
  privacy.md
```
