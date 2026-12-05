# AI-Voice：给智能体装上耳朵、嘴巴和眼睛

大模型的输入输出只有文字。这个项目用**零成本**的方法，让它能：

- **说** —— 把文字变成台湾女声（云端神经语音，音质接近商用）
- **听** —— 把语音/视频里的人话转成带时间戳的文字
- **看** —— 把视频拆成"能读的画面 + 能读的音轨"

不依赖任何付费 API，模型和语音服务都是免费的。

---

## 它现在能做什么（实测数据）

| 能力 | 实现 | 实测 |
|---|---|---|
| 台湾女声合成 | Edge 神经语音 `zh-TW-HsiaoChenNeural` | 32 字 → 7.5 秒音频，4.4 字/秒 |
| 语音转文字（快） | faster-whisper `small` / CPU | 11 秒音频 → 2.0 秒，RTF 0.18 |
| 语音转文字（准） | faster-whisper `medium` / CPU | 干净语音同为 100%，真实语料更准但慢 3 倍（RTF 0.32 vs 0.10） |
| 人声检测 | 能量 + VAD 双判 | 纯音轨正确判为"无人声" |
| 视频切点检测 | ffmpeg `scene` 逐帧扫描 | 9 秒测试片 2 个切点，与真值 3.0s / 6.0s 完全一致 |
| 视频抽帧 | ffmpeg `tile` 拼图 + 按时刻抽原图 | 一次看 25 帧，单帧随时可放大读小字 |
| 麦克风采集 | sounddevice 16 kHz | 阵列麦 −27 dBFS，默认麦 −91 dBFS（哑的） |
| **全链路自检** | 说 → 听 → 喇叭→空气→麦克风 | ✅ 通过：外放语音被收回后转写准确率 **100%** |
| 古文朗读（带提示词） | medium + domain prompt | 150 字错 1 字（相似度 **0.991**，无提示词只有 0.598） |
| 术语保全（带术语表） | 术语表拼进提示词 | 同一段 11 个专业术语：small 0 → **7**，medium 4 → **9** |
| **朗读校对** | 原文对齐 + 逐句差异 | 原文改 2 处 → 准确率 88.9%，**两句全定位到了** |
| 离线兜底 | Windows SAPI | 断网时不哑掉，音色退化为机械女声 |

---

## 快速开始

```powershell
git clone https://github.com/Sun0711/AI-Voice.git
cd AI-Voice
pip install -r requirements.txt

# 下模型（不入库）
python scripts\fetch_model.py small

# 自检：会真的出声
python scripts\selftest.py
```

### 说一句话

```powershell
python scripts\speak.py "你好，我是你的语音助手" --play
python scripts\speak.py "换一个更甜的声音" --voice xiaoyu
```

### 听懂一段音频

```powershell
python scripts\transcribe.py 录音.mp3
python scripts\transcribe.py 录音.mp3 --model medium --json out.json

# 古文 / 专业术语 / 人名多：给提示词，准确率能翻倍
python scripts\transcribe.py 朗读.wav --prompt "唐·白居易《长恨歌》"

# 词多到写不下：给文件
python scripts\transcribe.py 朗读.wav --prompt-file 原文.txt
python scripts\transcribe.py 讲座.mp3 --glossary 术语表.txt   # 一行一个词
```

### 校对朗读：念完一段稿子，看哪里念错了

```powershell
python scripts\proofread.py 录音.wav --text 原文.txt
# 逐句报告 → runtime\proofread_录音.md

# 报告说「全部一致」时，别急着信，再跑一遍交叉核对
python scripts\proofread.py 录音.wav --text 原文.txt --cross-check
```

> **为什么「全部一致」不能全信**：校对时会把原文当提示词，它会把读错的字按原文
> 补回去。实测原文写「心季」、音频念「心悸」，它判了「一致」。详见
> [踩坑记录第七节](docs/03-踩坑记录.md)。

### 让机器一直听着

```powershell
python scripts\voice_loop.py listen --seconds 60
```

### 看一段视频

```powershell
python scripts\watch.py 视频.mp4
# 产出 sheet.png（全片拼图）、frames/（原图）、timeline.json、report.md
```

---

## 设计上的三个关键点

**1. 设备必须点名，不能用默认。**
这台机器上默认录音设备电平 −91 dB（哑的），默认播放设备是"耳机"端点（喇叭不响）。
`voicekit` 会按名字特征主动挑「麦克风阵列」和「扬声器」。

**2. 先判"有没有人声"，再转写。**
Whisper 在无语音音轨上会幻觉出通顺的假字幕，且不同时间窗会输出一模一样的句子。
所以先用声学特征判型，再决定要不要信转写结果。

**3. 每一步都要能单独验。**
录音验电平、放音验频谱、下载验哈希、转写验声学。
这个项目里最大的教训是：**返回成功不等于结果正确**。

---

## 已知限制（不吹牛）

- **半双工，不是实时全双工**。智能体是回合制的，`voice_loop` 负责"听"并落盘，思考仍发生在用户发消息之后。没有打断、没有流式。
- **云端 TTS 需要联网**。端点在网络波动时会连不上，已做 3 次重试 + 离线兜底。
- **台湾口音会输出繁体**。这是 Whisper 的行为，不是 bug；需要简体加 `--simplify`。
- **GPU 未启用**。`ctranslate2` 要 CUDA 12 的 cuBLAS，本机 torch 装的是 CUDA 13，名字对不上。CPU 够用。
- **看视频是抽帧理解**，不是原生视频模型。0.1 秒级的快速动作会因时间混叠看漏。
- **只支持中文**（识别语言可切，但音色只有中文和英文）。
- **校对会"好心办坏事"**。带原文提示时准确率最高，但它也会把读错的字按原文改对，
  所以「全部一致」只能当参考，要确认得加 `--cross-check`（慢一倍、会多报存疑）。

---

## 目录

```
scripts/
  voicekit.py      公共底座：设备选择、TTS、播放、离线兜底
  speak.py         文字 → 台湾女声 mp3
  transcribe.py    音频/视频 → 文字（带时间戳）
  proofread.py     朗读校对：原文 + 录音 → 逐句差异
  voice_loop.py    麦克风常开，逐句转写
  watch.py         视频 → 抽帧 + 切点 + 转写 + 报告
  selftest.py      三条链路自证
  fetch_model.py   模型下载（多连接 + sha256 校验）
docs/
  01-系统架构.md    三条链路的设计与取舍
  02-运作流程.md    怎么跑、怎么演示、怎么排查
  03-踩坑记录.md   真实遇到的问题和根因
```

---

## 文档

- [系统架构](docs/01-系统架构.md)
- [运作流程](docs/02-运作流程.md)
- [踩坑记录](docs/03-踩坑记录.md) ← **最有价值的一份**，全是"返回成功但结果错误"的真实案例
