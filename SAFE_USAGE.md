# Safe Usage Guide - Anti-Cheat Compliance

## ⚠️ Important Legal & Safety Information

DeepLeague is designed for **legitimate educational and research purposes** including:
- VOD analysis and professional game review
- Esports analytics and statistics
- Computer vision research
- Educational AI/ML projects
- Bot training for research purposes

## 🛡️ Anti-Cheat Safety

### **Why DeepLeague is Safe from Anti-Cheat Detection**

DeepLeague uses **passive computer vision analysis** which means:

✅ **NO game process injection** - Doesn't touch game memory
✅ **NO DLL injection** - Doesn't modify game files
✅ **NO memory reading** - Doesn't access game memory
✅ **NO packet interception** - Doesn't interact with network traffic
✅ **NO game modification** - Doesn't alter game behavior
✅ **Screen capture only** - Works like recording software (OBS, etc.)

### **How It Works (Safe Method)**

```
League of Legends Game
       ↓
Screen/Video Recording (OBS, etc.)
       ↓
Video File (.mp4) or Screenshot (.jpg)
       ↓
DeepLeague Analysis (Offline)
       ↓
Detection Results (JSON/Images)
```

**This is equivalent to:**
- Recording a game with OBS and analyzing it later
- Watching a Twitch stream and taking notes
- Reviewing a YouTube VOD frame-by-frame

### **What Anti-Cheat Systems Detect**

Riot's anti-cheat (Vanguard) and similar systems look for:
- ❌ Memory reading/writing
- ❌ Process injection
- ❌ Kernel-level drivers
- ❌ DLL hooking
- ❌ Packet manipulation
- ❌ Game file modification

**DeepLeague does NONE of these!**

---

## 🤖 Safe Bot Training Methods

### **Method 1: VOD Analysis (100% Safe)**

Train your bot on recorded games:

```python
# 1. Record game with OBS or similar
# 2. Save as MP4 file
# 3. Analyze offline

from detect_league import LeagueDetector

detector = LeagueDetector(model_path="yolov8s.pt")
results = detector.process_video(
    "recorded_game.mp4",
    output_dir="training_data/"
)

# Use results to train your bot
# This happens OFFLINE - completely safe
```

### **Method 2: Screen Capture Analysis (Passive)**

For real-time training (passive observation only):

```python
import cv2
import numpy as np
from PIL import ImageGrab
from ultralytics import YOLO

model = YOLO('yolov8s.pt')

# Capture screen region (passive, like recording)
# This doesn't interact with the game at all
def capture_minimap():
    # Capture screen area where minimap is
    screenshot = np.array(ImageGrab.grab(bbox=(1620, 780, 1920, 1080)))
    return cv2.cvtColor(screenshot, cv2.COLOR_RGB2BGR)

# Analyze screenshot (offline processing)
minimap = capture_minimap()
results = model.predict(minimap)

# Use for training data collection
# NEVER use this to send inputs back to the game!
```

### **Method 3: Professional VODs (Recommended)**

Use publicly available professional games:

```bash
# Download LCS/LCK/Worlds VODs from YouTube
python detect_league.py youtube \
  -yt "https://youtube.com/watch?v=PROFESSIONAL_GAME" \
  -o training_data/ \
  -start 0:10:00 \
  -end 0:40:00

# Train your model on thousands of professional games
# This gives you high-quality data with no risk
```

---

## 📋 Best Practices for Safe Usage

### **DO ✅**

1. **Use for offline analysis**
   - Analyze recorded games
   - Study professional VODs
   - Research and education

2. **Collect training data passively**
   - Screen recordings
   - VOD downloads
   - Public datasets

3. **Train models offline**
   - Use collected data
   - No real-time game interaction
   - Research purposes only

4. **Cite sources properly**
   - Give credit to Riot Games
   - Follow their terms of service
   - Use for educational purposes

### **DON'T ❌**

1. **Never inject into game process**
   ```python
   # ❌ DON'T DO THIS
   # import win32api
   # game_process = get_process("League of Legends.exe")
   # inject_dll(game_process, "hack.dll")
   ```

2. **Never read game memory**
   ```python
   # ❌ DON'T DO THIS
   # from pymem import Pymem
   # pm = Pymem("League of Legends.exe")
   # champion_pos = pm.read_bytes(address, size)
   ```

3. **Never automate game inputs in ranked**
   ```python
   # ❌ DON'T DO THIS IN RANKED/COMPETITIVE
   # import pyautogui
   # pyautogui.click(x, y)  # Automating gameplay
   ```

4. **Never use in competitive matches**
   - Don't use any automation in ranked
   - Don't use for unfair advantage
   - Don't violate Riot's ToS

---

## 🎓 Legitimate Use Cases

### **1. Educational Research**
```python
# Studying game theory and strategy
# Example: Analyzing jungle pathing efficiency

detector = LeagueDetector()
vod_results = detector.process_video("pro_game.mp4")

# Analyze champion movement patterns
# Study optimal positioning
# Research macro strategy
```

### **2. VOD Review & Coaching**
```python
# Helping players improve by analyzing their gameplay
# Example: Identifying positioning mistakes

results = detector.process_video("my_game.mp4")

# Show player where they were out of position
# Identify missed opportunities
# Provide data-driven coaching
```

### **3. Esports Analytics**
```python
# Professional game analysis for teams/analysts
# Example: Scouting opponent strategies

pro_games = ["game1.mp4", "game2.mp4", "game3.mp4"]

for game in pro_games:
    stats = detector.process_video(game)
    # Analyze pick/ban meta
    # Study champion synergies
    # Prepare counter-strategies
```

### **4. AI/ML Research**
```python
# Computer vision research
# Example: Improving object detection algorithms

# Train on League data
train_league.py --data dataset.yaml --epochs 100

# Compare different architectures
# Publish research papers
# Advance the field of CV
```

### **5. Content Creation**
```python
# Creating educational content for YouTube/Twitch
# Example: Automated highlight detection

# Detect important moments (fights, objectives)
# Create automatic highlight reels
# Enhance viewer experience
```

---

## ⚖️ Legal Compliance

### **Riot Games Terms of Service**

From Riot's Terms of Service:

✅ **Allowed:**
- Creating tools for personal use
- Educational purposes
- Non-commercial research
- Analyzing publicly available data

❌ **Prohibited:**
- Using bots in matchmaking
- Gaining unfair competitive advantage
- Automating gameplay
- Violating other players' experience

### **Our Approach**

DeepLeague is designed to comply with Riot's ToS by:

1. **No game modification** - Pure computer vision
2. **Educational focus** - Research and learning
3. **Passive observation** - No gameplay automation
4. **Open source** - Transparent methodology
5. **Community benefit** - Advancing esports analytics

### **Disclaimer**

```
DeepLeague is provided for EDUCATIONAL and RESEARCH purposes only.

- This software analyzes visual data (screenshots/videos)
- It does NOT interact with the League of Legends game client
- It does NOT provide any unfair competitive advantage
- Users are responsible for complying with Riot Games' Terms of Service
- The developers are NOT responsible for any misuse

Using any form of automation in ranked/competitive play
violates Riot's Terms of Service and may result in account suspension.

USE RESPONSIBLY AND ETHICALLY.
```

---

## 🔒 Security & Privacy

### **Data Safety**

DeepLeague:
- ✅ Processes data locally
- ✅ No data sent to external servers
- ✅ No account information required
- ✅ No personal data collection
- ✅ Open source (auditable)

### **Network Safety**

- ❌ No network injection
- ❌ No packet modification
- ❌ No man-in-the-middle attacks
- ✅ Only downloads public YouTube videos
- ✅ No interaction with Riot servers

---

## 🚨 Red Flags to Avoid

**If you see ANY of these in a tool, it's likely against ToS:**

- 🚩 "Inject into League process"
- 🚩 "Read champion positions from memory"
- 🚩 "Auto-dodge script"
- 🚩 "Auto-smite tool"
- 🚩 "Skillshot predictor"
- 🚩 "Automatic jungle timer"
- 🚩 "Scripts for ranked play"
- 🚩 Requires administrator/kernel access
- 🚩 Modifies game files
- 🚩 Hooks into DirectX/game rendering

**DeepLeague has NONE of these!**

---

## ✅ Safe Alternatives to Game Automation

Instead of automating the game, use DeepLeague for:

### **Training Data Collection**
```python
# Record 100 games → Analyze offline → Train bot
# Test bot in custom games (non-ranked)
# Never use in competitive matchmaking
```

### **Strategy Analysis**
```python
# Analyze pro play → Learn optimal patterns
# Study your own replays → Find mistakes
# Compare strategies → Improve decision-making
```

### **Educational Tools**
```python
# Create coaching tools
# Build analytics dashboards
# Develop learning resources
```

---

## 📚 Additional Resources

- [Riot Games Terms of Service](https://www.riotgames.com/en/terms-of-service)
- [Riot Developer Portal](https://developer.riotgames.com/)
- [Vanguard Anti-Cheat Info](https://www.riotgames.com/en/news/dev-vanguard-in-league-of-legends)
- [Computer Vision Ethics](https://en.wikipedia.org/wiki/Computer_vision#Ethics)

---

## 💬 Questions?

**Q: Can I get banned for using DeepLeague?**
A: No, if used correctly (VOD analysis, offline training). It doesn't interact with the game.

**Q: Can I use this for a bot in ranked?**
A: NO! That violates Riot's ToS and will get you banned.

**Q: Is screen capture safe?**
A: Yes, it's passive observation like recording with OBS.

**Q: Can I train an AI bot with this?**
A: Yes, for research/education in custom games. NOT for ranked/matchmaking.

**Q: What if Riot updates their ToS?**
A: Always check current ToS. Use responsibly and ethically.

---

**Remember: Use DeepLeague ethically and responsibly!** 🎮

*This software is for educational purposes. The developers are not responsible for any misuse.*
