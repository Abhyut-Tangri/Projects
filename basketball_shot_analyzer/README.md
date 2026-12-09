# Basketball Shot Analyzer

AI-powered basketball shooting form analysis. Upload a video and get:

- **Form grade** (A–F) with a 0–100 score
- **3-point shooting % prediction** (current → potential)
- **Comparison** against 5 NBA shooters (Klay, Steph, Ray Allen, Dame, Kawhi)
- **Prioritised drills** with expected shooting % gain per fix

All NBA benchmark data is sourced from public biomechanics research and ESPN stats. No paid APIs required.

---

## Quick start

### Backend

```bash
cd backend
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python main.py
# → http://localhost:8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

Open `http://localhost:5173`, pick an NBA player, upload a shot video (or click **Try Demo**).

---

## Project layout

```
basketball_shot_analyzer/
├── backend/
│   ├── main.py               # FastAPI server
│   ├── nba_benchmarks.py     # 5 NBA shooter profiles
│   ├── pose_extractor.py     # MediaPipe pose extraction
│   ├── shot_analyzer.py      # Grading engine + shooting % predictions
│   └── data/
│       └── nba_benchmarks.json
└── frontend/
    └── src/
        ├── App.tsx
        ├── types.ts
        └── components/
            ├── UploadVideo.tsx       # Upload + player selector
            └── ResultsDashboard.tsx  # Grade, score, drills
```

## How it works

1. Video is sent to the backend via multipart form upload.
2. **MediaPipe Pose** extracts 33 skeleton keypoints on every frame.
3. The release frame is detected as the peak wrist elevation.
4. Six biomechanical metrics are averaged over a ±3-frame window.
5. Each metric is scored 0–100 against the chosen NBA benchmark.
6. Weighted average → overall score → letter grade.
7. Shooting % predicted as `20% + (score / 100) × 20%`.
8. Improvement areas sorted by expected accuracy gain.

## NBA Benchmarks

| Player          | Pos | Career 3P% | Style                              |
|-----------------|-----|------------|------------------------------------|
| Klay Thompson   | SG  | 41.4%      | Pure, high release, minimal legs   |
| Steph Curry     | PG  | 40.3%      | Quick release, deep range, leg drive |
| Ray Allen       | SG  | 40.0%      | Textbook form, smooth rhythm       |
| Damian Lillard  | PG  | 37.3%      | High release, quick tempo          |
| Kawhi Leonard   | SF  | 37.2%      | Compact, efficient, high release   |
