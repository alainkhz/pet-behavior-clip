# Pet Behavior CLIP (Zero-shot)

以影片抽幀 + CLIP zero-shot 方式，對每幀做行為分類（Active / Resting / Eating-Drinking），支援多幀平滑、影片級統計、可視化與輸出報告（CSV/JSON），並可選擇用 LLM 生成自然語言摘要。

## 安裝

```bash
cd d:\pet-behavior-clip
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 為了讓 `pet_behavior_clip` 模組可從命令列與 Streamlit 進行 import，
# 最簡單的方式是將套件安裝為可編輯模式：
python -m pip install -e .
```

(若你不想安裝，也可在啟動前設定 `PYTHONPATH` 包含專案根目錄，
或讓 Streamlit 在 `sys.path` 中插入父路徑；新的 `ui_app.py` 已自動處理此事。)

## 快速使用

```bash
.\.venv\Scripts\python run.py --video "D:\path\to\video.mp4" --outdir "D:\output\pet_behavior" --frame-interval 5 --confidence-threshold 0.35 --smooth-method softmax --smooth-window-seconds 5
```

## 啟動 Web UI

```bash
cd d:\pet-behavior-clip
.\.venv\Scripts\activate
streamlit run pet_behavior_clip/ui_app.py
```

輸出包含：
- `per_frame.csv`: 每個抽取幀的 raw/smoothed 行為與信心值
- `summary.json`: 影片級統計（時間比例、轉換矩陣、異常規則結果）
- `plots/`: 行為比例長條圖

## LLM 報告（可選）

支援三種服務商：`openai`、`gemini` 以及 `openrouter`。

*OpenAI* 使用 `OPENAI_API_KEY`，
*Gemini* 使用 `GEMINI_API_KEY`，
*OpenRouter* 使用 `OPENROUTER_API_KEY`。

啟用方式同樣加上 `--llm` 並指定 `--llm-provider`：

```bash
# OpenAI 範例
setx OPENAI_API_KEY "YOUR_KEY"
.\.venv\Scripts\python run.py --video "D:\path\to\video.mp4" \
    --outdir "D:\output\pet_behavior" --llm --llm-provider openai \
    --llm-model "gpt-4.1-mini"

# Gemini 範例
setx GEMINI_API_KEY "YOUR_KEY"
.\.venv\Scripts\python run.py --video "D:\path\to\video.mp4" \
    --outdir "D:\output\pet_behavior" --llm --llm-provider gemini \
    --llm-model "gemini-2.0-flash"

# OpenRouter 範例
setx OPENROUTER_API_KEY "YOUR_KEY"
.\.venv\Scripts\python run.py --video "D:\path\to\video.mp4" \
    --outdir "D:\output\pet_behavior" --llm --llm-provider openrouter \
    --llm-model "gpt-4o-mini"  # or other openrouter-supported model
```

也可以互動詢問：

```bash
.\.venv\Scripts\python run.py --video "D:\path\to\video.mp4" \
    --outdir "D:\output\pet_behavior" --llm --ask "今天狗活動量正常嗎？"
```

## 主要參數

- `--video`: 影片路徑（MP4 等）
- `--frame-interval`: 抽幀間隔（每 N 幀取 1 幀）
- `--confidence-threshold`: 分類信心閾值（只影響 LLM 報告與自我評估，不再輸出 `uncertain` 類別）
- `--smooth-method`: `none` / `majority` / `softmax`
- `--smooth-window-seconds`: 平滑視窗秒數（例如 5 秒）
- `--include-no-dog`: 額外加入「No Dog Detected」負類別（可減少空景誤判）
- `--llm-temperature`: LLM 溫度
- `--llm-max-tokens`: LLM 回覆 token 上限
- `--llm-system-prompt`: 覆寫 system prompt
- `--llm-system-prompt-file`: 從檔案載入 system prompt（UTF-8）

