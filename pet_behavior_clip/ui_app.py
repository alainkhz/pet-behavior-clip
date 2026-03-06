from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import List

# make sure project root is on sys.path so that `pet_behavior_clip` can be imported
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from pet_behavior_clip.cli import main as cli_main


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_pipeline(
    video_path: str,
    outdir: str,
    frame_interval: int,
    confidence_threshold: float,
    smooth_method: str,
    smooth_window_seconds: float,
    include_no_dog: bool,
    use_llm: bool,
    llm_provider: str,
    llm_model: str,
    llm_temperature: float,
    llm_max_tokens: int,
    llm_system_prompt: str | None,
    user_question: str | None,
) -> int:
    argv: List[str] = [
        "--video",
        video_path,
        "--outdir",
        outdir,
        "--frame-interval",
        str(frame_interval),
        "--confidence-threshold",
        str(confidence_threshold),
        "--smooth-method",
        smooth_method,
        "--smooth-window-seconds",
        str(smooth_window_seconds),
    ]
    if include_no_dog:
        argv.append("--include-no-dog")
    if use_llm:
        argv.append("--llm")
        argv += ["--llm-provider", llm_provider]
        argv += ["--llm-model", llm_model]
        argv += ["--llm-temperature", str(llm_temperature)]
        argv += ["--llm-max-tokens", str(llm_max_tokens)]
        if llm_system_prompt:
            argv += ["--llm-system-prompt", llm_system_prompt]
        if user_question:
            argv += ["--ask", user_question]

    return cli_main(argv)


def main() -> None:
    st.set_page_config(page_title="Pet Behavior CLIP", layout="wide")
    st.title("🐶 Pet Behavior CLIP 分析 UI")

    with st.sidebar:
        st.header("輸入與參數")
        uploaded = st.file_uploader("上傳影片檔 (MP4 等)", type=["mp4", "avi", "mov", "mkv"])
        default_out = PROJECT_ROOT / "ui_output"
        outdir = st.text_input("輸出資料夾", str(default_out))

        frame_interval = st.number_input("幀抽取間隔（每 N 幀取 1）", min_value=1, max_value=200, value=5)
        confidence_threshold = st.slider(
            "分類信心閾值", min_value=0.1, max_value=0.9, value=0.35, step=0.01
        )
        smooth_method = st.selectbox("平滑方法", options=["softmax", "majority", "none"], index=0)
        smooth_window_seconds = st.slider("平滑視窗大小（秒）", min_value=1.0, max_value=30.0, value=5.0, step=1.0)
        include_no_dog = st.checkbox("加入 No Dog Detected 類別", value=True)

        st.markdown("---")
        st.subheader("LLM 報告（可選）")
        use_llm = st.checkbox("啟用 LLM 報告", value=False)
        llm_provider = st.selectbox(
            "LLM 服務商",
            options=["openai", "gemini", "openrouter"],
            format_func=lambda x: "OpenAI" if x == "openai" else ("Gemini" if x == "gemini" else "OpenRouter"),
            index=0,
        )
        if llm_provider == "openai":
            default_model = "gpt-4.1-mini"
        elif llm_provider == "gemini":
            default_model = "gemini-2.0-flash"
        else:
            default_model = "gpt-4o-mini"  # generic OpenRouter default
        llm_model = st.text_input("LLM 模型名稱", value=default_model)
        llm_temperature = st.slider("LLM 溫度", min_value=0.0, max_value=1.0, value=0.4, step=0.05)
        llm_max_tokens = st.number_input("LLM 回覆上限 tokens", min_value=64, max_value=4000, value=700, step=32)
        llm_system_prompt = st.text_area(
            "自訂 system prompt（留空用預設）",
            value="",
            height=100,
        )
        user_question = st.text_input("對 AI 問題（例如：今天狗活動量正常嗎？）", value="")

        run_btn = st.button("開始分析", type="primary", use_container_width=True)

    if not run_btn:
        st.info("請在左側上傳影片並設定參數，然後按下「開始分析」。")
        return

    if uploaded is None:
        st.error("請先上傳影片檔。")
        return

    with st.status("處理中，請稍候…", expanded=True) as status:
        st.write("儲存上傳影片中…")
        tmp_dir = Path(tempfile.mkdtemp(prefix="pet_behavior_clip_"))
        video_path = tmp_dir / uploaded.name
        video_path.write_bytes(uploaded.read())

        st.write("執行行為分析與統計…")
        code = run_pipeline(
            video_path=str(video_path),
            outdir=outdir,
            frame_interval=int(frame_interval),
            confidence_threshold=float(confidence_threshold),
            smooth_method=str(smooth_method),
            smooth_window_seconds=float(smooth_window_seconds),
            include_no_dog=bool(include_no_dog),
            use_llm=bool(use_llm),
            llm_provider=str(llm_provider),
            llm_model=str(llm_model),
            llm_temperature=float(llm_temperature),
            llm_max_tokens=int(llm_max_tokens),
            llm_system_prompt=(llm_system_prompt or None),
            user_question=(user_question or None),
        )
        if code != 0:
            status.update(label="分析失敗", state="error")
            st.error(f"分析流程回傳非 0 代碼：{code}")
            return
        status.update(label="分析完成！", state="complete")

    outdir_path = Path(outdir)
    summary_path = outdir_path / "summary.json"
    plots_dir = outdir_path / "plots"

    if not summary_path.exists():
        st.error(f"找不到 summary.json：{summary_path}")
        return

    import json

    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    st.subheader("影片級統計摘要")
    video_meta = summary.get("video_meta", {})
    stats = summary.get("stats", {})
    anomaly = summary.get("anomaly", {})

    cols = st.columns(3)
    cols[0].metric("影片長度 (秒)", f"{video_meta.get('duration_seconds', 0):.1f}")
    cols[1].metric("抽樣間隔 (秒/樣本)", f"{stats.get('seconds_per_sample', 0):.2f}")
    cols[2].metric("轉換次數", stats.get("transitions_total", 0))

    st.write("**行為時間比例**")
    ratio = stats.get("ratio_by_label", {})
    if ratio:
        for k, v in ratio.items():
            st.write(f"- {k}: {v*100:.1f}%")

    if anomaly.get("flags"):
        st.subheader("異常行為偵測")
        active_flags = {k: v for k, v in anomaly["flags"].items() if v}
        if active_flags:
            for k in active_flags:
                msg = anomaly.get("messages", {}).get(k, "")
                st.warning(msg or k)
        else:
            st.success("目前依照設定門檻未偵測到明顯異常。")

    st.subheader("圖表")
    if plots_dir.exists():
        dist_png = plots_dir / "behavior_distribution.png"
        if dist_png.exists():
            st.image(str(dist_png), caption="行為比例長條圖", use_container_width=True)

    llm_report = summary.get("llm_report", {})
    if llm_report:
        st.subheader("AI Agent 報告")
        st.markdown(llm_report.get("text", ""))


if __name__ == "__main__":
    main()

