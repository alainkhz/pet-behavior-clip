from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional


def _has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def _has_gemini_key() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))

def _has_openrouter_key() -> bool:
    return bool(os.getenv("OPENROUTER_API_KEY"))


def generate_report(
    *,
    summary: Dict[str, Any],
    model: str,
    provider: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
    user_question: Optional[str] = None,
) -> str:
    payload = json.dumps(summary, ensure_ascii=False)

    if provider == "gemini":
        if not _has_gemini_key():
            raise RuntimeError("GEMINI_API_KEY not set; cannot generate LLM report.")

        import google.generativeai as genai

        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        llm = genai.GenerativeModel(model)

        system_msg = system_prompt
        user_msg = (
            "請根據以下 JSON 統計資料撰寫報告，包含：\n"
            "1) 今日行為摘要（比例/時間）\n"
            "2) 行為趨勢描述（含轉換）\n"
            "3) 潛在行為偏差與可能原因（若有不確定性請說明）\n"
            "4) 改善或照護建議（可執行）\n\n"
            f"資料：\n{payload}"
        )
        if user_question:
            user_msg += f"\n\n使用者問題：{user_question}\n請以資料為依據回答。"

        chat = llm.start_chat(history=[{"role": "user", "parts": [system_msg]}])
        resp = chat.send_message(
            user_msg,
            generation_config={
                "temperature": float(temperature),
                "max_output_tokens": int(max_tokens),
            },
        )
        return (resp.text or "").strip()
    
    if provider == "openrouter":
        if not _has_openrouter_key():
            raise RuntimeError("OPENROUTER_API_KEY not set; cannot generate LLM report.")

        # openrouter provides an OpenAI-compatible chat endpoint
        import requests

        system_msg = system_prompt
        user_msg = (
            "請根據以下 JSON 統計資料撰寫報告，包含：\n"
            "1) 今日行為摘要（比例/時間）\n"
            "2) 行為趨勢描述（含轉換）\n"
            "3) 潛在行為偏差與可能原因（若有不確定性請說明）\n"
            "4) 改善或照護建議（可執行）\n\n"
            f"資料：\n{payload}"
        )
        if user_question:
            user_msg += f"\n\n使用者問題：{user_question}\n請以資料為依據回答。"

        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        resp = requests.post(url, json=body, headers=headers, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return (data.get("choices", [{}])[0].get("message", {}).get("content", "") or "").strip()

    if provider == "openai":
        if not _has_openai_key():
            raise RuntimeError("OPENAI_API_KEY not set; cannot generate LLM report.")

        from openai import OpenAI

        client = OpenAI()

        user_msg = (
            "請根據以下 JSON 統計資料撰寫報告，包含：\n"
            "1) 今日行為摘要（比例/時間）\n"
            "2) 行為趨勢描述（含轉換）\n"
            "3) 潛在行為偏差與可能原因（若有不確定性請說明）\n"
            "4) 改善或照護建議（可執行）\n\n"
            f"資料：\n{payload}"
        )
        if user_question:
            user_msg += f"\n\n使用者問題：{user_question}\n請以資料為依據回答。"

        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    raise ValueError(f"Unsupported LLM provider: {provider}")

