"""Optional Voice Input (STT) & Multi-Voice Sequential Output (TTS) Engine for SpireMate.

Supports two zero-friction tiers:
1. Zero-Key Local OS Tier (works out-of-the-box on Windows 10/11 ``5070 Ti`` & macOS):
   - TTS: Windows ``System.Speech.Synthesis.SpeechSynthesizer`` -> WAV bytes (with distinct pitch/rate/voice per
     ``voice_id``), or macOS ``say --data-format=LEI16@22050`` -> WAV bytes;
   - STT: Windows ``System.Speech.Recognition.SpeechRecognitionEngine`` WAV file transcription fallback when no
     cloud Whisper endpoint is configured.
2. Cloud / Local OpenAI-Compatible Audio API Tier (optional):
   - STT: ``POST {stt_base_url}/audio/transcriptions`` (Whisper / SenseVoice / FunASR / faster-whisper-server)
   - TTS: ``POST {tts_base_url}/audio/speech`` (OpenAI TTS / CosyVoice / GPT-SoVITS / FishAudio compatible)
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import logging
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Mapping

log = logging.getLogger("spiremate.voice")


@dataclass
class VoiceConfig:
    stt_mode: str = "auto"  # "auto" | "openai_api" | "windows_local"
    stt_base_url: str = ""
    stt_api_key: str = ""
    stt_model: str = "whisper-1"
    stt_language: str = "zh"
    tts_mode: str = "local_os"  # "local_os" | "openai_api"
    tts_base_url: str = ""
    tts_api_key: str = ""
    tts_model: str = "tts-1"

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "stt_mode": self.stt_mode,
            "stt_base_url": self.stt_base_url,
            "has_stt_api_key": bool(self.stt_api_key.strip()),
            "stt_model": self.stt_model,
            "stt_language": self.stt_language,
            "tts_mode": self.tts_mode,
            "tts_base_url": self.tts_base_url,
            "has_tts_api_key": bool(self.tts_api_key.strip()),
            "tts_model": self.tts_model,
        }


# Per-persona voice differentiation parameters (rate -3..+3 for Windows SAPI, OpenAI voice alias)
VOICE_PROFILES: Mapping[str, dict[str, Any]] = {
    "zh_female_tsundere": {"sapi_rate": 2, "sapi_gender": "Female", "openai_voice": "nova", "mac_rate": 205},
    "zh_male_steady": {"sapi_rate": -1, "sapi_gender": "Male", "openai_voice": "onyx", "mac_rate": 170},
    "zh_female_cool": {"sapi_rate": 1, "sapi_gender": "Female", "openai_voice": "shimmer", "mac_rate": 190},
    "zh_female_lazy": {"sapi_rate": -2, "sapi_gender": "Female", "openai_voice": "alloy", "mac_rate": 160},
    "zh_female_noble": {"sapi_rate": 0, "sapi_gender": "Female", "openai_voice": "fable", "mac_rate": 182},
    "default_female": {"sapi_rate": 0, "sapi_gender": "Female", "openai_voice": "nova", "mac_rate": 185},
}


class VoiceEngine:
    """Stateless/configurable STT + per-character WAV TTS engine."""

    def __init__(self, storage_dir: str | Path) -> None:
        self.storage_dir = Path(storage_dir).expanduser().resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.storage_dir / "voice_config.json"
        self.config = self._load_config()

    def _load_config(self) -> VoiceConfig:
        if not self.config_path.is_file():
            return VoiceConfig()
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            return VoiceConfig(
                stt_mode=str(raw.get("stt_mode", "auto")),
                stt_base_url=str(raw.get("stt_base_url", "")),
                stt_api_key=str(raw.get("stt_api_key", "")),
                stt_model=str(raw.get("stt_model", "whisper-1")),
                stt_language=str(raw.get("stt_language", "zh")),
                tts_mode=str(raw.get("tts_mode", "local_os")),
                tts_base_url=str(raw.get("tts_base_url", "")),
                tts_api_key=str(raw.get("tts_api_key", "")),
                tts_model=str(raw.get("tts_model", "tts-1")),
            )
        except Exception:
            return VoiceConfig()

    def update_config(self, patch: Mapping[str, Any]) -> dict[str, Any]:
        for key in ("stt_mode", "stt_base_url", "stt_model", "stt_language", "tts_mode", "tts_base_url", "tts_model"):
            if key in patch and patch[key] is not None:
                setattr(self.config, key, str(patch[key]).strip())
        for secret_key in ("stt_api_key", "tts_api_key"):
            if secret_key in patch and patch[secret_key] is not None:
                v = str(patch[secret_key]).strip()
                if "..." not in v and v != "****":
                    setattr(self.config, secret_key, v)
        self.config_path.write_text(
            json.dumps(self.config.__dict__, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return self.config.to_public_dict()

    def transcribe_wav(
        self,
        wav_bytes: bytes,
        *,
        fallback_api_base: str = "",
        fallback_api_key: str = "",
    ) -> dict[str, Any]:
        """Transcribe WAV audio captured from F2 Push-to-Talk or Sidebar Mic Toggle."""
        if not wav_bytes or len(wav_bytes) < 64:
            return {"ok": False, "error": "录音内容太短或为空"}

        stt_base = (self.config.stt_base_url or fallback_api_base).strip().rstrip("/")
        stt_key = (self.config.stt_api_key or fallback_api_key).strip()

        # Try OpenAI-compatible /audio/transcriptions if explicitly configured (or if stt_base_url is set)
        if self.config.stt_mode == "openai_api" or (self.config.stt_mode == "auto" and self.config.stt_base_url.strip()):
            try:
                txt = self._transcribe_openai_multipart(
                    wav_bytes,
                    base_url=stt_base,
                    api_key=stt_key,
                    model=self.config.stt_model,
                    language=self.config.stt_language,
                )
                return {"ok": True, "text": txt, "backend": "openai_api"}
            except Exception as e:
                log.warning("cloud STT failed (%s); falling back to local STT if available", e)
                if self.config.stt_mode == "openai_api":
                    return {"ok": False, "error": f"语音识别服务错误: {e}"}

        # Windows zero-key native System.Speech recognition fallback
        if sys.platform == "win32":
            try:
                txt = self._transcribe_windows_sapi(wav_bytes, language=self.config.stt_language)
                return {"ok": True, "text": txt, "backend": "windows_sapi"}
            except Exception as e:
                return {"ok": False, "error": f"本地 Windows 语音识别未命中或缺少中文语音包 ({e})"}

        # Final attempt with fallback_api_base if present
        if stt_base and stt_key:
            try:
                txt = self._transcribe_openai_multipart(
                    wav_bytes,
                    base_url=stt_base,
                    api_key=stt_key,
                    model=self.config.stt_model,
                    language=self.config.stt_language,
                )
                return {"ok": True, "text": txt, "backend": "openai_api_fallback"}
            except Exception as e:
                return {"ok": False, "error": f"语音转写失败: {e}"}

        return {"ok": False, "error": "未配置 STT 语音转写接口（可在酒馆设置中配置 Whisper / SenseVoice 地址）"}

    @staticmethod
    def _transcribe_openai_multipart(
        wav_bytes: bytes,
        *,
        base_url: str,
        api_key: str,
        model: str,
        language: str,
    ) -> str:
        boundary = f"----SpireMateBoundary{uuid.uuid4().hex}"
        parts: list[bytes] = []

        def add_field(name: str, val: str) -> None:
            parts.append(f"--{boundary}\r\n".encode("ascii"))
            parts.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'.encode("utf-8"))

        add_field("model", model or "whisper-1")
        if language:
            add_field("language", language)
        add_field("response_format", "json")

        parts.append(f"--{boundary}\r\n".encode("ascii"))
        parts.append(
            b'Content-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
            b"Content-Type: audio/wav\r\n\r\n"
        )
        parts.append(wav_bytes)
        parts.append(f"\r\n--{boundary}--\r\n".encode("ascii"))
        body = b"".join(parts)

        url = base_url if base_url.endswith("/audio/transcriptions") else f"{base_url}/audio/transcriptions"
        headers = {
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "SpireMate/1.0",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            obj = json.loads(resp.read().decode("utf-8", errors="replace"))
        return str(obj.get("text") or "").strip()

    @staticmethod
    def _transcribe_windows_sapi(wav_bytes: bytes, *, language: str = "zh") -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(wav_bytes)
            wav_path = Path(tf.name)
        try:
            culture_pref = "zh-CN" if language.startswith("zh") else "en-US"
            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$in = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers(); "
                f"$recInfo = $in | Where-Object {{ $_.Culture.Name -eq '{culture_pref}' }} | Select-Object -First 1; "
                "if (-not $recInfo) { $recInfo = $in | Select-Object -First 1 }; "
                "if (-not $recInfo) { throw 'No Windows SpeechRecognizer installed' }; "
                "$eng = New-Object System.Speech.Recognition.SpeechRecognitionEngine($recInfo); "
                "$eng.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); "
                f"$eng.SetInputToWaveFile('{str(wav_path).replace(chr(39), chr(39)*2)}'); "
                "$res = $eng.Recognize(); "
                "$eng.Dispose(); "
                "if ($res) { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Write-Output $res.Text }"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                timeout=12.0,
                check=False,
            )
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(err or f"exit {proc.returncode}")
            return proc.stdout.decode("utf-8", errors="replace").strip()
        finally:
            wav_path.unlink(missing_ok=True)

    def synthesize_wav(
        self,
        text: str,
        *,
        voice_id: str = "default_female",
        fallback_api_base: str = "",
        fallback_api_key: str = "",
    ) -> dict[str, Any]:
        """Synthesize a single Bot line into Base64 WAV audio so Godot plays multi-bot lines sequentially."""
        clean = text.strip()
        if not clean:
            return {"ok": False, "error": "empty text"}
        profile = VOICE_PROFILES.get(voice_id, VOICE_PROFILES["default_female"])

        if self.config.tts_mode == "openai_api":
            tts_base = (self.config.tts_base_url or fallback_api_base).strip().rstrip("/")
            tts_key = (self.config.tts_api_key or fallback_api_key).strip()
            if tts_base:
                try:
                    wav_bytes = self._synthesize_openai_tts(
                        clean,
                        base_url=tts_base,
                        api_key=tts_key,
                        model=self.config.tts_model,
                        voice=str(profile["openai_voice"]),
                    )
                    return {
                        "ok": True,
                        "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                        "voice_id": voice_id,
                        "backend": "openai_api",
                    }
                except Exception as e:
                    log.warning("cloud TTS failed (%s); falling back to local OS TTS", e)

        # Zero-cost local OS TTS (Windows SAPI5 on 5070 Ti / macOS `say` on Mac)
        try:
            if sys.platform == "win32":
                wav_bytes = self._synthesize_windows_sapi(
                    clean,
                    rate=int(profile["sapi_rate"]),
                    gender=str(profile["sapi_gender"]),
                )
            elif sys.platform == "darwin":
                wav_bytes = self._synthesize_macos_say(clean, rate=int(profile["mac_rate"]))
            else:
                return {"ok": False, "error": "local OS TTS not available on Linux headless"}
            return {
                "ok": True,
                "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                "voice_id": voice_id,
                "backend": "local_os",
            }
        except Exception as e:
            return {"ok": False, "error": f"TTS 合成失败: {e}"}

    @staticmethod
    def _synthesize_openai_tts(
        text: str,
        *,
        base_url: str,
        api_key: str,
        model: str,
        voice: str,
    ) -> bytes:
        url = base_url if base_url.endswith("/audio/speech") else f"{base_url}/audio/speech"
        payload = {
            "model": model or "tts-1",
            "input": text,
            "voice": voice,
            "response_format": "wav",
        }
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "SpireMate/1.0",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return resp.read()

    @staticmethod
    def _synthesize_windows_sapi(text: str, *, rate: int = 0, gender: str = "Female") -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_path = Path(tf.name)
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w", encoding="utf-8") as txt_f:
            txt_f.write(text)
            txt_path = Path(txt_f.name)
        try:
            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::{gender}); "
                f"$s.Rate = {max(-5, min(5, rate))}; "
                f"$txt = [System.IO.File]::ReadAllText('{str(txt_path).replace(chr(39), chr(39)*2)}', [System.Text.Encoding]::UTF8); "
                f"$s.SetOutputToWaveFile('{str(wav_path).replace(chr(39), chr(39)*2)}'); "
                "$s.Speak($txt); "
                "$s.SetOutputToNull(); "
                "$s.Dispose();"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                timeout=12.0,
                check=False,
            )
            if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 44:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(err or "Windows SAPI output empty")
            return wav_path.read_bytes()
        finally:
            wav_path.unlink(missing_ok=True)
            txt_path.unlink(missing_ok=True)

    @staticmethod
    def _synthesize_macos_say(text: str, *, rate: int = 185) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [
                    "say",
                    "-r",
                    str(max(110, min(280, rate))),
                    "-o",
                    str(wav_path),
                    "--data-format=LEI16@22050",
                    text,
                ],
                capture_output=True,
                timeout=12.0,
                check=False,
            )
            if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 44:
                raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip() or "macOS say failed")
            return wav_path.read_bytes()
        finally:
            wav_path.unlink(missing_ok=True)
