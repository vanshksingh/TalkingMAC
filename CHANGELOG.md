# Changelog

## Unreleased
- Added 1984 Macintosh personality helpers (`ai/personality.py`) with time-of-day greetings, witty status quips, and refined spoken system prompt
- Wired live eye-tracking (`look_dx`/`look_dy`) in `PixelFace`, skipped blinking during sleep, and added `PixelFace.resize`
- Added `VIDEORESIZE` handling, live CRT typing prompt, fading status toast, and faster overlay baking in `TalkingMACApp`
- Added `/wake`, `/clear`, `/reset`, `/status`, and `/help` text commands in `main.py`
- Refreshed `ai/llm_manager.py` and `ai/tools.py` to deduplicate source-name formatting and LangChain message building
- Synced `.env.example`, `README.md`, `config.py`, and `requirements.txt` defaults and dependencies
- Expanded unit tests for syntax compilation, `config`, and AI helper utilities
- Added `.gitignore`, architecture/voice pipeline docs, smoke tests, and CI
