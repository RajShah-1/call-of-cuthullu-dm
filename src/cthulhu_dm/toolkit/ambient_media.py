"""Toolkit for applying ambient music and scene images from DM output."""

from __future__ import annotations

import json
import os
import subprocess
import webbrowser
from pathlib import Path
from typing import Any, Dict


class AmbientMediaController:
    """Applies ambient media directives and avoids reapplying unchanged assets."""

    _DEFAULT_START_MUSIC = "ship_wreck_and_arrival.mp3"

    def __init__(
        self,
        *,
        data_dir: str | Path,
        state_file: str | Path | None = None,
        auto_open_assets: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.music_dir = self.data_dir / "ambient_music"
        self.image_dir = self.data_dir / "images"
        self.state_file = Path(state_file) if state_file else self.data_dir / "runtime_media_state.json"
        self.auto_open_assets = auto_open_assets
        self._state = self._load_state()
        self._reset_session_state()
        self._bootstrap_initial_music()

    def _load_state(self) -> Dict[str, str]:
        if self.state_file.exists():
            try:
                raw = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return {
                        "ambient_music": str(raw.get("ambient_music", "none") or "none"),
                        "handout_image": str(raw.get("handout_image", "none") or "none"),
                    }
            except Exception:
                pass
        return {"ambient_music": "none", "handout_image": "none"}

    def _save_state(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(self._state, indent=2), encoding="utf-8")

    def _reset_session_state(self) -> None:
        """Start each run with a clean media state."""
        self._state = {"ambient_music": "none", "handout_image": "none"}
        self._save_state()

    def _bootstrap_initial_music(self) -> None:
        """Start session with arrival music only; image waits for DM output."""
        start_music = self._resolve_music_path(self._DEFAULT_START_MUSIC)
        if start_music.exists():
            self._open_asset(start_music)
            self._state["ambient_music"] = self._DEFAULT_START_MUSIC
        else:
            print(f"Warning: default start music file not found: {start_music}")

    @staticmethod
    def _normalize_value(value: Any) -> str:
        if value is None:
            return "none"
        text = str(value).strip()
        return text if text else "none"

    def _resolve_music_path(self, filename: str) -> Path:
        return self.music_dir / filename

    def _resolve_image_path(self, filename: str) -> Path:
        return self.image_dir / filename

    def _open_asset(self, path: Path) -> None:
        if not self.auto_open_assets:
            return
        try:
            if os.name == "nt":
                try:
                    os.startfile(str(path))  # type: ignore[attr-defined]
                    return
                except Exception:
                    subprocess.Popen(["cmd", "/c", "start", "", str(path)], shell=False)
                    return
            else:
                try:
                    subprocess.Popen(["xdg-open", str(path)], shell=False)
                    return
                except Exception:
                    webbrowser.open(path.as_uri())
                    return
        except Exception as exc:
            print(f"Warning: could not open asset {path.name}: {exc}")

    def apply_from_dm_output(self, dm_output: Dict[str, Any]) -> Dict[str, Any]:
        """Apply media updates from `game_state_update` and return what changed."""
        game_state_update = dm_output.get("game_state_update", {}) if isinstance(dm_output, dict) else {}
        if not isinstance(game_state_update, dict):
            return {"changed": False}

        next_music = self._normalize_value(game_state_update.get("ambient_music"))
        next_image = self._normalize_value(game_state_update.get("handout_image"))

        last_music = self._state.get("ambient_music", "none")
        last_image = self._state.get("handout_image", "none")

        result: Dict[str, Any] = {
            "changed": False,
            "music_changed": False,
            "image_changed": False,
            "ambient_music": next_music,
            "handout_image": next_image,
        }

        if next_music != last_music:
            result["changed"] = True
            result["music_changed"] = True
            self._state["ambient_music"] = next_music
            if next_music != "none":
                music_path = self._resolve_music_path(next_music)
                if music_path.exists():
                    self._open_asset(music_path)
                    result["music_path"] = str(music_path)
                else:
                    print(f"Warning: ambient music file not found: {music_path}")

        if next_image != last_image:
            result["changed"] = True
            result["image_changed"] = True
            self._state["handout_image"] = next_image
            if next_image != "none":
                image_path = self._resolve_image_path(next_image)
                if image_path.exists():
                    self._open_asset(image_path)
                    result["image_path"] = str(image_path)
                else:
                    print(f"Warning: handout image file not found: {image_path}")

        if result["changed"]:
            self._save_state()

        return result
