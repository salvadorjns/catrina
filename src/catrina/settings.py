"""Persistent user settings (QSettings)."""
from __future__ import annotations

import json
import os

from PySide6.QtCore import QSettings


class Settings:
    def __init__(self):
        self.q = QSettings("CATRINA", "CATRINA")

    def get(self, key, default=None):
        v = self.q.value(key, default)
        return default if v is None else v

    def set(self, key, value):
        self.q.setValue(key, value)
        self.q.sync()

    @property
    def orca_dir(self) -> str:
        return str(self.get("orca_dir", os.environ.get("ORCA_DIR", "")) or "")

    @orca_dir.setter
    def orca_dir(self, v):
        self.set("orca_dir", v or "")

    @property
    def theme(self) -> str:
        return str(self.get("theme", "dark"))

    @theme.setter
    def theme(self, v):
        self.set("theme", v)

    @property
    def recent(self) -> list:
        try:
            return list(json.loads(self.get("recent", "[]")))
        except Exception:
            return []

    def add_recent(self, path: str):
        r = [p for p in self.recent if p != path]
        r.insert(0, path)
        self.set("recent", json.dumps(r[:12]))

    @property
    def run_options(self) -> dict:
        try:
            return dict(json.loads(self.get("run_options", "{}")))
        except Exception:
            return {}

    @run_options.setter
    def run_options(self, d: dict):
        self.set("run_options", json.dumps(d))

    @property
    def show_welcome(self) -> bool:
        return str(self.get("show_welcome", "true")).lower() == "true"

    @property
    def view_style(self) -> dict:
        try:
            return dict(json.loads(self.get("view_style", "{}")))
        except Exception:
            return {}

    @view_style.setter
    def view_style(self, d: dict):
        self.set("view_style", json.dumps(d))
