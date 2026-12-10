"""RC Studio as a workbench module (contract v1; the contract text lives in the
E-Brush repository at workbench/contract.py).

The workbench imports only this file.  ``python -m rcstudio gui`` keeps working
on its own and never imports it.  The training service starts in the background
(127.0.0.1:8766, as before); the window is built the first time a training page
is opened, so the home page is never kept waiting.  This module touches no
device: imports go through RC Studio's own offline importer, which re-checks the
handoff manifest's size and SHA-256, and training still starts only on 启动训练.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

CONTRACT = 1
REPO = Path(__file__).resolve().parents[1]

_RC_STYLE = """
QFrame#MetricCard, QFrame#SectionCard {{ border-radius: 12px; background: {card};
    border: 1px solid {border}; border-top: 1px solid {hair}; }}
QFrame#ProjectNote {{ border-radius: 9px; background: {alt}; }}
QLabel#Caption {{ font-size: 11px; color: {muted}; }}
QLabel#Metric {{ font-family: 'Georgia','Noto Serif CJK SC','SimSun'; font-size: 24px; font-weight: 700;
    color: {primary}; }}
QLabel#SectionTitle {{ font-size: 15px; font-weight: 700; }}
QPushButton#Primary {{ background: {primary}; color: {on_primary}; border: none; border-radius: 17px;
    padding: 8px 16px; font-weight: 700; }}
QPushButton#Primary:hover {{ background: {primary_container}; color: {on_primary_container}; }}
QPushButton#Danger {{ border: 1px solid {error}; color: {error}; border-radius: 17px; background: transparent; }}
QWidget#rc_workbench QTabWidget::pane {{ border: 1px solid {border}; border-radius: 10px; background: {card}; }}
"""


def _alpha(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {int(alpha * 255)})"


def lab_skin(mode, t):
    """CSS variables that give the web lab the workbench's paper / ink-teal neutrals."""
    pond = (("#173A3C", "#0A1A1C", "#2F5A57") if mode == "light" else ("#123034", "#050D0F", "#2B4F4F"))
    return {"paper": t["surface"], "surface": t["surface_low"], "ink": t["text"], "ink2": t["muted"],
            "ink3": t["outline"], "rule": t["border"], "pond0": pond[0], "pond1": pond[1], "pond-rim": pond[2],
            "btn": t["primary"], "btn-ink": t["on_primary"], "focus": t["primary"]}


class RCModule:
    id = "rcstudio"
    title = "RC 训练"
    contract = CONTRACT

    def __init__(self, host):
        self.host = host
        self.win = self.client = self.error = None
        self._mode, self._tokens = host.theme_mode, dict(host.tokens)
        self._container = self._wait = self._poll = None
        self._pending = []
        self._stats, self._stats_at, self._stats_busy = {}, -1e9, False
        self._starting = False
        paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if str(REPO) not in paths:            # the service subprocess must find this package
            os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO)] + [p for p in paths if p])
        self._start_service()
        self._refresh_stats()

    # ---- background work ----------------------------------------------
    def _start_service(self):
        if self._starting:
            return
        self._starting, self.error = True, None

        def run():
            try:
                from .client import ensure_server
                self.client = ensure_server()
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            finally:
                self._starting = False

        threading.Thread(target=run, name="RCStudioService", daemon=True).start()

    def _refresh_stats(self):
        if self._stats_busy or time.monotonic() - self._stats_at < 4.0:
            return
        self._stats_busy = True

        def run():
            try:
                from .ebrush import list_sessions
                from .storage import Workspace
                workspace = Workspace()
                runs = workspace.list_runs(200)
                sessions = list_sessions(workspace)
                self._stats = {
                    "total": len(runs),
                    "active": sum(r["status"] in ("queued", "running") for r in runs),
                    "finished": sum(r["status"] == "finished" for r in runs),
                    "sessions": len(sessions),
                    "recordings": len({s.get("recording_id") for s in sessions if not s.get("synthetic")}),
                }
            except Exception as exc:
                self._stats = {"error": str(exc)}
            finally:
                self._stats_at, self._stats_busy = time.monotonic(), False

        threading.Thread(target=run, name="RCStudioStats", daemon=True).start()

    # ---- contract: structure --------------------------------------------
    def pages(self):
        return [{"key": "train", "title": "模型训练", "icon": "reservoir", "order": 30},
                {"key": "lab", "title": "直觉实验室", "icon": "lab", "order": 40}]

    def stages(self):
        return [{"key": "train", "order": 20, "title": "模型训练", "icon": "reservoir", "page": "train",
                 "desc": "用多份独立录制训练储备池模型", "metric": {"tag": "Training"}},
                {"key": "evaluate", "order": 30, "title": "预测评估", "icon": "evaluate", "page": "train",
                 "target": {"evaluate": True}, "desc": "回放预测，与持续性基线对比", "metric": {"tag": "Evaluate"}}]

    def shortcuts(self):
        return [{"key": "lab", "title": "直觉实验室", "desc": "五步认识回声状态网络", "icon": "lab", "page": "lab"}]

    def widget(self, _key):
        if self._container is None:
            from PySide6 import QtCore, QtWidgets
            self._container = QtWidgets.QStackedWidget()
            self._container.setObjectName("rc_container")
            self._wait = self._waiting_page()
            self._container.addWidget(self._wait)
            self._poll = QtCore.QTimer(self._container)
            self._poll.setInterval(250)
            self._poll.timeout.connect(self._try_build)
            self._poll.start()
        return self._container

    def _waiting_page(self):
        from PySide6 import QtCore, QtWidgets
        page = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(page)
        column.addStretch(1)
        card = QtWidgets.QFrame()
        card.setObjectName("module_placeholder")
        card.setMaximumWidth(560)
        inner = QtWidgets.QVBoxLayout(card)
        inner.setContentsMargins(28, 24, 28, 24)
        page.title = QtWidgets.QLabel("正在启动训练服务…")
        page.title.setObjectName("placeholder_title")
        page.text = QtWidgets.QLabel("RC Studio 的计算服务（127.0.0.1:8766）正在后台启动，通常几秒内完成。"
                                     "首页与采集可以照常使用。")
        page.text.setObjectName("placeholder_text")
        page.text.setWordWrap(True)
        page.retry = QtWidgets.QPushButton("重试")
        page.retry.setObjectName("pill_primary")
        page.retry.hide()
        page.retry.clicked.connect(lambda _checked=False: self._retry())
        inner.addWidget(page.title)
        inner.addWidget(page.text)
        inner.addWidget(page.retry, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        column.addWidget(card, 0, QtCore.Qt.AlignmentFlag.AlignHCenter)
        column.addStretch(2)
        return page

    def _retry(self):
        self._wait.title.setText("正在启动训练服务…")
        self._wait.retry.hide()
        self._start_service()
        self._poll.start()

    def _try_build(self):
        if self.win is not None:
            self._poll.stop()
            return
        if self.client is not None:
            self._poll.stop()
            self._build()
        elif not self._starting and self.error:
            self._poll.stop()
            self._wait.title.setText("训练服务没有启动")
            self._wait.text.setText(f"{self.error}\n常见原因：8766 端口被旧版 RC Studio 占用。关闭它后点“重试”。")
            self._wait.retry.show()

    def _build(self):
        from . import gui
        self._remap_palette()
        embed = {"theme": self._mode, "panel": self.host.make_side_panel("train", "训练参数"),
                 "on_mode": self._mode_changed, "skin": lab_skin(self._mode, self._tokens)}
        self.win = gui.MainWindow(self.client, embed=embed)
        self._container.addWidget(self.win)
        self._container.setCurrentWidget(self.win)
        pending, self._pending = self._pending, []
        for action in pending:
            self._run(action)

    def _queue(self, action):
        if self.win is not None:
            self._run(action)
        else:
            self._pending = [a for a in self._pending if a[0] != action[0]] + [action]
            if self._container is not None:
                self._try_build()

    def _run(self, action):
        kind, value = action
        if kind == "mode":
            self.win._set_shell_mode(value)
        elif kind == "evaluate":
            try:
                if not self.win.show_latest_model():
                    self.host.show_message("还没有完成的训练。在左侧收纳栏选择数据与参数，然后启动训练。", 7000)
            except Exception as exc:
                self.host.show_message(f"读取实验失败：{exc}", 7000)
        elif kind == "import":
            if self.win.import_ebrush_path(value):
                self.win.sidebar.reveal("data")
                self.host.show_message("正在离线校验并导入；完成后在“数据来源”勾选会话再启动训练。", 8000)

    def _mode_changed(self, mode):
        self.host.publish("page.sync", {"page": "lab" if mode == "learn" else "train"})

    def activate(self, key, target):
        self._queue(("mode", "learn" if key == "lab" else "workbench"))
        if (target or {}).get("evaluate"):
            self._queue(("evaluate", None))

    # ---- contract: state --------------------------------------------------
    def summary(self):
        self._refresh_stats()
        st = self._stats
        total, active, finished = st.get("total", 0), st.get("active", 0), st.get("finished", 0)
        recordings = st.get("recordings", 0)
        if self.error and self.client is None:
            train = {"state": "blocked", "headline": "训练服务未启动"}
        elif active:
            train = {"state": "active", "headline": f"{active} 个任务运行中"}
        elif finished:
            train = {"state": "done", "headline": f"已完成 {finished} 次训练"}
        elif recordings >= 3:
            train = {"state": "idle", "headline": "数据已就绪，可开始训练"}
        else:
            train = {"state": "idle", "headline": f"已导入 {recordings} 份独立录制（需 ≥3）"}
        train["metric"] = {"tag": "Training", "value": total, "unit": "个实验", "caption": f"{active} 个任务运行中"}
        evaluate = {"state": "done" if finished else "idle",
                    "headline": f"可回放 {finished} 个模型" if finished else "等待第一个模型",
                    "metric": {"tag": "Evaluate", "value": finished, "unit": "个模型",
                               "caption": "进入预测评估" if finished else "完成一次训练后可用"}}
        if self.client is not None:
            service = {"key": "rc", "text": "训练服务 · 就绪", "level": "good"}
        elif self.error:
            service = {"key": "rc", "text": "训练服务 · 未启动", "level": "error", "tooltip": self.error}
        else:
            service = {"key": "rc", "text": "训练服务 · 启动中", "level": "idle"}
        return {"stages": {"train": train, "evaluate": evaluate}, "status": [service]}

    # ---- contract: requests between modules -------------------------------
    def accepts(self):
        return {"data.import"}

    def handle(self, event, payload):
        if event == "data.import" and (payload or {}).get("path"):
            self.host.navigate("train")
            self._queue(("import", payload["path"]))

    # ---- contract: look and lifecycle --------------------------------------
    def _remap_palette(self):
        from . import gui
        t = self._tokens
        gui.PALETTE[self._mode].update({
            "bg": t["surface"], "panel": t["surface_low"], "panel_alt": t["surface_high"], "ink": t["text"],
            "sub": t["muted"], "stroke": t["border"], "primary": t["primary"], "on_primary": t["on_primary"],
            "accent": t["cinnabar"], "blue": "#3F6F96" if self._mode == "light" else "#8BB7DD",
            "warning": t["error"], "plot": t["surface_low"]})

    def style_sheet(self, _mode, t):
        return _RC_STYLE.format(card=_alpha(t["card"], .93), border=t["border"], hair=_alpha(t["gold"], .45),
                                alt=t["surface_high"], muted=t["muted"], primary=t["primary"],
                                on_primary=t["on_primary"], primary_container=t["primary_container"],
                                on_primary_container=t["on_primary_container"], error=t["error"])

    def apply_theme(self, mode, tokens):
        self._mode, self._tokens = mode, dict(tokens)
        if self.win is not None:
            self._remap_palette()
            self.win.apply_hosted_theme(mode, lab_skin(mode, self._tokens))

    def help_target(self, _page=None):
        return getattr(self.win, "learning", None) if self.win is not None else None

    def shutdown(self):
        if self._poll is not None:
            self._poll.stop()
        if self.win is not None:
            self.win.shutdown()


def create_module(host):
    return RCModule(host)
