"""메인 윈도우 (간소화판): 좌측 이미지, 우측 상단 그래프, 우측 하단 옵션 두 칸. 스크롤 없이 한 화면."""
from __future__ import annotations

import csv
import os
import sys
import time
import traceback

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import __version__, theme
from .clustering import (ClusterResult, classify_pixels_by_roi, cluster_pieces, cluster_pixels, display_stats,
                         piece_features, relabel, restrict_pixel_result)
from .derivative import invert_spectrum, smooth_spectrum
from .io_utils import FILE_FILTER, SUPPORTED_EXTS, Cube, load_cube
from .processing import CompositeCache, binned_spectrum, false_color, pca_composite, rect_spectrum, snv
from .sam_engine import SamEngine, SegmentationResult
from .widgets.dialogs import AslsDialog, DerivDialog, RoiClassDialog
from .widgets.image_view import ImageCanvas
from .widgets.panels import X_KINDS, SamPanel, ViewPanel
from .widgets.plot_area import PlotArea

ORG, APP = "SPILab", "HSIViewer"
MAX_RECENT = 10


# --------------------------------------------------------------------------- 백그라운드 로더
class _LoadSignals(QtCore.QObject):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)


class _LoadTask(QtCore.QRunnable):
    def __init__(self, path: str):
        super().__init__()
        self.path = path
        self.signals = _LoadSignals()

    def run(self):
        try:
            self.signals.done.emit(load_cube(self.path))
        except Exception as e:  # noqa: BLE001
            self.signals.failed.emit(f"{e}\n{traceback.format_exc()}")


class _ProcSignals(QtCore.QObject):
    progress = QtCore.Signal(int, int)
    done = QtCore.Signal(object, str)
    failed = QtCore.Signal(str)


class _ProcTask(QtCore.QRunnable):
    """배경 빼기 / AsLS / 미분 처리를 백그라운드에서 실행 (B-097, B-099, B-105). torch는 여기서 처음 불러온다.
    steps: [(kind, params), ...] 를 차례로 적용 (kind: "bg", "asls", "deriv"). 원본에서 시작 (B-103).
    data 는 시작 밴드부터 잘린 원본 (B-106). clip=True 면 마지막에 음수를 0으로."""

    def __init__(self, steps: list, data: np.ndarray, clip: bool = False):
        super().__init__()
        self.steps, self.data, self.clip = steps, data, clip
        self.signals = _ProcSignals()

    def run(self):
        try:
            out, devs = self.data, []
            for kind, p in self.steps:
                if kind == "bg" and not p["scale"]:   # 단일 빼기 (B-105). spec (B,)가 (H, W, B)에 자동으로 맞춰짐
                    out = out - p["spec"]
                    continue
                if kind == "bg":   # 픽셀별 배율 맞춤 y − k·bg (B-106)
                    from .baseline import bg_scale_cube

                    out, dev = bg_scale_cube(out, p["spec"], p["median"], progress=self.signals.progress.emit)
                elif kind == "asls":
                    from .baseline import asls_cube

                    out, dev = asls_cube(out, 10.0 ** p["lam_exp"], 10.0 ** (-p["p_exp"]),
                                         progress=self.signals.progress.emit)   # 반복 5 고정 (B-106)
                else:
                    from .derivative import derivative_cube

                    out, dev = derivative_cube(out, p["order"], p["window"], p["poly"],
                                               progress=self.signals.progress.emit)
                if dev not in devs:
                    devs.append(dev)
            if self.clip:   # 처리 결과의 음수를 0으로 (B-106). out 은 단계마다 새로 만든 배열이라 그 자리에서 바꿔도 원본은 그대로
                np.maximum(out, 0, out=out)
            self.signals.done.emit(out, " / ".join(devs) or "CPU")
        except Exception as e:  # noqa: BLE001
            self.signals.failed.emit(f"{e}\n{traceback.format_exc()}")


# =============================================================================
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"HSI Viewer {__version__}")
        self.resize(1700, 960)
        self.setAcceptDrops(True)
        self.settings = QtCore.QSettings(ORG, APP)

        self.cube: Cube | None = None
        self.entries: list[dict] = []
        self.rgb_bands = [1, 3, 4]
        self._last_n_bands = -1
        self.cache = CompositeCache()
        self._pca_cache: tuple[int, np.ndarray] | None = None
        self.seg: SegmentationResult | None = None
        self.clus: ClusterResult | None = None
        self.selected_piece = 0
        self._piece_disp = None   # 객체별 스펙트럼 {"raw": (N,B), "snv": (N,B)}
        self._last_rgb: np.ndarray | None = None
        self._last_rgb_key = None
        self._pending_cluster = False
        self._pending_direct = False   # 점·박스 지정 결과를 기다리는 중
        self._load_task = None
        self.pool = QtCore.QThreadPool.globalInstance()
        # AsLS / 미분 전용: 작업마다 새 스레드 (expiry 0). 같은 풀 스레드를 다시 써서 torch CUDA를
        # 두 번째로 돌리면 프로그램이 죽는 문제가 있어서 (B-099에서 확인)
        self.proc_pool = QtCore.QThreadPool(self)
        self.proc_pool.setExpiryTimeout(0)
        # 처리 켜고 끄기 (B-103): 원본 큐브 값은 따로 들고 있고, 처리 결과는 늘 원본에서 새로 계산한다
        self._orig_data: np.ndarray | None = None
        self._orig_wl: np.ndarray | None = None   # 원본 파장 (B-106: 시작 밴드로 자르면 cube.wavelengths 도 잘림)
        self._proc_key = ((), None)       # 지금 화면에 적용된 (처리 단계들, (시작 밴드, 음수 자르기)). 처리 없음 = ((), None)
        self._bg: dict | None = None       # 배경 스펙트럼 (B-105): 고른 순간 원본에서 잰 값 {label, x, y, bin, spec}
        self._proc_ui = (False, 0, None)  # 그때의 (AsLS 체크, 미분 선택, 배경) — 실패하면 이 상태로 되돌린다
        self._proc_busy = self._proc_again = False   # 계산 중 / 계산 중에 선택이 바뀜

        self._build_ui()
        self._build_toolbar()
        self._build_statusbar()
        self._build_shortcuts()
        self._connect()

        self.sam = SamEngine("", self)  # 경로는 메인 앱의 'SAM 3 로드'가 set_sam_path로 넣어 준다
        self.sam.status.connect(self._sam_status)
        self.sam.model_ready.connect(self._sam_ready)
        self.sam.finished.connect(self._sam_finished)
        self.sam.failed.connect(self._sam_failed)
        self.sam_panel.set_model_state("missing" if not self.sam.model_exists else "idle")

        self._render_timer = QtCore.QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(16)
        self._render_timer.timeout.connect(self._render_base)

        self._restore_settings()
        self._update_recent_menu()
        self._refresh_entries()
        self.spectrum.set_cursors_visible(False)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        self.canvas = ImageCanvas()
        self.plots = PlotArea()
        self.spectrum = self.plots.spectrum
        self.piece_view = self.plots.piece
        self.cluster_view = self.plots.cluster

        self.view_panel = ViewPanel()
        self.sam_panel = SamPanel()
        options = QtWidgets.QWidget()
        ol = QtWidgets.QHBoxLayout(options)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(8)
        ol.addWidget(self.view_panel, 1)
        ol.addWidget(self.sam_panel, 1)
        for p in (self.view_panel, self.sam_panel):
            p.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        self.right_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.right_split.addWidget(self._framed(self.plots))
        self.right_split.addWidget(options)
        self.right_split.setStretchFactor(0, 1)
        self.right_split.setStretchFactor(1, 0)
        self.right_split.setCollapsible(1, False)

        self.main_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.main_split.addWidget(self._framed(self.canvas))
        self.main_split.addWidget(self.right_split)
        self.main_split.setStretchFactor(0, 5)
        self.main_split.setStretchFactor(1, 4)
        root.addWidget(self.main_split, 1)

    @staticmethod
    def _framed(w: QtWidgets.QWidget) -> QtWidgets.QFrame:
        f = QtWidgets.QFrame()
        f.setObjectName("Card")
        lay = QtWidgets.QVBoxLayout(f)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(w)
        return f

    def _build_toolbar(self):
        tb = QtWidgets.QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)

        act = QtGui.QAction("열기…", self)
        act.setShortcut(QtGui.QKeySequence.Open)
        act.triggered.connect(self.open_dialog)
        tb.addAction(act)

        self.recent_menu = QtWidgets.QMenu("최근 파일", self)
        b = QtWidgets.QToolButton()
        b.setText("최근 파일 ▾")
        b.setMenu(self.recent_menu)
        b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        tb.addWidget(b)
        tb.addSeparator()

        act = QtGui.QAction("화면 맞춤", self)
        act.setShortcut("F")
        act.triggered.connect(self.canvas.fit_view)
        tb.addAction(act)
        self.act_aspect = QtGui.QAction("비율 고정", self)
        self.act_aspect.setCheckable(True)
        self.act_aspect.setChecked(True)
        self.act_aspect.setToolTip("켜짐: 픽셀을 정사각형으로 표시 · 꺼짐: 화면에 맞게 늘림\n"
                                   "(가로세로 비율이 6:1을 넘는 큐브는 열 때 자동으로 꺼짐)")
        self.act_aspect.toggled.connect(self.canvas.set_aspect_locked)
        self.canvas.aspectChanged.connect(self._sync_aspect_action)
        tb.addAction(self.act_aspect)

        act = QtGui.QAction("False color 저장", self)
        act.setToolTip("현재 합성 이미지를 PNG로 저장")
        act.triggered.connect(self.export_false_color)
        tb.addAction(act)
        act = QtGui.QAction("화면 캡처", self)
        act.triggered.connect(self.export_screenshot)
        tb.addAction(act)
        tb.addSeparator()
        # 처리는 켜고 끄는 방식 (B-103): 늘 원본에서 시작해 켜진 것만 배경 빼기 → AsLS → 미분 순으로 적용
        self.cmb_bg = QtWidgets.QComboBox()
        self.cmb_bg.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.cmb_bg.setToolTip("고른 포인트의 원본 스펙트럼(binning 설정이면 binning 평균)을 모든 픽셀에서 뺌.\n"
                               "AsLS / 미분보다 먼저 적용. 고른 순간의 값을 쓰므로 포인트를 옮기면 다시 고르세요")
        self.cmb_bg.activated.connect(self._on_bg_chosen)   # activated: 사용자가 고를 때만 (목록을 다시 채울 때는 안 불림)
        tb.addWidget(self.cmb_bg)
        self.chk_asls = QtWidgets.QCheckBox("AsLS 활성화")
        self.chk_asls.setToolTip("켜면 원본 큐브에 AsLS 베이스라인 제거를 적용, 끄면 원본으로 돌아감 (CUDA 있으면 GPU)")
        self.chk_asls.toggled.connect(self._apply_proc)
        tb.addWidget(self.chk_asls)
        self.cmb_deriv = QtWidgets.QComboBox()
        self.cmb_deriv.addItems(["미분 끔", "미분 1차", "미분 2차"])   # 번호 = 미분 차수 (0 = 끔)
        self.cmb_deriv.setToolTip("Savitzky-Golay 미분. AsLS가 켜져 있으면 AsLS 결과에 적용 (CUDA 있으면 GPU)")
        self.cmb_deriv.currentIndexChanged.connect(self._apply_proc)
        tb.addWidget(self.cmb_deriv)
        # 설정 대화상자 두 개는 메뉴 하나로 묶는다 (도구 모음 폭 절약)
        menu = QtWidgets.QMenu(self)
        act = menu.addAction("AsLS 설정…")
        act.setToolTip("λ, p, 시작 밴드. '처리'를 누르면 AsLS를 켜고 다시 계산")
        act.triggered.connect(self.run_asls)
        act = menu.addAction("미분 설정…")
        act.setToolTip("윈도우, 다항 차수, 시작 밴드. '처리'를 누르면 미분을 켜고 다시 계산")
        act.triggered.connect(self.run_deriv)
        menu.addSeparator()
        # 켜고 끄는 처리 옵션 (B-106). 설정에 저장되고, 바꾸면 바로 다시 계산
        self.proc_opts = {}
        for key, text, default, tip in (
                ("bg_scale", "배경 배율 맞춤", True,
                 "픽셀마다 y − k·배경. k는 비대칭 가중 최소제곱(반복 5, 피크는 작은 가중치), k ≥ 0.\n끄면 배경을 그대로 한 번 뺌"),
                ("bg_median", "k 맵 3×3 중앙값", False, "배율 맞춤에서 구한 k 맵에 3×3 중앙값 필터 (튀는 픽셀 정리)"),
                ("clip_neg", "음수를 0으로 자르기", False, "켜진 처리를 모두 한 뒤 음수 값을 0으로")):
            act = menu.addAction(text)
            act.setCheckable(True)
            act.setChecked(self.settings.value(f"proc/{key}", default, type=bool))
            act.setToolTip(tip)
            # lambda 기본값 k=key: 반복문 변수를 그 순간 값으로 묶어 둔다 (안 하면 마지막 key만 남음)
            act.toggled.connect(lambda on, k=key: (self.settings.setValue(f"proc/{k}", on), self._apply_proc()))
            self.proc_opts[key] = act
        menu.setToolTipsVisible(True)
        b = QtWidgets.QToolButton()
        b.setText("설정 ▾")
        b.setToolTip("AsLS / 미분 설정 (시작 밴드는 모든 처리가 같이 씀), 배경 배율 맞춤, 음수 자르기")
        b.setMenu(menu)
        b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        tb.addWidget(b)
        act = QtGui.QAction("큐브 저장…", self)
        act.setToolTip("지금 화면의 큐브(켜진 처리를 적용한 결과)를 MAT 또는 NPY로 저장")
        act.triggered.connect(self.save_cube)
        tb.addAction(act)

        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.file_label = QtWidgets.QLabel("파일 없음")
        self.file_label.setObjectName("Muted")
        tb.addWidget(self.file_label)
        tb.addWidget(QtWidgets.QLabel("  "))

    def _build_statusbar(self):
        sb = self.statusBar()
        self.lbl_cursor = QtWidgets.QLabel("")
        self.lbl_cursor.setObjectName("Mono")
        self.lbl_cursor.setMinimumWidth(260)
        self.lbl_shape = QtWidgets.QLabel("")
        self.lbl_sam = QtWidgets.QLabel("SAM3: 대기")
        sb.addWidget(self.lbl_cursor)
        sb.addPermanentWidget(self.lbl_shape)
        sb.addPermanentWidget(self.lbl_sam)

    def _build_shortcuts(self):
        for key, fn in (
            ("1", lambda: self.view_panel.mode.setCurrentIndex(0)),
            ("2", lambda: self.view_panel.mode.setCurrentIndex(1)),
            ("3", lambda: self.view_panel.mode.setCurrentIndex(2)),
            ("O", lambda: self.sam_panel.chk_overlay.toggle()),
            ("B", lambda: self.sam_panel.btn_direct.toggle()),
            ("Ctrl+E", self.export_spectra),
            ("Ctrl+Shift+C", self.clear_entries),
        ):
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.activated.connect(fn)

    def _connect(self):
        c = self.canvas
        c.pointAdded.connect(self.add_point)
        c.pointRemoveRequested.connect(self.remove_nearest_point)
        c.pointMoved.connect(self.move_point)
        c.pointMoveFinished.connect(self._refresh_entries)
        c.hovered.connect(self._on_hover)
        c.roiChanged.connect(self._on_roi_changed)
        c.roiRemoveRequested.connect(self._on_roi_remove)
        c.pieceClicked.connect(self.select_piece)
        c.pieceContextRequested.connect(self._piece_menu)
        c.promptClicked.connect(lambda x, y: self.run_direct(points=[[x + 0.5, y + 0.5]]))   # 픽셀 중심
        c.boxDrawn.connect(lambda x0, y0, x1, y1: self.run_direct(box=[x0, y0, x1, y1]))
        self.spectrum.cursorMoved.connect(self._on_cursor_moved)
        self.piece_view.pieceClicked.connect(self.select_piece)

        v = self.view_panel
        v.changed.connect(self._schedule_render)
        v.spectraChanged.connect(self._refresh_entries)
        v.axisChanged.connect(self._on_x_axis_changed)
        v.bandChanged.connect(self._on_band_spin)
        v.addRoiRequested.connect(self.add_roi)
        v.clearRequested.connect(self.clear_entries)
        v.exportRequested.connect(self.export_spectra)

        p = self.sam_panel
        p.runRequested.connect(lambda: self.run_detection(cluster_after=False))
        p.clusterRequested.connect(self.run_clustering)
        p.clearRequested.connect(self.clear_segmentation)
        p.exportRequested.connect(self.export_sam)
        p.overlayChanged.connect(self._render_overlay)
        p.overlayChanged.connect(self._update_piece_view)
        p.loadModelRequested.connect(self._sam_load)
        p.directToggled.connect(self._on_direct_toggled)

    # ------------------------------------------------------------------ 설정 / 최근 파일
    def _restore_settings(self):
        g = self.settings.value("geometry")
        if g is not None:
            self.restoreGeometry(g)
        st = self.settings.value("main_split_v3")
        if st is not None:
            self.main_split.restoreState(st)
        else:
            self.main_split.setSizes([900, 760])
        opt_h = max(self.view_panel.sizeHint().height(), self.sam_panel.sizeHint().height()) + 8
        self.right_split.setSizes([max(300, self.height() - opt_h - 120), opt_h])
        prompt = self.settings.value("prompt", "")
        if prompt:
            self.sam_panel.prompt.setText(prompt)

    def closeEvent(self, ev):
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("main_split_v3", self.main_split.saveState())
        self.settings.setValue("prompt", self.sam_panel.prompt.text())
        try:
            self.sam.shutdown()
        except Exception:
            pass
        super().closeEvent(ev)

    def _recent(self) -> list[str]:
        v = self.settings.value("recent", [])
        if isinstance(v, str):
            v = [v]
        return [p for p in (v or []) if isinstance(p, str)]

    def _push_recent(self, path: str):
        r = [p for p in self._recent() if p != path]
        r.insert(0, path)
        self.settings.setValue("recent", r[:MAX_RECENT])
        self.settings.setValue("last_dir", os.path.dirname(path))
        self._update_recent_menu()

    def _update_recent_menu(self):
        self.recent_menu.clear()
        rec = self._recent()
        if not rec:
            self.recent_menu.addAction("(비어 있음)").setEnabled(False)
            return
        for p in rec:
            self.recent_menu.addAction(os.path.basename(p), lambda p=p: self.open_file(p)).setToolTip(p)

    def _last_dir(self) -> str:
        return self.settings.value("last_dir", "") or ""

    # ------------------------------------------------------------------ 파일 로드
    def open_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "초분광 이미지 열기", self._last_dir(), FILE_FILTER)
        if path:
            self.open_file(path)

    def open_file(self, path: str):
        if not os.path.isfile(path):
            self._error(f"파일을 찾을 수 없습니다:\n{path}")
            return
        self.statusBar().showMessage(f"{os.path.basename(path)} 불러오는 중…")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.BusyCursor)
        self.setEnabled(False)
        task = _LoadTask(path)
        task.signals.done.connect(self._on_loaded)
        task.signals.failed.connect(self._on_load_failed)
        self._load_task = task
        self.pool.start(task)

    def _on_load_failed(self, msg: str):
        QtWidgets.QApplication.restoreOverrideCursor()
        self.setEnabled(True)
        self.statusBar().clearMessage()
        self._error(f"파일을 불러오지 못했습니다:\n{msg}")

    def _sync_aspect_action(self, locked: bool):
        if self.act_aspect.isChecked() != locked:
            self.act_aspect.blockSignals(True)
            self.act_aspect.setChecked(locked)
            self.act_aspect.blockSignals(False)

    def _on_loaded(self, cube: Cube):
        QtWidgets.QApplication.restoreOverrideCursor()
        self.setEnabled(True)
        self.cube = cube
        self._orig_data = cube.data   # 원본 보존 (B-103). 처리를 모두 끄면 이 배열을 그대로 다시 쓴다
        self._orig_wl = cube.wavelengths
        self._proc_key, self._proc_ui = ((), None), (False, 0, None)
        self._set_proc_ui(False, 0, None)   # 새 파일은 처리 꺼진 상태로 시작
        self._pca_cache = None
        self._last_rgb_key = None
        self.cache.reset(id(cube.data))
        n = cube.n_bands
        if n != self._last_n_bands:
            # 밴드 수가 바뀌면 기본 R/G/B를 새로 정한다: 밴드가 적으면 1/3/4(SWIR 6밴드 관례), 많으면 20/50/80% 지점
            self._last_n_bands = n
            self.rgb_bands = [1, 3, 4] if n <= 8 else [int(n * 0.2), int(n * 0.5), int(n * 0.8)]
        self.rgb_bands = [min(b, n - 1) for b in self.rgb_bands]
        if n >= 3 and len(set(self.rgb_bands)) < 3:
            self.rgb_bands = [0, n // 2, n - 1]
        self.entries.clear()
        self.canvas.clear_all()
        self.clear_segmentation(silent=True)
        self.view_panel.set_n_bands(n)
        self.view_panel.set_bands(self.rgb_bands)
        self._reset_x_axis()
        self._apply_axis()
        self.spectrum.set_cursors_visible(self.view_panel.state()["mode"] == 0)
        h, w, b = cube.shape
        self._update_file_label()
        self.lbl_shape.setText(f"{w} × {h} px · {b} 밴드 · {cube.data.nbytes / 1e6:.0f} MB")
        self.setWindowTitle(f"{cube.name} — HSI Viewer")
        self._push_recent(cube.path)
        self._render_base(reset_view=True)
        self._refresh_entries()
        self.statusBar().showMessage(f"{cube.name} 불러옴  ({w}×{h}×{b})", 4000)

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls() and any(u.toLocalFile().lower().endswith(SUPPORTED_EXTS) for u in ev.mimeData().urls()):
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        for u in ev.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(SUPPORTED_EXTS):
                self.open_file(p)
                return

    # ------------------------------------------------------------------ 축
    def _reset_x_axis(self):
        """새 파일: 파장 정보가 있으면 Wavelength + 첫/끝 파장, 없으면 밴드 번호 (B-104)"""
        n = self.cube.n_bands
        if self.cube.has_wavelengths:
            wl = self.cube.wavelengths
            self.view_panel.set_x_axis(1, float(wl[0]), float(wl[-1]))
        else:
            self.view_panel.set_x_axis(0, 0.0, float(n - 1))

    def _axis(self) -> tuple[np.ndarray, str]:
        if self.cube is None:
            return np.arange(1, dtype=np.float32), "밴드"
        # 축은 원본 밴드 전체 기준으로 만들고, 시작 밴드로 잘렸으면 같은 만큼 앞을 잘라낸다 (B-106)
        n = self._orig_data.shape[2]
        b0 = self.cube.meta.get("band_start", 0)
        kind, a, b = self.view_panel.x_axis()
        if kind == 0 or (n > 1 and a == b):   # 시작 = 끝이면 축을 만들 수 없으니 밴드 번호 (원본 번호 그대로)
            return np.arange(n, dtype=np.float32)[b0:], X_KINDS[0]
        wl = self._orig_wl
        if kind == 1 and wl is not None and len(wl) == n:
            # 시작/끝을 파일 값 그대로 두었으면 파일의 파장 배열을 그대로 쓴다 (간격이 고르지 않아도 정확).
            # 입력 칸은 소수 둘째 자리까지라 그만큼의 차이는 같은 값으로 본다
            if abs(a - float(wl[0])) < 0.006 and abs(b - float(wl[-1])) < 0.006:
                return wl[b0:], X_KINDS[1]
        # 직접 입력: 시작~끝을 밴드 수만큼 같은 간격으로 (시작 > 끝이면 줄어드는 축)
        return np.linspace(a, b, n, dtype=np.float32)[b0:], X_KINDS[kind]

    def _on_x_axis_changed(self):
        kind, a, b = self.view_panel.x_axis()
        if self.cube is None:
            return
        if kind != 0 and self.cube.n_bands > 1 and a == b:
            self.statusBar().showMessage("X축 시작과 끝이 같습니다. 다른 값을 넣을 때까지 밴드 번호로 표시합니다.", 5000)
        self._apply_axis()
        self._refresh_entries()   # 저장된 x로 곡선을 다시 그린다

    def _ylabel(self, use_snv: bool) -> str:
        """스펙트럼 Y축 이름. 미분이 켜져 있으면 미분 차수를 붙인다 (B-104)"""
        base = "SNV" if use_snv else "세기 (Intensity)"
        d = [t for t in self.cube.meta.get("proc_short", []) if t in ("D1", "D2")] if self.cube is not None else []
        if d:
            order = d[-1][1]
            base = f"SNV ({order}차 미분)" if use_snv else f"{order}차 미분 (Intensity)"
        return base + (" · 반전" if self.view_panel.state()["spec_invert"] else "")   # B-108

    def _apply_axis(self):
        x, label = self._axis()
        self.spectrum.set_axis(x, label)
        self.piece_view.set_axis(x, label)
        self.cluster_view.set_axis(x, label)
        self.spectrum.set_cursors(tuple(self.rgb_bands))

    # ------------------------------------------------------------------ 렌더링
    def _schedule_render(self):
        self._render_timer.start()

    def _current_rgb(self) -> np.ndarray:
        st = self.view_panel.state()
        key = (id(self.cube.data), tuple(self.rgb_bands), round(st["low"], 2), round(st["high"], 2), st["invert"])
        if self._last_rgb is None or key != self._last_rgb_key:
            self._last_rgb = false_color(self.cube.data, tuple(self.rgb_bands), st["low"], st["high"], st["invert"], self.cache)
            self._last_rgb_key = key
        return self._last_rgb

    def _render_base(self, reset_view: bool = False):
        if self.cube is None:
            return
        st = self.view_panel.state()
        mode = st["mode"]
        self.spectrum.set_cursors_visible(mode == 0)
        if mode == 0:
            self.canvas.set_image(self._current_rgb(), reset_view=reset_view)
        elif mode == 1:
            b = int(np.clip(st["band"], 0, self.cube.n_bands - 1))
            lo, hi = self.cache.levels(self.cube.data, b, st["low"], st["high"])
            if st["invert"]:
                lo, hi = hi, lo
            self.canvas.set_image(self.cube.data[:, :, b], levels=(lo, hi), lut=self._lut("viridis"), reset_view=reset_view)
        else:
            if self._pca_cache is None or self._pca_cache[0] != id(self.cube.data):
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.BusyCursor)
                try:
                    self._pca_cache = (id(self.cube.data), pca_composite(self.cube.data))
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()
            sc = self._pca_cache[1]
            out = np.empty(sc.shape, np.uint8)
            for i in range(3):
                flat = sc[:, :, i].ravel()[:: max(1, sc[:, :, i].size // 200_000)]
                lo, hi = np.percentile(flat, (st["low"], st["high"]))
                v = (sc[:, :, i] - lo) * (255.0 / (hi - lo + 1e-8))
                np.clip(v, 0, 255, out=v)
                out[:, :, i] = (255 - v if st["invert"] else v).astype(np.uint8)
            self.canvas.set_image(out, reset_view=reset_view)
        self._render_overlay()

    @staticmethod
    def _lut(name: str):
        try:
            import pyqtgraph as pg

            return pg.colormap.get(name, source="matplotlib").getLookupTable(0.0, 1.0, 256)
        except Exception:
            return None

    def _render_overlay(self):
        # 클러스터링 결과가 없으면 "클러스터별"을 고를 수 없게 하고, 골라져 있으면 "객체별"로 되돌린다
        kind_ctl = self.sam_panel.overlay_kind
        kind_ctl.setEnabledIndex(2, self.clus is not None)
        if self.clus is None and kind_ctl.current() == 2:
            kind_ctl.setCurrent(0)
        if self.cube is None or self.seg is None:
            self.canvas.set_overlay(None)
            self.canvas.set_piece_labels(None)
            self.canvas.set_highlight(None)
            return
        ov = self.sam_panel.overlay_state()
        if not ov["overlay"]:
            self.canvas.set_overlay(None)
            self.canvas.set_piece_labels(None, self.seg.label_map)
            self.canvas.set_highlight(None)
            return
        alpha = int(round(ov["opacity"] * 255))
        if ov["kind"] == 2 and self.clus is not None and self.clus.extra.get("pixel_level"):
            self._render_pixel_overlay(alpha)
            return
        lut = np.zeros((len(self.seg.pieces) + 1, 4), np.uint8)
        labels = []
        for q in self.seg.pieces:
            col, text = self._piece_color(q)
            a = alpha
            if self.selected_piece and q.id == self.selected_piece:
                a = min(255, alpha + 80)
            elif self.selected_piece:
                a = max(0, alpha - 40)
            lut[q.id] = (*theme.hex_to_rgb(col), a)
            labels.append((q.centroid[0] + 0.5, q.centroid[1] + 0.5, text, col))
        self.canvas.set_overlay(np.ascontiguousarray(lut[self.seg.label_map]))
        self.canvas.set_piece_labels(labels, self.seg.label_map)
        bbox = None
        if self.selected_piece:
            q = self.seg.pieces[self.selected_piece - 1]
            bbox = (q.bbox[0], q.bbox[1], q.bbox[2] + 1, q.bbox[3] + 1)
        self.canvas.set_highlight(bbox)

    def _render_pixel_overlay(self, alpha: int):
        """픽셀 단위 분류(픽셀 클러스터 / ROI)는 픽셀마다 클래스 색으로 칠한다.
        객체를 선택하면 그 객체 밖은 흐리게."""
        c = self.clus
        cols = self._class_colors()
        lut = np.zeros((c.k + 1, 4), np.uint8)              # 0 = 객체 밖(-1)
        for i in range(c.k):
            lut[i + 1] = (*theme.hex_to_rgb(cols[i % len(cols)]), alpha)
        rgba = lut[c.cluster_map + 1]
        if self.selected_piece:
            a = rgba[..., 3].astype(np.int32)
            sel = self.seg.label_map == self.selected_piece
            rgba[..., 3] = np.where(sel, np.minimum(255, a + 60), a // 3).astype(np.uint8)
        self.canvas.set_overlay(np.ascontiguousarray(rgba))
        labels = [(q.centroid[0] + 0.5, q.centroid[1] + 0.5, f"{q.id}", theme.TEXT) for q in self.seg.pieces]
        self.canvas.set_piece_labels(labels, self.seg.label_map)
        bbox = None
        if self.selected_piece:
            q = self.seg.pieces[self.selected_piece - 1]
            bbox = (q.bbox[0], q.bbox[1], q.bbox[2] + 1, q.bbox[3] + 1)
        self.canvas.set_highlight(bbox)

    # ------------------------------------------------------------------ 밴드 커서
    def _on_cursor_moved(self, i: int, band: int):
        if self.cube is None:
            return
        self.rgb_bands[i] = int(band)
        self.view_panel.set_bands(self.rgb_bands)
        if self.view_panel.state()["mode"] == 0:
            self._schedule_render()

    def _on_band_spin(self, i: int, band: int):
        if self.cube is None:
            return
        self.rgb_bands[i] = int(np.clip(band, 0, self.cube.n_bands - 1))
        self.spectrum.set_cursors(tuple(self.rgb_bands))
        self._schedule_render()

    # ------------------------------------------------------------------ 포인트 / ROI
    def _next_color(self) -> str:
        used = [e["color"] for e in self.entries]
        for c in theme.POINT_COLORS:
            if c not in used:
                return c
        return theme.POINT_COLORS[len(self.entries) % len(theme.POINT_COLORS)]

    def _next_label(self, prefix: str) -> str:
        n = 1
        labels = {e["label"] for e in self.entries}
        while f"{prefix}{n}" in labels:
            n += 1
        return f"{prefix}{n}"

    def add_point(self, x: int, y: int):
        if self.cube is None:
            return
        self.entries.append({"kind": "point", "x": int(x), "y": int(y), "label": self._next_label("P"), "color": self._next_color()})
        self._refresh_entries()

    def remove_nearest_point(self, x: int, y: int):
        pts = [(i, e) for i, e in enumerate(self.entries) if e["kind"] == "point"]
        if not pts:
            return
        i, _ = min(pts, key=lambda t: (t[1]["x"] - x) ** 2 + (t[1]["y"] - y) ** 2)
        self.remove_entry(i)

    def move_point(self, idx: int, x: int, y: int):
        pts = [i for i, e in enumerate(self.entries) if e["kind"] == "point"]
        if idx < len(pts):
            e = self.entries[pts[idx]]
            e["x"], e["y"] = int(x), int(y)
            self._refresh_entries()

    def remove_entry(self, idx: int):
        if not (0 <= idx < len(self.entries)):
            return
        e = self.entries.pop(idx)
        if e["kind"] == "roi":
            self.canvas.remove_roi(e["roi_idx"])
            for o in self.entries:
                if o["kind"] == "roi" and o["roi_idx"] > e["roi_idx"]:
                    o["roi_idx"] -= 1
        self._refresh_entries()

    def clear_entries(self):
        self.entries.clear()
        self.canvas.clear_rois()
        self._refresh_entries()

    def add_roi(self):
        if self.cube is None:
            return
        color = self._next_color()
        ri = self.canvas.add_roi(color)
        if ri >= 0:
            self.entries.append({"kind": "roi", "roi_idx": ri, "rect": self.canvas.roi_rect(ri), "label": self._next_label("R"), "color": color})
            self._refresh_entries()

    def _on_roi_changed(self, ri: int):
        for e in self.entries:
            if e["kind"] == "roi" and e["roi_idx"] == ri:
                e["rect"] = self.canvas.roi_rect(ri)
        self._refresh_entries()

    def _on_roi_remove(self, ri: int):
        for i, e in enumerate(self.entries):
            if e["kind"] == "roi" and e["roi_idx"] == ri:
                self.remove_entry(i)
                return

    def _entry_spectrum(self, e: dict, bin_size: int, use_snv: bool, flt: tuple, inv: bool):
        data = self.cube.data
        if e["kind"] == "point":
            spec, _ = binned_spectrum(data, e["x"], e["y"], bin_size)
            sd = None
        else:
            x0, y0, x1, y1 = e["rect"]
            spec, sd = rect_spectrum(data, x0, y0, x1, y1)
        spec = smooth_spectrum(spec, *flt)    # B-107 필터 (SNV 전에). *flt: (종류, 윈도우, 차수)를 인자 3개로 풀어 넘김
        if use_snv:
            spec, sd = snv(spec), None
        if inv:                               # B-108 강도 반전 (필터, SNV 다음 맨 마지막). ROI 표준편차는 폭이라 그대로
            spec = invert_spectrum(spec)
        return spec, sd

    def _refresh_entries(self):
        st = self.view_panel.state()
        pts = [(e["x"], e["y"], e["label"]) for e in self.entries if e["kind"] == "point"]
        cols = [e["color"] for e in self.entries if e["kind"] == "point"]
        self.canvas.set_points(pts, cols, st["bin"])
        self._update_bg_combo()
        if self.cube is None:
            self.spectrum.set_spectra([])
            return
        traces = []
        for e in self.entries:
            spec, sd = self._entry_spectrum(e, st["bin"], st["snv"], st["filter"], st["spec_invert"])
            label = e["label"] + (f" ({e['x']},{e['y']})" if e["kind"] == "point"
                                  else f" [{e['cls']}]" if e.get("cls") else " (ROI 평균)")
            traces.append({"label": label, "color": e["color"], "y": spec, "std": sd, "width": 2})
        self.spectrum.set_spectra(traces)
        self.spectrum.set_ylabel(self._ylabel(st["snv"]))
        self._update_piece_view()
        self._update_cluster_view()

    # ------------------------------------------------------------------ 마우스 이동
    def _on_hover(self, x: int, y: int):
        if self.cube is None or x < 0:
            self.lbl_cursor.setText("")
            self.spectrum.set_hover(None)
            return
        st = self.view_panel.state()
        data = self.cube.data
        if st["mode"] == 1:
            b = int(np.clip(st["band"], 0, data.shape[2] - 1))   # 시작 밴드로 잘려 밴드 수가 줄었을 수 있음 (B-106)
            txt = f"x {x:4d}  y {y:4d}   밴드 {b}: {data[y, x, b]:.4g}"
        else:
            r, g, b = self.rgb_bands
            txt = f"x {x:4d}  y {y:4d}   R {data[y, x, r]:.4g}  G {data[y, x, g]:.4g}  B {data[y, x, b]:.4g}"
        if self.seg is not None:
            pid = int(self.seg.label_map[y, x])
            if pid:
                q = self.seg.pieces[pid - 1]
                txt += f"   객체 {pid}" + (f" · C{q.cluster}" if q.cluster >= 0 else "") + f" · 점수 {q.score:.2f}"
        self.lbl_cursor.setText(txt)
        spec, _ = binned_spectrum(data, x, y, st["bin"])
        spec = smooth_spectrum(spec, *st["filter"])
        if st["snv"]:
            spec = snv(spec)
        self.spectrum.set_hover(invert_spectrum(spec) if st["spec_invert"] else spec)

    # ------------------------------------------------------------------ SAM3
    def set_sam_path(self, path: str):
        """메인 앱의 'SAM 3 로드'에서 고른 경로를 반영한다 (common 설정을 모든 도구가 공유)."""
        if not self.sam.set_model_path(path):
            self._error("SAM3 작업 중에는 경로를 바꿀 수 없습니다. 끝난 뒤 다시 골라 주세요.")
            return
        self.sam_panel.set_model_state("idle" if self.sam.model_exists else "missing")

    def _sam_load(self):
        if not self.sam.model_exists:
            self._error(f"sam3.pt 파일이 없습니다:\n{self.sam.model_path or '(SAM 3 로드로 고르지 않음)'}")
            return
        self.sam_panel.set_model_state("loading")
        self.sam_panel.set_busy(True)
        self.sam.load_model()

    def _sam_status(self, text: str):
        self.sam_panel.set_status(text)
        self.lbl_sam.setText(text if text.startswith("SAM3") else f"SAM3: {text}")

    def _sam_ready(self, ok: bool):
        self.sam_panel.set_model_state("ready" if ok else "error")
        if not self.sam.busy:
            self.sam_panel.set_busy(False)

    def _sam_failed(self, msg: str):
        self._pending_direct = False
        self.sam_panel.set_busy(False)
        self.sam_panel.set_model_state("error" if "로딩 실패" in msg else ("ready" if self.sam.ready else "idle"))
        self.sam_panel.set_status(msg.splitlines()[0])
        self.lbl_sam.setText("SAM3: 오류")
        self._error(msg)

    def run_detection(self, cluster_after: bool = True):
        if self.cube is None:
            self.statusBar().showMessage("먼저 이미지를 불러오세요", 3000)
            return
        if not self.sam.model_exists:
            self._error(f"sam3.pt 파일이 없습니다:\n{self.sam.model_path or '(SAM 3 로드로 고르지 않음)'}")
            return
        p = self.sam_panel.params()
        if not p["prompts"]:
            self.sam_panel.set_status("프롬프트를 입력하세요 (예: plastic piece).")
            self.sam_panel.prompt.setFocus()
            return
        self._pending_cluster = cluster_after
        self.sam_panel.set_busy(True)
        if not self.sam.ready:
            self.sam_panel.set_model_state("loading")
        self.sam_panel.set_status("SAM3 실행 중…")
        ok = self.sam.segment(rgb=self._current_rgb(), key=self._last_rgb_key, prompts=p["prompts"], conf=p["conf"],
                              nms_iou=p["nms_iou"], min_area=p["min_area"], overlap_iou=p["overlap_iou"],
                              small_first=p["small_first"])
        if not ok:
            self.sam_panel.set_busy(False)

    def _on_direct_toggled(self, on: bool):
        self.canvas.set_box_tool(on)
        self.statusBar().showMessage("점·박스 모드: 클릭 = 점, 드래그 = 박스로 물체 하나를 객체로 추가 (B로 끄기)" if on
                                     else "점·박스 모드 끔", 5000)

    def run_direct(self, points=None, box=None):
        """점 또는 박스로 지정한 물체 하나를 SAM3로 잘라 기존 객체 목록에 추가한다."""
        if self.cube is None:
            return
        if not self.sam.model_exists:
            self._error(f"sam3.pt 파일이 없습니다:\n{self.sam.model_path or '(SAM 3 로드로 고르지 않음)'}")
            return
        self._pending_direct = True
        self.sam_panel.set_busy(True)
        if not self.sam.ready:
            self.sam_panel.set_model_state("loading")
        self.sam_panel.set_status("지정한 물체 분할 중…")
        # 직접 고른 물체라 최소 면적 필터는 끈다 (min_area=1)
        ok = self.sam.segment(rgb=self._current_rgb(), key=self._last_rgb_key, prompts=["직접 지정"],
                              points=points, box=box, min_area=1)
        if not ok:
            self._pending_direct = False
            self.sam_panel.set_busy(False)

    def _add_direct_piece(self, res: SegmentationResult):
        if not res.pieces:
            self.sam_panel.set_status("지정한 위치에서 물체를 찾지 못했습니다. 박스로 다시 지정해 보세요.")
            return
        new = res.pieces[0]
        if self.seg is None:
            self.seg = SegmentationResult(pieces=[], label_map=np.zeros(new.mask.shape, np.int32), prompts=[])
        seg = self.seg
        if new.prompt not in seg.prompts:
            seg.prompts.append(new.prompt)
        new.prompt_idx = seg.prompts.index(new.prompt)
        # 새로 지정한 물체가 우선: 겹치는 픽셀은 기존 객체에서 빼고,
        # 원래 크기의 10% 미만만 남은 객체(같은 물체를 다시 지정했을 때 생기는 테두리 조각)는 없앤다
        pieces = []
        for q in seg.pieces:
            before = q.area
            q.mask &= ~new.mask
            q.recompute()
            if q.area >= max(1, 0.1 * before):
                pieces.append(q)
        pieces.append(new)
        label_map = np.zeros_like(seg.label_map)
        for i, q in enumerate(pieces, 1):
            q.id = i
            q.cluster = -1
            label_map[q.mask] = i
        seg.pieces, seg.label_map = pieces, label_map
        had_clus = self.clus is not None
        self.clus = None
        self.cluster_view.clear()
        self.plots.show_cluster(False)
        self.selected_piece = new.id
        self.sam_panel.set_has_result(True)
        self._compute_piece_spectra()
        self.plots.show_pieces(True, switch_to=True)
        self._render_overlay()
        self.sam_panel.set_status(f"객체 {new.id} 추가 ({new.area} px) · 전체 {len(pieces)}개"
                                  + (" · 객체가 바뀌어 클러스터링을 다시 해야 합니다" if had_clus else ""))

    def _sam_finished(self, res: SegmentationResult):
        self.sam_panel.set_busy(False)
        self.sam_panel.set_model_state("ready")
        if self._pending_direct:
            self._pending_direct = False
            self._add_direct_piece(res)
            return
        self.seg = res
        self.clus = None
        self.selected_piece = 0
        for q in res.pieces:
            q.cluster = -1
        self.sam_panel.set_has_result(bool(res.pieces))
        self.cluster_view.clear()
        self.plots.show_cluster(False)
        if not res.pieces:
            self.sam_panel.set_status("객체를 찾지 못했습니다. 신뢰도를 낮추거나 프롬프트를 바꿔 보세요.")
        else:
            # 프롬프트(대상)별 개수. 예: plastic piece 8 · bottle cap 4
            per = " · ".join(f"{name} {sum(q.prompt_idx == i for q in res.pieces)}" for i, name in enumerate(res.prompts))
            self.sam_panel.set_status(f"객체 {len(res.pieces)}개 (원시 {res.raw_count}개) · {res.elapsed:.2f}s\n{per}\n"
                                      f"객체를 클릭해 스펙트럼 확인 → 필요하면 [클러스터링]")
        self._compute_piece_spectra()
        self.plots.show_pieces(bool(res.pieces), switch_to=True)
        self._render_overlay()
        if self._pending_cluster and res.pieces:
            self.run_clustering()
        self._pending_cluster = False

    def run_clustering(self):
        if self.cube is None or self.seg is None or not self.seg.pieces:
            return
        p = self.sam_panel.params()
        rois = None
        if p["mode"] == 2:
            rois = self._ask_roi_classes()
            if rois is None:
                return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.BusyCursor)
        try:
            if p["mode"] == 2:
                self.clus = classify_pixels_by_roi(self.cube.data, self.seg.pieces, self.seg.label_map,
                                                   [(r, n) for r, n, _ in rois], p["snv"], p["bg_norm"])
                # 클래스 색은 분류 팔레트에서. ROI 사각형과 스펙트럼 선도 그 클래스 색으로 맞춰
                # 같은 클래스의 ROI끼리 한눈에 묶여 보이게 한다
                names = self.clus.extra["names"]
                cols = [theme.CLUSTER_COLORS[i % len(theme.CLUSTER_COLORS)] for i in range(len(names))]
                self.clus.extra["colors"] = cols
                for e in self.entries:
                    if e["kind"] == "roi" and e.get("cls") in names:
                        e["color"] = cols[names.index(e["cls"])]
                        self.canvas.set_roi_color(e["roi_idx"], e["color"])
                self._refresh_entries()
            elif p["mode"] == 1:
                self.clus = cluster_pixels(self.cube.data, self.seg.pieces, self.seg.label_map, p["k"], p["snv"], p["bg_norm"])
            else:
                self.clus = cluster_pieces(self.cube.data, self.seg.pieces, self.seg.label_map, p["k"], p["method"],
                                           p["snv"], p["bg_norm"], p["stat"])
        except Exception as e:  # noqa: BLE001
            self._error(f"분류 실패:\n{e}" + ("" if isinstance(e, ValueError) else f"\n{traceback.format_exc()}"))
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._show_cluster_result(switch=True)

    def _ask_roi_classes(self):
        """ROI 분류용: ROI마다 클래스 이름을 받는다. [(rect, 이름, 색), ...] 또는 취소 시 None."""
        rois = [e for e in self.entries if e["kind"] == "roi"]
        if len(rois) < 2:
            self.sam_panel.set_status("ROI 분류: 왼쪽 [+ ROI]로 클래스 예시 사각형을 2개 이상 그리세요 "
                                      "(나누고 싶은 영역마다 하나씩).")
            return None
        dlg = RoiClassDialog(self, rois)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        for e, name in zip(rois, dlg.names()):
            e["cls"] = name
        return [(e["rect"], e["cls"], e["color"]) for e in rois]

    def _class_colors(self) -> list[str]:
        cols = self.clus.extra.get("colors") if self.clus is not None else None
        return list(cols) if cols else theme.CLUSTER_COLORS

    def _class_name(self, c: int) -> str:
        names = self.clus.extra.get("names") if self.clus is not None else None
        return names[c] if names and 0 <= c < len(names) else f"C{c}"

    def _show_cluster_result(self, switch: bool = False):
        c = self.clus
        if c is None:
            return
        sil = f" · 실루엣 {c.silhouette:.2f}" if c.silhouette is not None else ""
        if c.extra.get("pixel_level"):
            tot = max(1, int(c.counts_px.sum()))
            sizes = " · ".join(f"{self._class_name(i)}: {100 * int(n) / tot:.1f}%" for i, n in enumerate(c.counts_px))
            tip = "픽셀 단위 결과 · 객체 라벨은 안에서 가장 많은 클래스 · 우클릭: 객체 삭제"
        else:
            sizes = " · ".join(f"C{i}: {int(n)}개" for i, n in enumerate(c.counts_pieces))
            tip = "객체 우클릭: 클러스터 변경 / 삭제"
        self.sam_panel.set_status(f"객체 {len(self.seg.pieces)}개 → K={c.k} ({c.method}){sil}\n{sizes}\n{tip}")
        self._update_cluster_view()
        self.plots.show_cluster(True, switch_to=switch)
        self.sam_panel.overlay_kind.setCurrent(2)
        self._render_overlay()
        self._update_piece_view()   # 색칠 기준이 클러스터별로 바뀌었으니 그래프 색도 다시

    def _piece_color(self, q) -> tuple[str, str]:
        """오버레이 색칠 기준(객체별 / 프롬프트별 / 클러스터별)에 따른 (색, 라벨 글자).
        객체 스펙트럼 그래프도 같은 색을 써서 이미지와 그래프를 맞춰 볼 수 있게 한다."""
        kind = self.sam_panel.overlay_state()["kind"]
        if kind == 2 and self.clus is not None:
            cols = self._class_colors()
            return cols[q.cluster % len(cols)], f"{q.id}:{self._class_name(q.cluster)}"
        if kind == 1:
            return theme.CLUSTER_COLORS[q.prompt_idx % len(theme.CLUSTER_COLORS)], f"{q.id}:{q.prompt}"
        cols = theme.POINT_COLORS[1:] + theme.CLUSTER_COLORS
        return cols[(q.id - 1) % len(cols)], f"{q.id}"

    def _compute_piece_spectra(self):
        """탐지 직후 객체별 대표 스펙트럼(원 세기 / SNV)을 한 번 계산해 둔다."""
        if self.seg is None or not self.seg.pieces:
            self._piece_disp = None
            self.piece_view.clear()
            return
        # k=0 이면 클러스터 통계는 건너뛰고 객체별 스펙트럼만 계산된다
        d = display_stats(self.cube.data, self.seg.pieces, self.seg.label_map, 0, self.sam_panel.params()["stat"])
        self._piece_disp = {key: v[0] for key, v in d.items()}
        self._update_piece_view()

    def _update_piece_view(self):
        """객체 스펙트럼 그래프를 포인트 그래프와 같은 공간(세기 / SNV)으로 그린다."""
        if self.seg is None or not self._piece_disp:
            return
        st = self.view_panel.state()
        use_snv = st["snv"]
        feats = self._piece_disp["snv" if use_snv else "raw"]
        if st["spec_invert"]:                 # B-108: 객체마다 따로 반전 (저장된 값은 그대로)
            feats = invert_spectrum(feats)
        self.piece_view.set_pieces(feats,
                                   [self._piece_color(q)[0] for q in self.seg.pieces],
                                   [q.prompt for q in self.seg.pieces],
                                   self._ylabel(use_snv), self.selected_piece or None)

    def _update_cluster_view(self):
        """클러스터 그래프를 포인트 그래프와 같은 공간(세기 / SNV)으로 그린다."""
        if self.clus is None:
            return
        st = self.view_panel.state()
        use_snv = st["snv"]
        self.cluster_view.set_result(self.clus, self._class_colors(), self._ylabel(use_snv),
                                     self.selected_piece or None, space="snv" if use_snv else "raw",
                                     invert=st["spec_invert"])

    def select_piece(self, pid: int):
        if self.seg is None:
            return
        self.selected_piece = 0 if pid == self.selected_piece else int(pid)
        self._update_piece_view()
        if self.clus is not None:
            self._update_cluster_view()
        self._render_overlay()
        if self.selected_piece:
            q = self.seg.pieces[self.selected_piece - 1]
            self.statusBar().showMessage(
                f"객체 {q.id}: 점수 {q.score:.2f}, {q.area} px, 중심 ({q.centroid[0]:.0f}, {q.centroid[1]:.0f})"
                + (f", 클러스터 C{q.cluster}" if q.cluster >= 0 else ""), 5000)

    def clear_segmentation(self, silent: bool = False):
        self.seg = None
        self.clus = None
        self.selected_piece = 0
        self.sam_panel.set_has_result(False)
        if not silent:
            self.sam_panel.set_status("")
        self._piece_disp = None
        self.piece_view.clear()
        self.plots.show_pieces(False)
        self.cluster_view.clear()
        self.plots.show_cluster(False)
        self._render_overlay()

    # ------------------------------------------------------------------ 객체 우클릭 메뉴
    def _piece_menu(self, pid: int, gpos):
        if self.seg is None or not (1 <= pid <= len(self.seg.pieces)):
            return
        q = self.seg.pieces[pid - 1]
        if self.selected_piece != pid:
            self.select_piece(pid)
        m = QtWidgets.QMenu(self)
        m.addAction(f"객체 {pid}  ·  {q.area} px  ·  점수 {q.score:.2f}").setEnabled(False)
        m.addSeparator()
        if self.clus is not None and not self.clus.extra.get("pixel_level"):
            for c in range(self.clus.k):
                a = m.addAction(f"클러스터 C{c}로 이동" + ("  ✓" if q.cluster == c else ""), lambda c=c: self.set_piece_cluster(pid, c))
                a.setEnabled(q.cluster != c)
            m.addAction(f"새 클러스터 C{self.clus.k}로", lambda: self.set_piece_cluster(pid, self.clus.k))
            m.addSeparator()
        m.addAction("객체 삭제", lambda: self.delete_piece(pid))
        m.exec(gpos if isinstance(gpos, QtCore.QPoint) else QtGui.QCursor.pos())

    def set_piece_cluster(self, pid: int, c: int):
        if self.seg is None or self.clus is None:
            return
        self.seg.pieces[pid - 1].cluster = int(c)
        self.clus = relabel(self.cube.data, self.clus, self.seg.pieces, self.seg.label_map)
        self._show_cluster_result()

    def delete_piece(self, pid: int):
        if self.seg is None:
            return
        seg = self.seg
        keep = [i for i, q in enumerate(seg.pieces) if q.id != pid]
        pieces = [seg.pieces[i] for i in keep]
        label_map = np.zeros_like(seg.label_map)
        for i, q in enumerate(pieces, 1):
            q.id = i
            label_map[q.mask] = i
        seg.pieces, seg.label_map = pieces, label_map
        self.selected_piece = 0
        self._compute_piece_spectra()
        self.plots.show_pieces(bool(pieces))
        if self.clus is not None and pieces and self.clus.extra.get("pixel_level"):
            self.clus = restrict_pixel_result(self.cube.data, self.clus, pieces, label_map)
            self._show_cluster_result()
        elif self.clus is not None and pieces:
            feats = self.clus.features
            self.clus.features = feats[keep] if feats.shape[0] == len(keep) + 1 else piece_features(
                self.cube.data, pieces, label_map, self.clus.normalised, self.clus.bg_norm)[0]
            self.clus = relabel(self.cube.data, self.clus, pieces, label_map)
            self._show_cluster_result()
        else:
            self.clus = None
            self.cluster_view.clear()
            self.plots.show_cluster(False)
            self.sam_panel.set_status(f"객체 {len(pieces)}개")
            self._render_overlay()
        self.sam_panel.set_has_result(bool(pieces))

    # ------------------------------------------------------------------ 배경 빼기 / AsLS / 미분 처리, 큐브 저장 (B-097~B-106)
    def _band_settings(self) -> dict:
        """시작 밴드와 '잘린 큐브 저장'은 모든 처리가 같이 쓴다 (설정 proc/*, B-106)"""
        st = self.settings
        return {"band_start": int(st.value("proc/band_start", 100)),
                "save_cut": st.value("proc/save_cut", True, type=bool)}

    def _store_settings(self, prefix: str, vals: dict):
        for k, v in vals.items():
            group = "proc" if k in ("band_start", "save_cut") else prefix   # 시작 밴드 값은 공통 그룹
            self.settings.setValue(f"{group}/{k}", v)

    def _asls_settings(self) -> dict:
        st = self.settings
        return {"lam_exp": float(st.value("asls/lam_exp", 5.0)), "p_exp": float(st.value("asls/p_exp", 3.0))}

    def _deriv_settings(self) -> dict:
        st = self.settings
        return {"order": int(st.value("deriv/order", 1)), "window": int(st.value("deriv/window", 11)),
                "poly": int(st.value("deriv/poly", 3))}

    def run_asls(self):
        """AsLS 설정 대화상자. '처리'를 누르면 설정을 저장하고 AsLS를 켠 상태로 원본에서 다시 계산 (B-103)"""
        if self.cube is None:
            return
        from .baseline import cuda_available

        vals = {**self._asls_settings(), **self._band_settings()}   # **: dict 합치기
        # 모양은 원본 기준 (지금 화면 큐브는 시작 밴드로 잘려 있을 수 있음)
        dlg = AslsDialog(self, vals, "GPU (CUDA)" if cuda_available() else "CPU", self._orig_data.shape)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        self._store_settings("asls", dlg.values())
        self._set_proc_ui(True, self.cmb_deriv.currentIndex(), self._bg)
        self._apply_proc()

    def run_deriv(self):
        """미분 설정 대화상자. 차수는 도구 모음 선택과 맞춘다 (B-103)"""
        if self.cube is None:
            return
        from .baseline import cuda_available

        vals = {**self._deriv_settings(), **self._band_settings()}
        if self.cmb_deriv.currentIndex() > 0:
            vals["order"] = self.cmb_deriv.currentIndex()
        dlg = DerivDialog(self, vals, "GPU (CUDA)" if cuda_available() else "CPU", self._orig_data.shape)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        vals = dlg.values()
        self._store_settings("deriv", vals)
        self._set_proc_ui(self.chk_asls.isChecked(), vals["order"], self._bg)
        self._apply_proc()

    def _set_proc_ui(self, asls_on: bool, deriv_idx: int, bg: dict | None):
        """도구 모음 처리 선택을 바꾼다. 시그널을 막아 _apply_proc가 중간에 불리지 않게 한다"""
        for w in (self.chk_asls, self.cmb_deriv):
            w.blockSignals(True)
        self.chk_asls.setChecked(asls_on)
        self.cmb_deriv.setCurrentIndex(deriv_idx)
        for w in (self.chk_asls, self.cmb_deriv):
            w.blockSignals(False)
        self._bg = bg
        self._update_bg_combo()

    @staticmethod
    def _bg_text(bg: dict) -> str:
        return f"{bg['label']} ({bg['x']},{bg['y']})" + (f" bin {bg['bin']}" if bg["bin"] > 1 else "")

    def _update_bg_combo(self):
        """배경 선택 목록 (B-105): '배경 빼기 끔', 지금 쓰는 배경, 그 밖의 포인트들"""
        cb = self.cmb_bg
        cb.clear()
        cb.addItem("배경 빼기 끔", None)
        if self._bg is not None:
            cb.addItem("배경 " + self._bg_text(self._bg), "cur")
        b = self.view_panel.state()["bin"]
        for i, e in enumerate(self.entries):
            if e["kind"] != "point":
                continue
            bg = self._bg
            if bg is not None and (bg["label"], bg["x"], bg["y"], bg["bin"]) == (e["label"], e["x"], e["y"], b):
                continue   # 지금 쓰는 배경과 같은 포인트·bin → 중복 표시 안 함
            cb.addItem(f"배경 ← {e['label']} ({e['x']},{e['y']})" + (f" bin {b}" if b > 1 else ""), i)
        cb.setCurrentIndex(1 if self._bg is not None else 0)
        cb.setEnabled(self.cube is not None)

    def _on_bg_chosen(self, idx: int):
        d = self.cmb_bg.itemData(idx)
        if d == "cur":
            return
        if d is None:
            self._bg = None
        else:
            e = self.entries[d]
            b = self.view_panel.state()["bin"]
            spec, _ = binned_spectrum(self._orig_data, e["x"], e["y"], b)   # 처리 전 원본에서 잰다
            self._bg = {"label": e["label"], "x": e["x"], "y": e["y"], "bin": b, "spec": spec.astype(np.float32)}
        self._update_bg_combo()
        self._apply_proc()

    def _apply_proc(self, *_):   # *_: 시그널이 넘기는 값은 쓰지 않고 버린다
        """배경 선택, AsLS 체크, 미분 선택대로 원본에서 다시 계산해 보여준다 (B-103, B-105, B-106).
        켜진 것만 배경 빼기 → AsLS → 미분 순서. 처리가 하나라도 켜지면 시작 밴드 앞은 잘라내고 남은 밴드만 계산."""
        if self.cube is None:
            self._set_proc_ui(False, 0, None)
            return
        if self._proc_busy:   # 계산 중에 선택이 바뀌면 끝난 뒤 한 번 더 맞춘다
            self._proc_again = True
            return
        from .derivative import check_params

        n_all = self._orig_data.shape[2]
        b0 = self._band_settings()["band_start"]
        left = n_all - b0   # 잘라낸 뒤 남는 밴드 수
        asls_on, order = self.chk_asls.isChecked(), self.cmb_deriv.currentIndex()
        bg = self._bg
        if (bg is not None or asls_on or order) and (left <= 0 or (asls_on and left <= 3)):
            self._set_proc_ui(*self._proc_ui)
            self._error(f"시작 밴드({b0})가 밴드 수({n_all}) 이상입니다. 설정에서 시작 밴드를 줄이세요." if left <= 0
                        else f"시작 밴드({b0}) 뒤에 남는 밴드가 {left}개라 AsLS를 할 수 없습니다 (4개 이상 필요).")
            return
        steps = []   # [(kind, 설정 dict, 처리 내역 글자, 짧은 이름)]
        if bg is not None:   # 설정 dict는 비교용(위치, bin, 방식)만. 실제 스펙트럼은 작업에 따로 넘긴다
            v = {k: bg[k] for k in ("label", "x", "y", "bin")}
            v["scale"] = self.proc_opts["bg_scale"].isChecked()
            v["median"] = v["scale"] and self.proc_opts["bg_median"].isChecked()   # 중앙값은 배율 맞춤일 때만 의미 있음
            how = ("배율 맞춤" + (", k 3×3 중앙값" if v["median"] else "")) if v["scale"] else "단일"
            steps.append(("bg", v, f"배경 빼기({how}) " + self._bg_text(bg), "BG"))
        if asls_on:
            v = self._asls_settings()
            steps.append(("asls", v, f"AsLS λ=1e{v['lam_exp']:g} p=1e-{v['p_exp']:g} n=5", "AsLS"))
        if order:
            v = {**self._deriv_settings(), "order": order}
            err = check_params(left, order, v["window"], v["poly"])   # 잘린 밴드 수 기준
            if err:   # 저장된 윈도우/다항 차수가 이 큐브(또는 차수)에 맞지 않으면 설정 창으로
                self._set_proc_ui(*self._proc_ui)
                self.statusBar().showMessage(f"미분 설정을 고치세요: {err}", 6000)
                self.run_deriv()
                return
            steps.append(("deriv", v, f"SG {order}차 미분 w={v['window']} p={v['poly']}", f"D{order}"))
        clip = self.proc_opts["clip_neg"].isChecked()
        if not steps:
            b0 = 0   # 모두 끔 → 원본 (자르지 않음)
        # 같은 설정이면 다시 계산 안 함
        key = (tuple((s[0], tuple(sorted(s[1].items()))) for s in steps), (b0, clip) if steps else None)
        if key == self._proc_key:
            return
        self._pending_proc = (key, steps, b0, clip, (asls_on, order, bg))
        if not steps:
            self._on_proc_done(None, "")   # 모두 끔 → 계산 없이 원본으로
            return
        name = " → ".join(s[3] for s in steps)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.BusyCursor)
        self.setEnabled(False)
        self.statusBar().showMessage(f"{name} 처리 중…")
        self._proc_busy = True
        params = [(s[0], {**s[1], "spec": bg["spec"][b0:]} if s[0] == "bg" else s[1]) for s in steps]
        task = _ProcTask(params, self._orig_data[:, :, b0:], clip)   # 원본의 시작 밴드부터 끝까지만 처리
        task.signals.progress.connect(lambda d, n: self.statusBar().showMessage(f"{name} 처리 중… {d} / {n} 픽셀"))
        task.signals.done.connect(self._on_proc_done)
        task.signals.failed.connect(self._on_proc_failed)
        self._proc_task = task
        self.proc_pool.start(task)

    def _on_proc_failed(self, msg: str):
        QtWidgets.QApplication.restoreOverrideCursor()
        self.setEnabled(True)
        self._proc_busy = self._proc_again = False
        self.statusBar().clearMessage()
        self._set_proc_ui(*self._proc_ui)   # 화면에 남아 있는 결과와 선택을 맞춘다
        self._error(f"처리 실패:\n{msg}")

    def _on_proc_done(self, out: np.ndarray | None, device: str):
        """out: 시작 밴드부터 처리한 결과 (H, W, B − 시작 밴드). 모두 끔이면 None → 원본"""
        QtWidgets.QApplication.restoreOverrideCursor()
        self.setEnabled(True)
        key, steps, b0, clip, ui = self._pending_proc
        meta = self.cube.meta
        H, W = self.cube.shape[:2]
        was_processed = bool(self._proc_key[0])
        old_b0 = meta.get("band_start", 0)
        data = self._orig_data if out is None else out
        self.cube.data = data
        # 파장도 같이 자른다 (has_wavelengths 는 길이가 밴드 수와 같을 때만 참)
        self.cube.wavelengths = self._orig_wl if self._orig_wl is None else self._orig_wl[b0:]
        meta["processing"] = [s[2] for s in steps] + (["음수를 0으로"] if steps and clip else [])   # 지금 켜진 처리만
        meta["proc_short"] = [s[3] for s in steps]   # 저장 파일 이름 꼬리용
        if b0:
            meta["band_start"] = b0   # 저장할 때 앞 밴드를 붙일지 정하고, 스펙트럼 X축도 이만큼 잘라 그린다
        else:
            meta.pop("band_start", None)
        meta.pop("crop", None)
        self._proc_key, self._proc_ui = key, ui
        self._pca_cache = None
        self._last_rgb_key = None
        self.cache.reset(id(data))
        if b0 != old_b0:   # 밴드 수가 바뀜 → 밴드 선택 범위, R/G/B 번호(같은 원본 밴드를 가리키게 옮김), X축
            n = data.shape[2]
            self.view_panel.set_n_bands(n)
            self.rgb_bands = [int(np.clip(b + old_b0 - b0, 0, n - 1)) for b in self.rgb_bands]
            self.view_panel.set_bands(self.rgb_bands)
            self._apply_axis()
            self.lbl_shape.setText(f"{W} × {H} px · {n} 밴드" + (f" (원본 {b0}번부터)" if b0 else "")
                                   + f" · {data.nbytes / 1e6:.0f} MB")
        self._update_file_label()
        # 처리는 모든 픽셀에 하므로, 전이나 지금 처리가 켜져 있었으면 큐브 전체 값이 바뀐 것
        stale = (was_processed or bool(steps)) and self._drop_stale_clusters((0, H, 0, W))
        self._render_base()
        self._refresh_entries()
        if self.seg is not None:
            self._compute_piece_spectra()
        msg = (" → ".join(s[2] for s in steps) + f" 적용 ({device})") if steps else "처리 끔 — 원본 큐브"
        self.statusBar().showMessage(msg + (" · 이전 분류 결과를 지웠습니다. [분류]를 다시 누르세요" if stale else ""), 10000)
        self._proc_busy = False
        if self._proc_again:
            self._proc_again = False
            self._apply_proc()

    def _band_text(self, b0: int) -> str:
        return f"밴드 {b0}~{self._orig_data.shape[2] - 1} (앞 {b0}개 잘림)"

    def _update_file_label(self):
        """도구 모음 오른쪽 파일 이름 칸. 짧게 보여주고 전체(경로, 처리 내역)는 툴팁으로 (B-102, B-103)"""
        cube = self.cube
        fm = self.file_label.fontMetrics()
        name = fm.elidedText(cube.name, QtCore.Qt.ElideMiddle, 220)   # 너무 긴 이름은 가운데를 …로 줄임
        shorts = cube.meta.get("proc_short", [])
        tip = cube.path
        if shorts:
            s = " → ".join(shorts)   # 켜진 처리만이라 많아야 3단계 (BG → AsLS → D1)
            if "band_start" in cube.meta:
                s += f" {cube.meta['band_start']}~"
            name += f"  ({s})"
            tip += "\n적용 중인 처리 (원본에서 차례로):\n" + "\n".join(
                f"{i}. {t}" for i, t in enumerate(cube.meta["processing"], 1))
            tip += "\n범위: " + (self._band_text(cube.meta["band_start"]) if "band_start" in cube.meta else "전체 밴드")
        self.file_label.setText(name)
        self.file_label.setToolTip(tip)

    def _drop_stale_clusters(self, box: tuple) -> bool:
        """처리로 바뀐 픽셀이 분류(클러스터링/ROI)에 쓰인 값이면 그 결과를 지운다 (B-101).
        분류에 쓰인 값: 객체 픽셀, 배경 보정을 켰으면 배경 픽셀, ROI 분류면 ROI 사각형도 → 이 경우는 늘 낡음.
        지웠으면 True."""
        if self.clus is None or self.seg is None:
            return False
        y0, y1, x0, x1 = box
        if not (self.clus.bg_norm or "names" in self.clus.extra or self.seg.label_map[y0:y1, x0:x1].any()):
            return False   # 처리 범위가 분류에 쓰인 픽셀과 겹치지 않음 → 결과 그대로 유효
        self.clus = None
        for q in self.seg.pieces:
            q.cluster = -1
        self.cluster_view.clear()
        self.plots.show_cluster(False)
        self.sam_panel.set_status(f"객체 {len(self.seg.pieces)}개 · 큐브가 처리되어 이전 분류 결과를 지웠습니다\n"
                                  "새 값으로 다시 나누려면 [분류]")
        self._render_overlay()   # '분류별' 색칠이었으면 '객체별'로 돌아간다
        return True

    def save_cube(self):
        if self.cube is None:
            return
        suffix = "".join("_" + t for t in self.cube.meta.get("proc_short", []))   # 예: _AsLS_D1
        if self.view_panel.state()["snv"]:
            suffix += "_SNV"   # SNV 버튼이 켜져 있으면 저장 큐브에도 반영
        path = self._save_dialog("큐브 저장", f"{self.cube.stem}{suffix}.mat", "MAT (*.mat);;NumPy (*.npy)")
        if path:
            self._write_cube(path)

    def _write_cube(self, path: str):
        data, wl = self.cube.data, self.cube.wavelengths
        b0 = self.cube.meta.get("band_start", 0)
        whole = bool(b0) and not self.settings.value("proc/save_cut", True, type=bool)
        if whole:   # '잘린 큐브 저장'을 껐으면 잘라낸 앞 밴드를 원본 값으로 다시 붙인다 (B-106)
            data = np.concatenate([self._orig_data[:, :, :b0], data], axis=2)
            wl = self._orig_wl
        use_snv = bool(self.view_panel.state()["snv"])
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.BusyCursor)
        try:
            if use_snv:
                data = snv(data)   # 픽셀별 SNV (밴드 축) — 화면과 같은 값으로 저장
            if path.lower().endswith(".npy"):
                np.save(path, data)
            else:
                import scipy.io as sio

                # load_cube가 다시 읽는 이름: 'image'(H, W, B), 'wavelength'
                d = {"image": data}
                if wl is not None and len(wl) == data.shape[2]:
                    d["wavelength"] = np.asarray(wl, np.float32)
                if self.cube.meta.get("processing") or use_snv:
                    d["processing"] = " → ".join(self.cube.meta.get("processing", []) + (["SNV"] if use_snv else [])) + (
                        ", " + self._band_text(b0) + (" — 앞 밴드는 원본 값으로 붙임" if whole else "") if b0 else "")
                sio.savemat(path, d)
            self.statusBar().showMessage(f"큐브 저장됨 → {path}", 4000)
        except Exception as e:  # noqa: BLE001
            self._error(f"큐브 저장 실패:\n{e}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    # ------------------------------------------------------------------ 내보내기
    def _save_dialog(self, title: str, default_name: str, filt: str) -> str:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, os.path.join(self._last_dir(), default_name), filt)
        if path:
            self.settings.setValue("last_dir", os.path.dirname(path))
        return path

    def export_spectra(self):
        if self.cube is None or not self.entries:
            self.statusBar().showMessage("내보낼 것이 없습니다. 포인트나 ROI를 먼저 추가하세요.", 3000)
            return
        st = self.view_panel.state()
        name = f"{self.cube.stem}_spectra{'_SNV' if st['snv'] else ''}{'_inv' if st['spec_invert'] else ''}.csv"
        path = self._save_dialog("스펙트럼 저장", name, "CSV (*.csv);;Text (*.txt)")
        if not path:
            return
        x, xlabel = self._axis()
        cols, header = [x], [xlabel]
        for e in self.entries:
            spec, sd = self._entry_spectrum(e, st["bin"], st["snv"], st["filter"], st["spec_invert"])
            cols.append(spec)
            header.append(e["label"] + ("_mean" if e["kind"] == "roi" else ""))
            if sd is not None:
                cols.append(sd)
                header.append(e["label"] + "_std")
        delim = "," if path.lower().endswith(".csv") else "\t"
        np.savetxt(path, np.column_stack(cols), fmt="%.6f", delimiter=delim, header=delim.join(header), comments="", encoding="utf-8")
        self.statusBar().showMessage(f"스펙트럼 저장됨 → {path}", 4000)

    def export_false_color(self):
        if self.cube is None:
            return
        r, g, b = self.rgb_bands
        path = self._save_dialog("False color 이미지 저장", f"{self.cube.stem}_falsecolor_R{r}_G{g}_B{b}.png", "PNG (*.png);;TIFF (*.tif)")
        if path:
            from PIL import Image

            Image.fromarray(self._current_rgb()).save(path)
            self.statusBar().showMessage(f"저장됨 → {path}", 4000)

    def export_screenshot(self):
        if self.cube is None:
            return
        path = self._save_dialog("화면 캡처 저장", f"{self.cube.stem}_view.png", "PNG (*.png)")
        if path:
            self.canvas.grab_image().save(path)
            self.statusBar().showMessage(f"저장됨 → {path}", 4000)

    def export_sam(self, key: str):
        if self.cube is None or self.seg is None:
            return
        stem = self.cube.stem
        if key == "all":
            d = QtWidgets.QFileDialog.getExistingDirectory(self, "전부 저장할 폴더 선택", self._last_dir())
            if not d:
                return
            for k in ("pieces_csv", "cluster_means_csv", "piece_spectra_csv", "label_map_npy", "cluster_map_npy", "overlay_png"):
                try:
                    self._export_one(k, os.path.join(d, self._default_name(k, stem)))
                except Exception as e:  # noqa: BLE001
                    self.statusBar().showMessage(f"{k} 실패: {e}", 4000)
            self.statusBar().showMessage(f"{d} 에 저장됨", 5000)
            return
        ext = self._default_name(key, stem).rsplit(".", 1)[1]
        filt = {"npy": "NumPy (*.npy)", "csv": "CSV (*.csv)", "png": "PNG (*.png)"}[ext]
        path = self._save_dialog("내보내기", self._default_name(key, stem), filt)
        if not path:
            return
        try:
            self._export_one(key, path)
            self.statusBar().showMessage(f"저장됨 → {path}", 4000)
        except Exception as e:  # noqa: BLE001
            self._error(f"내보내기 실패:\n{e}")

    @staticmethod
    def _default_name(key: str, stem: str) -> str:
        return {
            "pieces_csv": f"{stem}_objects.csv",
            "cluster_means_csv": f"{stem}_cluster_spectra.csv",
            "piece_spectra_csv": f"{stem}_object_spectra.csv",
            "label_map_npy": f"{stem}_labels.npy",
            "cluster_map_npy": f"{stem}_clusters.npy",
            "overlay_png": f"{stem}_overlay.png",
        }[key]

    def _export_one(self, key: str, path: str):
        seg, clus = self.seg, self.clus
        x, xlabel = self._axis()
        if key == "pieces_csv":
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "prompt", "cluster", "score", "area_px", "cx", "cy", "x0", "y0", "x1", "y1"])
                for q in seg.pieces:
                    w.writerow([q.id, q.prompt, q.cluster if q.cluster >= 0 else "", f"{q.score:.4f}", q.area,
                                f"{q.centroid[0]:.1f}", f"{q.centroid[1]:.1f}", *q.bbox])
        elif key == "cluster_means_csv":
            if clus is None:
                raise ValueError("클러스터링 결과가 아직 없습니다")
            cols, header = [x], [xlabel]
            _, m_raw, s_raw = clus.display.get("raw", (None, clus.means, clus.stds))
            for c in range(clus.k):
                cols += [m_raw[c], s_raw[c], clus.means[c]]
                n = self._class_name(c)
                header += [f"{n}_mean", f"{n}_std", f"{n}_mean_norm"]
            np.savetxt(path, np.column_stack(cols), fmt="%.6f", delimiter=",", header=",".join(header), comments="", encoding="utf-8")
        elif key == "piece_spectra_csv":
            f_raw = clus.display.get("raw", (None,))[0] if clus is not None else None
            if f_raw is not None and f_raw.shape[0] == len(seg.pieces):
                feats, hdr = f_raw, [f"obj{q.id}_C{q.cluster}" for q in seg.pieces]
            else:
                feats = np.vstack([np.median(self.cube.data[q.mask], axis=0) for q in seg.pieces])
                hdr = [f"obj{q.id}" for q in seg.pieces]
            np.savetxt(path, np.column_stack([x, feats.T]), fmt="%.6f", delimiter=",", header=",".join([xlabel] + hdr), comments="", encoding="utf-8")
        elif key == "label_map_npy":
            np.save(path, seg.label_map)
        elif key == "cluster_map_npy":
            if clus is None:
                raise ValueError("클러스터링 결과가 아직 없습니다")
            np.save(path, clus.cluster_map)
        elif key == "overlay_png":
            self.canvas.grab_image().save(path)
        else:
            raise ValueError(key)

    def _error(self, msg: str):
        QtWidgets.QMessageBox.critical(self, "HSI Viewer", msg)


# =============================================================================
def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="HSI Viewer")
    parser.add_argument("file", nargs="?")
    parser.add_argument("--screenshot")
    parser.add_argument("--screenshot-delay", type=float, default=2.0)
    args = parser.parse_args(argv)

    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP)
    app.setOrganizationName(ORG)
    theme.apply_theme(app)
    win = MainWindow()
    win.show()
    if args.file:
        QtCore.QTimer.singleShot(50, lambda: win.open_file(args.file))
    if args.screenshot:
        def _shot():
            win.grab().save(args.screenshot)
            app.quit()
        QtCore.QTimer.singleShot(int(args.screenshot_delay * 1000), _shot)
    return app.exec()
