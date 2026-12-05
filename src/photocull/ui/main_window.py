"""Main window: folder, thumbnail grid, larger view and star rating."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import (
    QAbstractListModel,
    QBuffer,
    QByteArray,
    QModelIndex,
    QObject,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QImage,
    QImageIOHandler,
    QImageReader,
    QKeySequence,
    QPainter,
    QPixmap,
    QTransform,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListView,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from photocull.core.frames import Frame, scan_folder
from photocull.imaging.preview import PreviewError, raw_preview
from photocull.metadata.ratings import RatingInfo, read_rating, write_rating
from photocull.ui import theme

THUMB_SIZE = 192
VIEW_SIZE = 2048


def stars_text(rating: int) -> str:
    if rating < 0:
        return "rejected"
    return "★" * rating + "☆" * (5 - rating)


def load_image(frame: Frame, max_size: int) -> QImage:
    """Decode a frame for display, no larger than max_size on its long side.

    Uses the JPEG when the frame has one, otherwise the RAW's embedded preview.
    """
    rotation = 0
    if frame.jpeg is not None:
        reader = QImageReader(str(frame.jpeg))
    else:
        preview = raw_preview(frame.raw)
        rotation = preview.rotation
        buffer = QBuffer()
        buffer.setData(QByteArray(preview.jpeg))
        buffer.open(QBuffer.OpenModeFlag.ReadOnly)
        reader = QImageReader(buffer, b"jpeg")
    reader.setAutoTransform(True)
    if reader.transformation() != QImageIOHandler.Transformation.TransformationNone:
        # The embedded JPEG carries its own EXIF orientation (Nikon Z does this) and
        # auto-transform already turns it upright; turning it again would double it.
        rotation = 0
    size = reader.size()
    if size.isValid() and max(size.width(), size.height()) > max_size:
        reader.setScaledSize(size.scaled(max_size, max_size, Qt.AspectRatioMode.KeepAspectRatio))
    image = reader.read()
    if image.isNull():
        raise PreviewError(reader.errorString())
    if rotation:
        image = image.transformed(QTransform().rotate(rotation))
    return image


class _Signals(QObject):
    image_ready = Signal(int, int, QImage)  # generation, row, image
    image_failed = Signal(int, int, str)
    ratings_ready = Signal(int, list)  # generation, [(row, RatingInfo)]


class _ImageJob(QRunnable):
    def __init__(self, signals, generation, row, frame, max_size):
        super().__init__()
        self.args = (signals, generation, row, frame, max_size)

    def run(self):
        signals, generation, row, frame, max_size = self.args
        try:
            signals.image_ready.emit(generation, row, load_image(frame, max_size))
        except Exception as exc:  # shown in the UI; one bad file must not stop the rest
            signals.image_failed.emit(generation, row, str(exc))


class _RatingsJob(QRunnable):
    def __init__(self, signals, generation, frames):
        super().__init__()
        self.args = (signals, generation, frames)

    def run(self):
        signals, generation, frames = self.args
        batch = []
        for row, frame in enumerate(frames):
            batch.append((row, read_rating(frame)))
            if len(batch) >= 50:
                signals.ratings_ready.emit(generation, batch)
                batch = []
        signals.ratings_ready.emit(generation, batch)


class FrameModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.frames: list[Frame] = []
        self.ratings: dict[int, RatingInfo] = {}
        self.thumbs: dict[int, QPixmap] = {}
        self._requested: set[int] = set()
        self.generation = 0
        self.pool = QThreadPool(self)
        self.signals = _Signals(self)
        self.signals.image_ready.connect(self._on_thumb)
        self.signals.image_failed.connect(self._on_thumb_failed)
        self.signals.ratings_ready.connect(self._on_ratings)
        self._placeholder = QPixmap(THUMB_SIZE, THUMB_SIZE)
        self._placeholder.fill(QColor(theme.THUMB_EMPTY))

    def set_folder(self, folder: Path) -> None:
        self.beginResetModel()
        self.generation += 1
        self.frames = scan_folder(folder)
        self.ratings.clear()
        self.thumbs.clear()
        self._requested.clear()
        self.endResetModel()
        self.pool.start(_RatingsJob(self.signals, self.generation, list(self.frames)))

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.frames)

    def rating(self, row: int) -> int:
        info = self.ratings.get(row)
        return info.rating if info else 0

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        row = index.row()
        frame = self.frames[row]
        if role == Qt.ItemDataRole.DisplayRole:
            info = self.ratings.get(row)
            mark = "" if info is None or info.consistent else " ≠"
            return f"{frame.stem}\n{frame.formats}  {stars_text(self.rating(row))}{mark}"
        if role == Qt.ItemDataRole.DecorationRole:
            if row not in self._requested:
                self._requested.add(row)
                self.pool.start(_ImageJob(self.signals, self.generation, row, frame, THUMB_SIZE))
            return self.thumbs.get(row, self._placeholder)
        if role == Qt.ItemDataRole.ToolTipRole:
            info = self.ratings.get(row)
            lines = [p.name for p in frame.files]
            if info:
                lines += [f"{name}: {value}" for name, value in info.sources.items()]
            return "\n".join(lines)
        return None

    def set_rating(self, row: int, rating: int) -> None:
        """Write the rating to the frame's files, then re-read it from them."""
        write_rating(self.frames[row], rating)
        self.ratings[row] = read_rating(self.frames[row])
        index = self.index(row)
        self.dataChanged.emit(index, index)

    def _on_thumb(self, generation, row, image):
        if generation == self.generation:
            # Centre every thumbnail on a square so labels line up for both orientations
            tile = QPixmap(THUMB_SIZE, THUMB_SIZE)
            tile.fill(Qt.GlobalColor.transparent)
            painter = QPainter(tile)
            painter.drawImage(
                (THUMB_SIZE - image.width()) // 2, (THUMB_SIZE - image.height()) // 2, image
            )
            painter.end()
            self.thumbs[row] = tile
            index = self.index(row)
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.DecorationRole])

    def _on_thumb_failed(self, generation, row, message):
        if generation == self.generation:
            failed = QPixmap(THUMB_SIZE, THUMB_SIZE)
            failed.fill(QColor(theme.THUMB_FAILED))
            self.thumbs[row] = failed

    def _on_ratings(self, generation, batch):
        if generation != self.generation or not batch:
            return
        for row, info in batch:
            self.ratings[row] = info
        self.dataChanged.emit(self.index(batch[0][0]), self.index(batch[-1][0]))


class ImageView(QLabel):
    """Shows one image scaled to fit."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setObjectName("imageView")
        self.setContentsMargins(theme.SPACE, theme.SPACE, theme.SPACE, theme.SPACE)
        self._image: QImage | None = None

    def set_image(self, image: QImage | None, message: str = "") -> None:
        self._image = image
        self.setText(message)
        self._refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self):
        if self._image is not None:
            self.setPixmap(
                QPixmap.fromImage(self._image).scaled(
                    self.contentsRect().size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Photo culling")
        self.resize(1400, 900)
        self.model = FrameModel(self)
        self._view_generation = 0
        self._signals = _Signals(self)
        self._signals.image_ready.connect(self._on_view_image)
        self._signals.image_failed.connect(self._on_view_failed)

        self.grid = QListView()
        self.grid.setModel(self.model)
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setIconSize(QSize(THUMB_SIZE, THUMB_SIZE))
        self.grid.setGridSize(QSize(THUMB_SIZE + 28, THUMB_SIZE + 60))
        self.grid.setSpacing(theme.SPACE // 2)
        self.grid.setSelectionMode(QListView.SelectionMode.ExtendedSelection)
        self.grid.setWordWrap(True)
        self.grid.selectionModel().currentChanged.connect(self._on_current_changed)
        self.model.dataChanged.connect(lambda *_: self._update_info())

        self.view = ImageView()
        self.info = QLabel("Open a folder (Ctrl+O). Keys 0-5 set the star rating.")
        self.info.setObjectName("frameInfo")
        self.star_buttons = []
        stars_row = QHBoxLayout()
        stars_row.setSpacing(theme.SPACE // 2)
        for value in range(6):
            button = QPushButton("0 ✕" if value == 0 else "★" * value)
            button.setToolTip(f"Set {value} stars (key {value})")
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _=False, v=value: self.rate_selected(v))
            stars_row.addWidget(button)
            self.star_buttons.append(button)
        stars_row.addStretch(1)

        right = QWidget()
        layout = QVBoxLayout(right)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(theme.SPACE)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.info)
        layout.addLayout(stars_row)

        splitter = QSplitter()
        splitter.addWidget(self.grid)
        splitter.addWidget(right)
        splitter.setSizes([700, 700])
        splitter.setChildrenCollapsible(False)
        splitter.setContentsMargins(theme.SPACE, theme.SPACE, theme.SPACE, theme.SPACE)
        self.setCentralWidget(splitter)

        open_action = QAction("Open folder…", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.choose_folder)
        toolbar = self.addToolBar("Main")
        toolbar.setMovable(False)
        toolbar.addAction(open_action)
        for value in range(6):
            action = QAction(f"Rate {value}", self)
            action.setShortcut(QKeySequence(str(value)))
            action.triggered.connect(lambda _=False, v=value: self.rate_selected(v))
            self.addAction(action)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Open folder")
        if folder:
            self.open_folder(Path(folder))

    def open_folder(self, folder: Path):
        self.model.set_folder(folder)
        self.view.set_image(None)
        self.setWindowTitle(f"Photo culling - {folder}")
        self.statusBar().showMessage(f"{len(self.model.frames)} frames in {folder}")
        if self.model.frames:
            self.grid.setCurrentIndex(self.model.index(0))

    def rate_selected(self, rating: int):
        rows = sorted({i.row() for i in self.grid.selectionModel().selectedIndexes()})
        if not rows and self.grid.currentIndex().isValid():
            rows = [self.grid.currentIndex().row()]
        errors = []
        for row in rows:
            try:
                self.model.set_rating(row, rating)
            except Exception as exc:  # report and continue with the other frames
                errors.append(f"{self.model.frames[row].stem}: {exc}")
        if errors:
            QMessageBox.warning(self, "Rating not written", "\n".join(errors[:20]))
        elif rows:
            self.statusBar().showMessage(f"Rated {len(rows)} frame(s): {rating}", 3000)

    def _on_current_changed(self, current, _previous):
        self._update_info()
        if not current.isValid():
            return
        self._view_generation += 1
        self.view.set_image(None, "Loading…")
        frame = self.model.frames[current.row()]
        self.model.pool.start(
            _ImageJob(self._signals, self._view_generation, current.row(), frame, VIEW_SIZE),
            1,
        )

    def _on_view_image(self, generation, _row, image):
        if generation == self._view_generation:
            self.view.set_image(image)

    def _on_view_failed(self, generation, _row, message):
        if generation == self._view_generation:
            self.view.set_image(None, f"Cannot show this frame:\n{message}")

    def _update_info(self):
        index = self.grid.currentIndex()
        if not index.isValid():
            return
        row = index.row()
        frame = self.model.frames[row]
        info = self.model.ratings.get(row)
        text = f"{frame.stem}   {frame.formats}   {stars_text(self.model.rating(row))}"
        if info is not None and not info.consistent:
            text += "   (files disagree: " + ", ".join(
                f"{name} = {value}" for name, value in info.sources.items()
            ) + ")"
        self.info.setText(text)
