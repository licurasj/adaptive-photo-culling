"""Main window: folder, thumbnail grid, larger view and star rating.

The grid pane (ThumbnailGrid) and the single-image pane (ViewerPane) are separate widgets;
MainWindow only arranges them, so other layouts can rearrange the same panes.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import (
    QAbstractListModel,
    QBuffer,
    QByteArray,
    QModelIndex,
    QObject,
    QPointF,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QImage,
    QImageIOHandler,
    QImageReader,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPixmap,
    QTransform,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QListView,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from photocull.core.frames import Frame, scan_folder
from photocull.imaging.preview import PreviewError, raw_preview
from photocull.metadata.exif import capture_time
from photocull.metadata.ratings import RatingInfo, read_rating, write_rating
from photocull.ui import theme

THUMB_SIZE = 192
VIEW_SIZE = 2048


def stars_text(rating: int) -> str:
    """Filled stars only; empty when unrated, so unrated never looks like a low rating."""
    if rating < 0:
        return "rejected"
    return "★" * rating


def _font(pixels: int) -> QFont:
    font = QFont()
    font.setPixelSize(pixels)
    return font


def _rounded(painter: QPainter, rect: QRectF, radius: float, colour: str | QColor) -> None:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    painter.fillPath(path, QColor(colour))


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
    image_ready = Signal(int, str, QImage)  # generation, frame stem, image
    image_failed = Signal(int, str, str)
    ratings_ready = Signal(int, list)  # generation, [(stem, RatingInfo)]


class _ImageJob(QRunnable):
    def __init__(self, signals, generation, frame, max_size):
        super().__init__()
        self.args = (signals, generation, frame, max_size)

    def run(self):
        signals, generation, frame, max_size = self.args
        try:
            signals.image_ready.emit(generation, frame.stem, load_image(frame, max_size))
        except Exception as exc:  # shown in the UI; one bad file must not stop the rest
            signals.image_failed.emit(generation, frame.stem, str(exc))


class _RatingsJob(QRunnable):
    def __init__(self, signals, generation, frames):
        super().__init__()
        self.args = (signals, generation, frames)

    def run(self):
        signals, generation, frames = self.args
        batch = []
        for frame in frames:
            batch.append((frame.stem, read_rating(frame)))
            if len(batch) >= 50:
                signals.ratings_ready.emit(generation, batch)
                batch = []
        signals.ratings_ready.emit(generation, batch)


SORT_KEYS = ("name", "date", "rating")


class FrameModel(QAbstractListModel):
    """The frames of one folder. Ratings and thumbnails are kept per frame (by stem), so
    sorting only reorders `frames`."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frames: list[Frame] = []
        self.ratings: dict[str, RatingInfo] = {}
        self.thumbs: dict[str, QPixmap] = {}
        self._requested: set[str] = set()
        self._rated_here: set[str] = set()  # rated in the app since the folder was opened
        self._times: dict[str, datetime] = {}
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
        self._rated_here.clear()
        self._times.clear()
        self.endResetModel()
        self.pool.start(_RatingsJob(self.signals, self.generation, list(self.frames)))

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.frames)

    def row_of(self, stem: str) -> int | None:
        for row, frame in enumerate(self.frames):
            if frame.stem == stem:
                return row
        return None

    def rating(self, row: int) -> int:
        info = self.ratings.get(self.frames[row].stem)
        return info.rating if info else 0

    def consistent(self, row: int) -> bool:
        info = self.ratings.get(self.frames[row].stem)
        return info is None or info.consistent

    def capture_time(self, frame: Frame) -> datetime:
        """EXIF capture time; the file's modified time when there is none. Read once per frame."""
        if frame.stem not in self._times:
            when = None
            for path in frame.files:
                when = capture_time(path)
                if when is not None:
                    break
            if when is None:
                when = datetime.fromtimestamp(frame.files[0].stat().st_mtime)
            self._times[frame.stem] = when
        return self._times[frame.stem]

    def sort_frames(self, key: str, descending: bool = False) -> None:
        """Reorder the frames by name, capture date or rating. Ties keep name order."""
        by_name = sorted(self.frames, key=lambda f: f.stem.casefold())
        if key == "name":
            ordered = by_name[::-1] if descending else by_name
        elif key == "date":
            ordered = sorted(by_name, key=self.capture_time, reverse=descending)
        elif key == "rating":
            info = self.ratings.get
            ordered = sorted(
                by_name, key=lambda f: info(f.stem).rating if info(f.stem) else 0, reverse=descending
            )
        else:
            raise ValueError(f"unknown sort key: {key}")
        self.layoutAboutToBeChanged.emit()
        old = {frame.stem: row for row, frame in enumerate(self.frames)}
        new = {frame.stem: row for row, frame in enumerate(ordered)}
        self.frames = ordered
        moved_from = [self.index(old[stem]) for stem in old]
        moved_to = [self.index(new[stem]) for stem in old]
        self.changePersistentIndexList(moved_from, moved_to)
        self.layoutChanged.emit()

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        row = index.row()
        frame = self.frames[row]
        if role == Qt.ItemDataRole.DisplayRole:
            mark = "" if self.consistent(row) else " ≠"
            return f"{frame.stem}\n{frame.formats}{mark}\n{stars_text(self.rating(row))}"
        if role == Qt.ItemDataRole.DecorationRole:
            if frame.stem not in self._requested:
                self._requested.add(frame.stem)
                self.pool.start(_ImageJob(self.signals, self.generation, frame, THUMB_SIZE))
            return self.thumbs.get(frame.stem, self._placeholder)
        if role == Qt.ItemDataRole.ToolTipRole:
            info = self.ratings.get(frame.stem)
            lines = [p.name for p in frame.files]
            if info:
                lines += [f"{name}: {value}" for name, value in info.sources.items()]
            return "\n".join(lines)
        return None

    def set_rating(self, row: int, rating: int) -> None:
        """Write the rating to the frame's files, then re-read it from them."""
        frame = self.frames[row]
        write_rating(frame, rating)
        self._rated_here.add(frame.stem)
        self.ratings[frame.stem] = read_rating(frame)
        index = self.index(row)
        self.dataChanged.emit(index, index)

    def _changed(self, stem: str, roles=()) -> None:
        row = self.row_of(stem)
        if row is not None:
            index = self.index(row)
            self.dataChanged.emit(index, index, list(roles))

    def _on_thumb(self, generation, stem, image):
        if generation == self.generation:
            # Centre every thumbnail on a square so labels line up for both orientations
            tile = QPixmap(THUMB_SIZE, THUMB_SIZE)
            tile.fill(Qt.GlobalColor.transparent)
            painter = QPainter(tile)
            painter.drawImage(
                (THUMB_SIZE - image.width()) // 2, (THUMB_SIZE - image.height()) // 2, image
            )
            painter.end()
            self.thumbs[stem] = tile
            self._changed(stem, [Qt.ItemDataRole.DecorationRole])

    def _on_thumb_failed(self, generation, stem, message):
        if generation == self.generation:
            failed = QPixmap(THUMB_SIZE, THUMB_SIZE)
            failed.fill(QColor(theme.THUMB_FAILED))
            self.thumbs[stem] = failed
            self._changed(stem, [Qt.ItemDataRole.DecorationRole])

    def _on_ratings(self, generation, batch):
        if generation != self.generation or not batch:
            return
        for stem, info in batch:
            # The background read started before any rating made since; never let it
            # overwrite a rating the user has just set.
            if stem not in self._rated_here:
                self.ratings[stem] = info
        if self.frames:
            self.dataChanged.emit(self.index(0), self.index(len(self.frames) - 1))


# --- Grid pane ---------------------------------------------------------------------------

_TILE_PAD = 8
_NAME_H, _FORMAT_H, _STARS_H, _STRIP_H = 18, 16, 26, 5
TILE_SIZE = QSize(
    THUMB_SIZE + 16, _TILE_PAD + THUMB_SIZE + 6 + _NAME_H + _FORMAT_H + _STARS_H + _STRIP_H + 12
)


class ThumbnailDelegate(QStyledItemDelegate):
    """One tile: thumbnail, file name, formats, filled stars on their own line, colour strip."""

    def sizeHint(self, _option, _index):
        return TILE_SIZE

    def paint(self, painter: QPainter, option, index):
        model: FrameModel = index.model()
        row = index.row()
        frame = model.frames[row]
        rating = model.rating(row)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        rect = QRectF(option.rect).adjusted(2, 2, -2, -2)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if selected:
            _rounded(painter, rect, theme.RADIUS, theme.ACCENT_HOVER if hovered else theme.ACCENT)
        elif hovered:
            _rounded(painter, rect, theme.RADIUS, theme.CONTROL)

        thumb = index.data(Qt.ItemDataRole.DecorationRole)
        x = rect.left() + (rect.width() - THUMB_SIZE) / 2
        y = rect.top() + _TILE_PAD
        painter.drawPixmap(QPointF(x, y), thumb)
        y += THUMB_SIZE + 6

        text = QColor(theme.TEXT_ON_ACCENT if selected else theme.TEXT)
        dim = QColor(theme.TEXT_ON_ACCENT if selected else theme.TEXT_DIM)
        centre = Qt.AlignmentFlag.AlignCenter
        painter.setPen(text)
        painter.setFont(_font(13))
        painter.drawText(QRectF(rect.left(), y, rect.width(), _NAME_H), centre, frame.stem)
        y += _NAME_H
        mark = "" if model.consistent(row) else "  ≠ files disagree"
        painter.setPen(dim)
        painter.setFont(_font(11))
        painter.drawText(QRectF(rect.left(), y, rect.width(), _FORMAT_H), centre, frame.formats + mark)
        y += _FORMAT_H
        if rating != 0:
            painter.setPen(text if rating > 0 else dim)
            painter.setFont(_font(20 if rating > 0 else 12))
            painter.drawText(
                QRectF(rect.left(), y, rect.width(), _STARS_H), centre, stars_text(rating)
            )
        y += _STARS_H
        if rating > 0:
            width = 22 * 5
            strip = QRectF(rect.left() + (rect.width() - width) / 2, y, width, _STRIP_H)
            _rounded(painter, strip, _STRIP_H / 2, theme.RATING_COLOURS[rating])
        painter.restore()


class ThumbnailGrid(QListView):
    """The grid pane: every frame of the folder as a tile."""

    def __init__(self, model: FrameModel):
        super().__init__()
        self.setModel(model)
        self.setItemDelegate(ThumbnailDelegate(self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setIconSize(QSize(THUMB_SIZE, THUMB_SIZE))
        self.setGridSize(TILE_SIZE)
        self.setSpacing(theme.SPACE // 2)
        self.setSelectionMode(QListView.SelectionMode.ExtendedSelection)
        self.setMouseTracking(True)


# --- Single-image pane -------------------------------------------------------------------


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


class RatingBar(QWidget):
    """Five large stars in one rounded bar, with a small × to clear. Click a star to rate."""

    rated = Signal(int)

    STAR = 38
    GAP = 8
    CLEAR_W = 40
    PAD = 18

    def __init__(self):
        super().__init__()
        self.rating = 0
        self._hover = 0  # 1-5 over a star, 0 over the ×, -1 elsewhere
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click a star to rate (keys 1-5); × clears (key 0 or `)")
        width = self.PAD + 5 * self.STAR + 4 * self.GAP + self.CLEAR_W + 6
        self.setFixedSize(width, 58)

    def set_rating(self, rating: int) -> None:
        self.rating = rating
        self.update()

    def _star_rect(self, value: int) -> QRectF:
        x = self.PAD + (value - 1) * (self.STAR + self.GAP)
        return QRectF(x, 0, self.STAR, self.height())

    def _clear_rect(self) -> QRectF:
        return QRectF(self.width() - self.CLEAR_W - 6, 0, self.CLEAR_W, self.height())

    def _value_at(self, pos) -> int:
        for value in range(1, 6):
            if self._star_rect(value).adjusted(-self.GAP / 2, 0, self.GAP / 2, 0).contains(pos):
                return value
        return 0 if self._clear_rect().contains(pos) else -1

    def mouseMoveEvent(self, event):
        value = self._value_at(event.position())
        if value != self._hover:
            self._hover = value
            self.update()

    def leaveEvent(self, _event):
        self._hover = -1
        self.update()

    def mouseReleaseEvent(self, event):
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            value = self._value_at(event.position())
            if value >= 0:
                self.rated.emit(value)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _rounded(painter, QRectF(self.rect()), self.height() / 2, theme.CONTROL)
        painter.setFont(_font(self.STAR))
        for value in range(1, 6):
            if not self.isEnabled():
                colour = theme.STAR_EMPTY
            elif self._hover > 0 and value <= self._hover and value > self.rating:
                colour = theme.STAR_HOVER
            elif value <= self.rating:
                colour = theme.TEXT_ON_ACCENT
            else:
                colour = theme.STAR_EMPTY
            painter.setPen(QColor(colour))
            painter.drawText(self._star_rect(value), Qt.AlignmentFlag.AlignCenter, "★")
        painter.setPen(QColor(theme.TEXT if self._hover == 0 else theme.TEXT_DIM))
        painter.setFont(_font(18))
        painter.drawText(self._clear_rect(), Qt.AlignmentFlag.AlignCenter, "×")


class Toggle(QAbstractButton):
    """A small on/off switch with its label to the right."""

    def __init__(self, text: str):
        super().__init__()
        self.setText(text)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self):
        return QSize(36 + 8 + self.fontMetrics().horizontalAdvance(self.text()) + 4, 24)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cy = self.height() / 2
        track = QRectF(0, cy - 10, 36, 20)
        _rounded(painter, track, 10, theme.ACCENT if self.isChecked() else theme.CONTROL_HOVER)
        painter.setBrush(QColor(theme.TEXT_ON_ACCENT))
        painter.setPen(Qt.PenStyle.NoPen)
        knob_x = track.right() - 10 if self.isChecked() else track.left() + 10
        painter.drawEllipse(QPointF(knob_x, cy), 7, 7)
        painter.setPen(QColor(theme.TEXT))
        painter.drawText(
            QRectF(track.right() + 8, 0, self.width(), self.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.text(),
        )


class ViewerPane(QWidget):
    """The single-image pane: large image; under it file info, the rating bar and auto-advance."""

    rated = Signal(int)

    def __init__(self):
        super().__init__()
        self.image = ImageView()
        self.info = QLabel("Open a folder (Ctrl+O). Keys 1-5 rate, 0 or ` clears.")
        self.info.setObjectName("frameInfo")
        self.info.setTextFormat(Qt.TextFormat.RichText)
        self.rating_bar = RatingBar()
        self.rating_bar.setEnabled(False)
        self.rating_bar.rated.connect(self.rated)
        self.auto_advance = Toggle("Auto-advance")
        self.auto_advance.setToolTip("After rating one frame, move to the next")

        bottom = QGridLayout()
        bottom.setContentsMargins(theme.SPACE // 2, 0, theme.SPACE // 2, 0)
        bottom.setColumnStretch(0, 1)  # equal side columns keep the bar centred under the image
        bottom.setColumnStretch(2, 1)
        bottom.addWidget(self.info, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        bottom.addWidget(self.rating_bar, 0, 1, Qt.AlignmentFlag.AlignCenter)
        bottom.addWidget(
            self.auto_advance, 0, 2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(theme.SPACE)
        layout.addWidget(self.image, 1)
        layout.addLayout(bottom)

    def show_frame(self, frame: Frame, info: RatingInfo | None) -> None:
        rating = info.rating if info else 0
        detail = frame.formats
        if rating < 0:
            detail += " · rejected"
        if info is not None and not info.consistent:
            detail += " · files disagree: " + ", ".join(
                f"{name} = {value}" for name, value in info.sources.items()
            )
        self.info.setText(
            f"{frame.stem}<br><span style='color:{theme.TEXT_DIM}'>{detail}</span>"
        )
        self.rating_bar.set_rating(rating)
        self.rating_bar.setEnabled(True)


# --- Window ------------------------------------------------------------------------------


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

        self.grid = ThumbnailGrid(self.model)
        self.grid.selectionModel().currentChanged.connect(self._on_current_changed)
        self.model.dataChanged.connect(lambda *_: self._update_info())

        self.viewer = ViewerPane()
        self.viewer.rated.connect(self.rate_selected)
        self.view = self.viewer.image

        splitter = QSplitter()
        splitter.addWidget(self.grid)
        splitter.addWidget(self.viewer)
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
        toolbar.addSeparator()
        toolbar.addWidget(QLabel("Sort"))
        self.sort_key = QComboBox()
        for label, key in (("Name", "name"), ("Capture date", "date"), ("Rating", "rating")):
            self.sort_key.addItem(label, key)
        self.sort_key.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keep number keys for rating
        self.sort_key.currentIndexChanged.connect(lambda _i: self.apply_sort())
        toolbar.addWidget(self.sort_key)
        self.sort_descending = QToolButton()
        self.sort_descending.setCheckable(True)
        self.sort_descending.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sort_descending.toggled.connect(lambda _on: self.apply_sort())
        toolbar.addWidget(self.sort_descending)
        self._show_sort_direction()
        for value in range(6):
            action = QAction("Clear rating" if value == 0 else f"Rate {value}", self)
            if value == 0:  # ` sits next to 1-5, so one hand can rate and clear
                action.setShortcuts([QKeySequence("0"), QKeySequence("`")])
            else:
                action.setShortcut(QKeySequence(str(value)))
            action.triggered.connect(lambda _=False, v=value: self.rate_selected(v))
            self.addAction(action)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Open folder")
        if folder:
            self.open_folder(Path(folder))

    def _show_sort_direction(self):
        descending = self.sort_descending.isChecked()
        self.sort_descending.setText("↓ Descending" if descending else "↑ Ascending")

    def apply_sort(self):
        """Reorder the grid by the chosen key and direction; the current frame stays current."""
        self._show_sort_direction()
        current = self.grid.currentIndex()
        stem = self.model.frames[current.row()].stem if current.isValid() else None
        self.model.sort_frames(self.sort_key.currentData(), self.sort_descending.isChecked())
        if stem is not None:
            self.grid.scrollTo(self.model.index(self.model.row_of(stem)))
        self.grid.setFocus()

    def open_folder(self, folder: Path):
        self.model.set_folder(folder)
        if self.sort_key.currentData() != "name" or self.sort_descending.isChecked():
            self.model.sort_frames(self.sort_key.currentData(), self.sort_descending.isChecked())
        self.view.set_image(None)
        self.setWindowTitle(f"Photo culling - {folder}")
        self.statusBar().showMessage(f"{len(self.model.frames)} frames in {folder}")
        if self.model.frames:
            self.grid.setCurrentIndex(self.model.index(0))
            self.grid.setFocus()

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
            if (
                self.viewer.auto_advance.isChecked()
                and len(rows) == 1
                and rows[0] + 1 < len(self.model.frames)
            ):
                self.grid.setCurrentIndex(self.model.index(rows[0] + 1))

    def _on_current_changed(self, current, _previous):
        self._update_info()
        if not current.isValid():
            return
        self._view_generation += 1
        self.view.set_image(None, "Loading…")
        frame = self.model.frames[current.row()]
        self.model.pool.start(
            _ImageJob(self._signals, self._view_generation, frame, VIEW_SIZE),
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
        self.viewer.show_frame(frame, self.model.ratings.get(frame.stem))
