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

from photocull.core.frames import JPEG_EXTENSIONS, Frame, scan_folder
from photocull.imaging.preview import PreviewError, raw_preview
from photocull.metadata.exif import capture_time
from photocull.metadata.ratings import RatingInfo, read_rating, write_rating
from photocull.store.db import Store
from photocull.store.importer import file_hash
from photocull.ui import theme

THUMB_SIZE = 192
VIEW_SIZE = 2048


def stars_text(rating: int) -> str:
    """Filled stars only; empty when unrated, so unrated never looks like a low rating."""
    if rating < 0:
        return "rejected"
    return "★" * rating


def _kept(frame: Frame, duplicate: Path) -> Path:
    """The file used instead of duplicate (same stem and kind)."""
    return frame.jpeg if duplicate.suffix.lower() in JPEG_EXTENSIONS else frame.raw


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

    Uses the JPEG when the frame has one, otherwise (or when the JPEG cannot be
    read or decoded) the RAW's embedded preview. A JPEG is read into memory first and
    decoded from there, so no file stays open while it decodes: on Windows an open
    handle would block a rating write to that file.
    """
    if frame.jpeg is not None:
        try:
            return _decode(frame.jpeg.read_bytes(), max_size, 0)
        except (OSError, PreviewError):
            if frame.raw is None:
                raise
    preview = raw_preview(frame.raw)
    return _decode(preview.jpeg, max_size, preview.rotation)


def _decode(data: bytes, max_size: int, rotation: int) -> QImage:
    """Decode image bytes; rotation (degrees clockwise) applies only when the image
    has no orientation tag of its own."""
    buffer = QBuffer()
    buffer.setData(QByteArray(data))
    buffer.open(QBuffer.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer)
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
    ratings_ready = Signal(int, list, bool)  # generation, [(stem, RatingInfo)], last batch
    answers_ready = Signal(int, dict, dict)  # generation, {stem: assessment}, {stem: source hash}


class _ImageJob(QRunnable):
    def __init__(self, signals, generation, frame, max_size):
        super().__init__()
        self.args = (signals, generation, frame, max_size)

    def run(self):
        signals, generation, frame, max_size = self.args
        try:
            signals.image_ready.emit(generation, frame.stem, load_image(frame, max_size))
        except Exception as exc:  # noqa: BLE001 - shown on the tile; one bad file must not stop the rest
            signals.image_failed.emit(generation, frame.stem, str(exc))


class _RatingsJob(QRunnable):
    def __init__(self, signals, generation, frames):
        super().__init__()
        self.args = (signals, generation, frames)

    def run(self):
        signals, generation, frames = self.args
        batch = []
        for frame in frames:
            try:
                batch.append((frame.stem, read_rating(frame)))
            except Exception:  # noqa: BLE001, S112 - one unreadable frame must not stop the rest
                continue  # left without a rating; it shows as unrated
            if len(batch) >= 50:
                signals.ratings_ready.emit(generation, batch, False)
                batch = []
        signals.ratings_ready.emit(generation, batch, True)


class _AnswersJob(QRunnable):
    """Finds the model's latest answer for each frame in the store (by content hash)."""

    def __init__(self, signals, generation, frames, store):
        super().__init__()
        self.args = (signals, generation, frames, store)

    def run(self):
        signals, generation, frames, store = self.args
        answers, hashes = {}, {}
        for frame in frames:
            try:
                files = {p: file_hash(store, p)[0] for p in frame.files}
            except Exception:  # noqa: BLE001, S112 - an unreadable file just has no answer
                continue
            source = frame.jpeg if frame.jpeg is not None else frame.raw
            hashes[frame.stem] = files[source]
            order = [files[source]] + [h for p, h in files.items() if p != source]
            row = store.latest_assessment(order)
            if row is not None:
                answers[frame.stem] = dict(row)
        signals.answers_ready.emit(generation, answers, hashes)


def model_view_text(answer: dict | None) -> str:
    """The model's view of one frame, as rich text for the viewer."""
    if answer is None:
        return "Model: not assessed"
    who = f"Model ({answer['model']})"
    if answer["status"] != "ok":
        return f"{who}: no answer · {answer.get('error') or 'failed'}"
    flags = []
    if answer.get("uncertain"):
        flags.append("unsure")
    if answer.get("detail_request"):
        flags.append("looked closer")
    if answer.get("preview_source") == "raw-embedded":
        flags.append("from RAW preview")
    if answer.get("error"):
        flags.append(answer["error"])
    head = f"{who}: {'★' * answer['stars']} · {answer['score']}/100"
    if flags:
        head += " · " + " · ".join(flags)
    reason = (answer.get("reason") or "").replace("&", "&amp;").replace("<", "&lt;")
    return f"{head}<br>{reason}"


SORT_KEYS = ("name", "date", "rating")


class FrameModel(QAbstractListModel):
    """The frames of one folder. Ratings and thumbnails are kept per frame (by stem), so
    sorting only reorders `frames`."""

    ratings_loaded = Signal()  # the background rating read of the folder has finished

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frames: list[Frame] = []
        self.sort_key = "name"
        self.sort_descending = False
        self.ratings: dict[str, RatingInfo] = {}
        self.thumbs: dict[str, QPixmap] = {}
        self.suggestions: dict[str, int] = {}  # stem -> the model's stars (shown faded if unrated)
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
        """Show the frames of folder, in the current sort order."""
        self.pool.clear()  # queued jobs of the previous folder are no longer needed
        self.beginResetModel()
        self.generation += 1
        self.frames = scan_folder(folder)
        self.ratings.clear()
        self.thumbs.clear()
        self.suggestions.clear()
        self._requested.clear()
        self._rated_here.clear()
        self._times.clear()
        self.endResetModel()
        if (self.sort_key, self.sort_descending) != ("name", False):
            self.sort_frames(self.sort_key, self.sort_descending)
        self.pool.start(_RatingsJob(self.signals, self.generation, list(self.frames)))

    def suggestion(self, row: int) -> int:
        """The model's stars for an unrated frame (0 when none or when the user has rated)."""
        if self.rating(row) != 0:
            return 0
        return self.suggestions.get(self.frames[row].stem, 0)

    def rowCount(self, parent=None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.frames)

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
        """EXIF capture time; the file's modified time when there is none. Read once per frame.

        A frame whose files have gone since the folder was read sorts after every
        dated frame (first when descending)."""
        if frame.stem not in self._times:
            when = None
            for path in frame.files:
                when = capture_time(path)
                if when is not None:
                    break
            if when is None:
                try:
                    when = datetime.fromtimestamp(frame.files[0].stat().st_mtime)
                except OSError:
                    when = datetime.max
            self._times[frame.stem] = when
        return self._times[frame.stem]

    def resort(self) -> None:
        """Apply the current sort again when it depends on ratings."""
        if self.sort_key == "rating" and self.frames:
            self.sort_frames(self.sort_key, self.sort_descending)

    def sort_frames(self, key: str, descending: bool = False) -> None:
        """Reorder the frames by name, capture date or rating. Ties keep name order.

        The order is remembered: a later folder opens in it, and a rating order is
        applied again whenever ratings arrive or change."""
        self.sort_key, self.sort_descending = key, descending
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

    def set_rating(self, row: int, rating: int, resort: bool = True) -> None:
        """Write the rating to the frame's files, then re-read it from them.

        The files are re-read even when the write fails, so the display shows what is
        really stored (a failed write may have changed some files of the frame)."""
        frame = self.frames[row]
        try:
            write_rating(frame, rating)
        finally:
            self._rated_here.add(frame.stem)
            self.ratings[frame.stem] = read_rating(frame)
            self._changed(frame.stem)
            if resort:
                self.resort()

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

    def _on_ratings(self, generation, batch, last=False):
        if generation != self.generation:
            return
        for stem, info in batch:
            # The background read started before any rating made since; never let it
            # overwrite a rating the user has just set.
            if stem not in self._rated_here:
                self.ratings[stem] = info
        if batch and self.frames:
            self.resort()
            self.dataChanged.emit(self.index(0), self.index(len(self.frames) - 1))
        if last:
            self.ratings_loaded.emit()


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
        suggested = model.suggestion(row)  # the model's stars, only while the user has not rated
        shown = rating if rating != 0 else suggested
        if shown != 0:
            if rating == 0:
                painter.setOpacity(theme.SUGGESTION_OPACITY)
            painter.setPen(text if shown > 0 else dim)
            painter.setFont(_font(20 if shown > 0 else 12))
            painter.drawText(
                QRectF(rect.left(), y, rect.width(), _STARS_H), centre, stars_text(shown)
            )
        y += _STARS_H
        if shown > 0:
            width = 22 * 5
            strip = QRectF(rect.left() + (rect.width() - width) / 2, y, width, _STRIP_H)
            _rounded(painter, strip, _STRIP_H / 2, theme.RATING_COLOURS[shown])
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
        self.suggestion = 0  # the model's stars, drawn faded while rating is 0
        self._hover = 0  # 1-5 over a star, 0 over the ×, -1 elsewhere
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click a star to rate (keys 1-5); × clears (key 0 or `)")
        width = self.PAD + 5 * self.STAR + 4 * self.GAP + self.CLEAR_W + 6
        self.setFixedSize(width, 58)

    def set_rating(self, rating: int, suggestion: int = 0) -> None:
        self.rating = rating
        self.suggestion = suggestion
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
            faded = (self.isEnabled() and self.rating == 0 and self._hover <= 0
                     and value <= self.suggestion)
            if faded:  # the model's suggestion: an empty star with a faded filled one on top
                painter.setPen(QColor(theme.STAR_EMPTY))
                painter.drawText(self._star_rect(value), Qt.AlignmentFlag.AlignCenter, "★")
                painter.setOpacity(theme.SUGGESTION_OPACITY)
                colour = theme.TEXT_ON_ACCENT
            painter.setPen(QColor(colour))
            painter.drawText(self._star_rect(value), Qt.AlignmentFlag.AlignCenter, "★")
            painter.setOpacity(1.0)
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
    EMPTY_TEXT = "Open a folder (Ctrl+O). Keys 1-5 rate, 0 or ` clears."

    def __init__(self):
        super().__init__()
        self.image = ImageView()
        self.info = QLabel(self.EMPTY_TEXT)
        self.info.setObjectName("frameInfo")
        self.info.setTextFormat(Qt.TextFormat.RichText)
        self.rating_bar = RatingBar()
        self.rating_bar.setEnabled(False)
        self.rating_bar.rated.connect(self.rated)
        self.auto_advance = Toggle("Auto-advance")
        self.auto_advance.setToolTip("After rating one frame, move to the next")
        self.model_view = QLabel("")
        self.model_view.setObjectName("modelView")
        self.model_view.setTextFormat(Qt.TextFormat.RichText)
        self.model_view.setWordWrap(True)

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
        layout.addWidget(self.model_view)

    def show_frame(self, frame: Frame, info: RatingInfo | None,
                   answer: dict | None = None) -> None:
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
        suggestion = answer["stars"] if answer and answer.get("status") == "ok" else 0
        self.rating_bar.set_rating(rating, suggestion if rating == 0 else 0)
        self.rating_bar.setEnabled(True)
        # Once the user has rated the frame the model's view stays readable but dimmed.
        colour = theme.TEXT_DIM if rating != 0 else theme.TEXT
        self.model_view.setStyleSheet(f"color: {colour}; padding: 0 {theme.SPACE // 2}px;")
        self.model_view.setText(model_view_text(answer))

    def clear(self) -> None:
        """No current frame: no image, no file info, rating bar off."""
        self.image.set_image(None)
        self.info.setText(self.EMPTY_TEXT)
        self.rating_bar.set_rating(0)
        self.rating_bar.setEnabled(False)
        self.model_view.setText("")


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
        self._signals.answers_ready.connect(self._on_answers)
        self.store: Store | None = None  # opened with the first folder
        self.answers: dict[str, dict] = {}  # stem -> the model's latest answer
        self.source_hashes: dict[str, str] = {}
        self._answers_generation = 0

        self.grid = ThumbnailGrid(self.model)
        self.grid.selectionModel().currentChanged.connect(self._on_current_changed)
        self.model.dataChanged.connect(lambda *_: self._update_info())
        self.model.ratings_loaded.connect(self._on_ratings_loaded)
        self._opened_stem: str | None = None

        self.viewer = ViewerPane()
        self.viewer.rated.connect(self.rate_current)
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
        reload_action = QAction("Reload model answers", self)
        reload_action.setShortcut(QKeySequence("F5"))
        reload_action.triggered.connect(self.load_answers)
        self.addAction(reload_action)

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
        self.model.set_folder(folder)  # in the sort order chosen in the toolbar
        self._clear_view()
        self.setWindowTitle(f"Photo culling - {folder}")
        frames = self.model.frames
        message = f"{len(frames)} frames in {folder}"
        duplicates = [(f, p) for f in frames for p in f.duplicates]
        if duplicates:
            names = ", ".join(
                f"{p.name} (same name as {_kept(f, p).name})" for f, p in duplicates[:3]
            )
            more = f" and {len(duplicates) - 3} more" if len(duplicates) > 3 else ""
            message += f" · not shown: {names}{more}"
        self.statusBar().showMessage(message)
        self.load_answers()
        self._opened_stem = None
        if frames:
            self.grid.setCurrentIndex(self.model.index(0))
            self._opened_stem = frames[0].stem
            self.grid.setFocus()

    def load_answers(self):
        """Look up the model's answers for the open folder in the background (F5 reloads)."""
        if self.store is None:
            self.store = Store()
        self._answers_generation += 1
        self.answers, self.source_hashes = {}, {}
        self.model.suggestions = {}
        self.model.pool.start(_AnswersJob(self._signals, self._answers_generation,
                                          list(self.model.frames), self.store))

    def _on_answers(self, generation, answers, hashes):
        if generation != self._answers_generation:
            return
        self.answers, self.source_hashes = answers, hashes
        self.model.suggestions = {
            stem: a["stars"] for stem, a in answers.items() if a["status"] == "ok"
        }
        if self.model.frames:
            self.model.dataChanged.emit(self.model.index(0),
                                        self.model.index(len(self.model.frames) - 1))
        self._update_info()

    def _on_ratings_loaded(self):
        """With a rating sort, the first frame shown at opening may have moved down once the
        ratings arrived. If the user has not moved or rated yet, go to the new first frame."""
        current = self.grid.currentIndex()
        if (
            self.model.sort_key == "rating"
            and self._opened_stem is not None
            and current.isValid()
            and self.model.frames[current.row()].stem == self._opened_stem
            and not self.model._rated_here
        ):
            self.grid.setCurrentIndex(self.model.index(0))
        self._opened_stem = None

    def rate_selected(self, rating: int):
        """Keys: rate every selected frame (the current one when nothing is selected)."""
        rows = sorted({i.row() for i in self.grid.selectionModel().selectedIndexes()})
        if not rows and self.grid.currentIndex().isValid():
            rows = [self.grid.currentIndex().row()]
        self._rate([self.model.frames[row] for row in rows], rating)

    def rate_current(self, rating: int):
        """Star bar: rate only the frame shown above it, whatever else is selected."""
        current = self.grid.currentIndex()
        if current.isValid():
            self._rate([self.model.frames[current.row()]], rating)

    def _rate(self, frames: list[Frame], rating: int):
        if not frames:
            return
        model = self.model
        next_stem = None  # auto-advance target: the frame after the rated one, before re-sorting
        row = model.row_of(frames[0].stem)
        if self.viewer.auto_advance.isChecked() and len(frames) == 1 and row + 1 < len(model.frames):
            next_stem = model.frames[row + 1].stem
        errors = []
        for frame in frames:
            try:
                model.set_rating(model.row_of(frame.stem), rating, resort=False)
            except Exception as exc:  # noqa: BLE001 - report every failure, keep rating the others
                errors.append(f"{frame.stem}: {exc}")
            else:
                if self.store is not None and frame.stem in self.source_hashes:
                    self.store.record_rating(self.source_hashes[frame.stem], rating, "app")
        model.resort()
        current = self.grid.currentIndex()
        if errors:
            QMessageBox.warning(self, "Rating not written", "\n".join(errors[:20]))
        else:
            self.statusBar().showMessage(f"Rated {len(frames)} frame(s): {rating}", 3000)
            if next_stem is not None:
                current = model.index(model.row_of(next_stem))
                self.grid.setCurrentIndex(current)
        if current.isValid():
            self.grid.scrollTo(current)

    def _clear_view(self):
        """Forget the large image: a preview still decoding will not be shown."""
        self._view_generation += 1
        self.viewer.clear()

    def _on_current_changed(self, current, _previous):
        if not current.isValid():
            self._clear_view()
            return
        self._update_info()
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
        self.viewer.show_frame(frame, self.model.ratings.get(frame.stem),
                               self.answers.get(frame.stem))
