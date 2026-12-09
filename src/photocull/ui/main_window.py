"""Main window: folder, thumbnail grid, larger view and star rating.

The grid pane (ThumbnailGrid) and the single-image pane (ViewerPane) are separate widgets;
MainWindow only arranges them, so other layouts can rearrange the same panes.
"""
from __future__ import annotations

from datetime import datetime
from functools import cache
from pathlib import Path

from PySide6.QtCore import (
    QAbstractListModel,
    QBuffer,
    QByteArray,
    QObject,
    QPoint,
    QPointF,
    QRect,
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
    QIcon,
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
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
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
from photocull.imaging.prepare import source_file
from photocull.imaging.preview import PreviewError, raw_preview
from photocull.memory import rules as memory
from photocull.metadata.exif import capture_time
from photocull.metadata.ratings import RatingInfo, read_rating, write_rating
from photocull.pipeline.prompt import answer_warnings
from photocull.store.db import Store
from photocull.store.importer import file_hash
from photocull.ui import theme
from photocull.ui.run_panel import RunPanel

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
    # generation, {stem: latest assessment}, {stem: latest successful assessment of any of its
    # files}, {stem: [file hashes, preview source first]},
    # {stem: latest correction (id, user_stars, assessment_id)}
    answers_ready = Signal(int, dict, dict, dict, dict)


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


def frame_hashes(store: Store, frame: Frame) -> list[str]:
    """Content hashes of a frame's files, the model preview's source file first."""
    source = source_file(frame)[0]
    return [file_hash(store, p)[0] for p in [source] + [p for p in frame.files if p != source]]


class _AnswersJob(QRunnable):
    """Finds the model's latest answer, its latest successful answer and the latest correction
    for each frame in the store (by content hash, over all files of the frame)."""

    def __init__(self, signals, generation, frames, store):
        super().__init__()
        self.args = (signals, generation, frames, store)

    def run(self):
        signals, generation, frames, store = self.args
        answers, ok_answers, hashes, corrections = {}, {}, {}, {}
        for frame in frames:
            try:
                order = frame_hashes(store, frame)
            except Exception:  # noqa: BLE001, S112 - an unreadable file just has no answer
                continue
            hashes[frame.stem] = order
            row = store.latest_assessment(order)
            if row is not None:
                answers[frame.stem] = dict(row)  # includes its id, for the correction
            row = store.latest_ok_assessment(order)
            if row is not None:
                ok_answers[frame.stem] = dict(row)
            latest = memory.latest_correction(store, order)
            if latest is not None:
                corrections[frame.stem] = latest
        signals.answers_ready.emit(generation, answers, ok_answers, hashes, corrections)


def caution(dim: bool = False) -> str:
    """The caution triangle as an inline image of the viewer's rich text."""
    path = theme.WARNING_DIM if dim else theme.WARNING
    return f'<img src="{path}" width="14" height="13" style="vertical-align: middle">&nbsp;'


def model_view_text(answer: dict | None, dim: bool = False) -> str:
    """The model's view of one frame, as rich text for the viewer. A refusal and each
    warning start with a caution triangle; dim matches the dimmed text once the user rated."""
    if answer is None:
        return "Model: not assessed"
    who = f"Model ({answer['model']})"
    reason = (answer.get("reason") or "").replace("&", "&amp;").replace("<", "&lt;")
    if answer["status"] == "refused":
        return f"{who}: {caution(dim)}Not a photograph<br>{reason}"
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
    flags += [caution(dim) + text for text in answer_warnings(answer)]
    head = f"{who}: {'★' * answer['stars']} · {answer['score']}/100"
    if flags:
        head += " · " + " · ".join(flags)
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
        self.ratings_complete = False  # the background rating read of the folder has finished
        self.thumbs: dict[str, QPixmap] = {}
        self.suggestions: dict[str, int] = {}  # stem -> the model's stars (shown faded if unrated)
        self.refused: set[str] = set()  # stems the model's latest answer says are not photographs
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
        self.ratings_complete = False
        self.thumbs.clear()
        self.suggestions.clear()
        self.refused.clear()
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

    def is_refused(self, row: int) -> bool:
        """The model's latest answer for this frame says it is not a photograph."""
        return self.frames[row].stem in self.refused

    def rowCount(self, parent=None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.frames)

    def row_of(self, stem: str) -> int | None:
        for row, frame in enumerate(self.frames):
            if frame.stem == stem:
                return row
        return None

    def rating(self, row: int) -> int:
        """The frame's rating as shown: 0 also while its rating has not been read yet."""
        info = self.ratings.get(self.frames[row].stem)
        return info.rating if info else 0

    def ensure_rating(self, row: int) -> RatingInfo | None:
        """The frame's rating, read from its files now when the background read has not
        delivered it yet (so a pending rating is never taken for unrated). None when the
        files cannot be read."""
        frame = self.frames[row]
        if frame.stem not in self.ratings:
            try:
                self.ratings[frame.stem] = read_rating(frame)
            except Exception:  # noqa: BLE001 - unknown: the caller leaves the frame alone
                return None
        return self.ratings[frame.stem]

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
            self.ratings_complete = True
            self.ratings_loaded.emit()


# --- Grid pane ---------------------------------------------------------------------------

_TILE_PAD = 8
_NAME_H, _FORMAT_H, _STARS_H, _STRIP_H = 18, 16, 26, 5
TILE_SIZE = QSize(
    THUMB_SIZE + 16, _TILE_PAD + THUMB_SIZE + 6 + _NAME_H + _FORMAT_H + _STARS_H + _STRIP_H + 12
)


@cache
def _caution_icon() -> QIcon:
    """The caution triangle drawn next to a refused photo's name (svg, sharp at any scale)."""
    return QIcon(theme.WARNING)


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
        name = QRectF(rect.left(), y, rect.width(), _NAME_H)
        if model.is_refused(row):  # not a photograph: a caution triangle before the name
            gap, size = 4, QSize(14, 13)
            width = size.width() + gap + painter.fontMetrics().horizontalAdvance(frame.stem)
            left = rect.left() + max(0.0, (rect.width() - width) / 2)
            top = y + (_NAME_H - size.height()) / 2
            _caution_icon().paint(painter, QRect(QPoint(round(left), round(top)), size))
            name.setLeft(left + size.width() + gap)
            painter.drawText(name, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             frame.stem)
        else:
            painter.drawText(name, centre, frame.stem)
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
        self.setToolTip("Click a star to rate (keys 1-5); × clears (key 0, ` or Backspace)")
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


def _local_time(stamp: str) -> str:
    """A stored UTC time as local date and minutes."""
    return datetime.fromisoformat(stamp).astimezone().strftime("%Y-%m-%d %H:%M")


def change_text(c: dict) -> str:
    """The user's previous rating to the new one ("4 → 5", "5 → cleared"); the photo's first
    change starts from the model's stars ("model 3 → 4"). previous_stars comes from
    memory.photo_history, so it is the real previous rating even when the changes in between
    are not listed."""
    new = c["user_stars"] or "cleared"
    previous = c.get("previous_stars")
    if previous is None:
        return f"model {c['model_stars']} → {new}"
    return f"{previous or 'cleared'} → {new}"


def history_line_text(c: dict) -> str:
    """One rating change of a photo as plain text: when, the previous rating to the new one, the
    reason (or "no reason") and whether its rule is active or off."""
    state = f" · {c['state']}" if c["state"] else ""
    return (f"{_local_time(c['created_at'])}  {change_text(c)}"
            f"  {c['text'] or 'no reason'}{state}")


def has_rule_switch(c: dict) -> bool:
    """A change whose rule can be switched off and on: it has text (a saved reason, or a
    draft kept by "Not this time") and is active or off. "No reason" changes have none."""
    return bool(c["text"]) and c["state"] in ("active", "off")


class PopupComboBox(QComboBox):
    """A combo box whose list opens as one clean rounded panel: no window frame or system
    shadow behind the rounded corners, item rows styled by the theme (QListView#comboPopup)."""

    def __init__(self):
        super().__init__()
        view = QListView()
        view.setObjectName("comboPopup")
        self.setView(view)
        container = view.parentWidget()  # the popup window Qt puts around the list
        container.setWindowFlags(container.windowFlags()
                                 | Qt.WindowType.FramelessWindowHint
                                 | Qt.WindowType.NoDropShadowWindowHint)
        container.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def showPopup(self):
        container = self.view().parentWidget()
        container.setFrameShape(QFrame.Shape.NoFrame)  # Qt resets it on style changes
        container.setAutoFillBackground(False)
        super().showPopup()


class RuleSwitch(QAbstractButton):
    """A small, quiet on/off switch for one change's rule, with its state word beside it.
    Takes focus only by Tab, so a click leaves the keyboard focus (rating keys) where it was."""

    TRACK_W, TRACK_H = 24, 12

    def __init__(self, on: bool):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(on)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.toggled.connect(self._toggled)
        self._toggled(on)

    def _toggled(self, on: bool):
        self.setToolTip("Rule sent with later photos. Click to switch it off" if on
                        else "Rule not sent. Click to switch it on again")
        self.update()

    def sizeHint(self):
        words = max(self.fontMetrics().horizontalAdvance(w) for w in ("active", "off"))
        return QSize(2 + self.TRACK_W + 6 + words + 2, max(18, self.fontMetrics().height()))

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, hover = self.isChecked(), self.underMouse()
        cy = self.height() / 2
        track = QRectF(2, cy - self.TRACK_H / 2, self.TRACK_W, self.TRACK_H)
        if self.hasFocus():
            ring = track.adjusted(-2, -2, 2, 2)
            _rounded(painter, ring, ring.height() / 2, theme.ACCENT)
            _rounded(painter, track.adjusted(-0.5, -0.5, 0.5, 0.5), track.height() / 2 + 0.5,
                     theme.WINDOW)
        if on:
            track_colour = theme.SWITCH_ON_HOVER if hover else theme.SWITCH_ON
        else:
            track_colour = theme.SWITCH_OFF_HOVER if hover else theme.SWITCH_OFF
        _rounded(painter, track, track.height() / 2, track_colour)
        knob_r = self.TRACK_H / 2 - 2
        knob_x = track.right() - self.TRACK_H / 2 if on else track.left() + self.TRACK_H / 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.WINDOW if on else theme.TEXT_DIM))
        painter.drawEllipse(QPointF(knob_x, cy), knob_r, knob_r)
        painter.setPen(QColor(theme.TEXT if hover else theme.TEXT_DIM))
        painter.drawText(QRectF(track.right() + 6, 0, self.width(), self.height()),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         "active" if on else "off")


class RuleDeleteButton(QAbstractButton):
    """A small, quiet × beside a rule that is off: deletes the rule for good. Drawn like the
    star bar's ×, dim until hovered; takes focus only by Tab."""

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setToolTip("Delete this rule: it is never sent again (cannot be undone)")

    def sizeHint(self):
        return QSize(18, max(18, self.fontMetrics().height()))

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(theme.TEXT if self.underMouse() or self.hasFocus()
                              else theme.TEXT_DIM))
        painter.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, "×")


class SummaryButton(QAbstractButton):
    """A quiet one-line text button: dim text, light on hover or Tab focus, with an arrow
    that shows whether what it opens is open. Takes focus only by Tab."""

    def __init__(self):
        super().__init__()
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    def _label(self) -> str:
        return ("▾ " if self.isChecked() else "▸ ") + self.text()

    def sizeHint(self):
        metrics = self.fontMetrics()
        return QSize(metrics.horizontalAdvance(self._label()) + 4, max(20, metrics.height()))

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setPen(QColor(theme.TEXT if self.underMouse() or self.hasFocus()
                              else theme.TEXT_DIM))
        painter.drawText(QRectF(self.rect()),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         self._label())


APPLIES_SUMMARY = memory.APPLIES_WORDS


class AppliesTo(QWidget):
    """Where a reason applies (T-19 U8, Lucas 2026-12-08): one collapsed line ("Applies to:
    folder + preset") that opens to two ticks, "This folder" and "Preset: NAME". Both ticked by
    default; the last tick cannot be taken off. value(): 'both', 'folder' or 'preset' (see
    photocull.memory.rules). Plain memory makes a folder rule for both and folder only and a
    preset rule for preset only, as the dropdown's "This folder" and "Preset" did. changed:
    the value after a tick click (U9: the bar saves it at once or marks it unsaved)."""

    changed = Signal(str)

    def __init__(self):
        super().__init__()
        self.summary = SummaryButton()
        self.summary.toggled.connect(self._open)
        self.folder = QCheckBox("This folder")
        self.preset = QCheckBox("Preset")
        for tick in (self.folder, self.preset):
            tick.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # rating keys stay where they were
            tick.setCursor(Qt.CursorShape.PointingHandCursor)
            tick.setChecked(True)
            tick.clicked.connect(lambda on, t=tick: self._ticked(t, on))
            tick.hide()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(theme.SPACE * 2)
        row.addWidget(self.summary)
        row.addWidget(self.folder)
        row.addWidget(self.preset)
        row.addStretch(1)
        self._update_summary()

    def value(self) -> str:
        if self.folder.isChecked() and self.preset.isChecked():
            return "both"
        return "folder" if self.folder.isChecked() else "preset"

    def show_for(self, preset_name: str | None, value: str | None, collapse: bool) -> None:
        """Ticked as saved (both when nothing is); collapse for a newly shown correction."""
        value = value or "both"
        self.preset.setText(f"Preset: {preset_name}" if preset_name else "Preset")
        self.folder.setChecked(value in ("both", "folder"))
        self.preset.setChecked(value in ("both", "preset"))
        if collapse:
            self.summary.setChecked(False)
        self._update_summary()
        self.setVisible(bool(preset_name))

    def _open(self, on: bool) -> None:
        self.folder.setVisible(on)
        self.preset.setVisible(on)
        self.summary.updateGeometry()

    def _ticked(self, tick: QCheckBox, on: bool) -> None:
        if not on and not (self.folder.isChecked() or self.preset.isChecked()):
            tick.setChecked(True)  # at least one stays ticked
            return
        self._update_summary()
        self.changed.emit(self.value())

    def set_ticks_enabled(self, on: bool) -> None:
        """Greyed while "Not this time" is on (U9, review X2): nothing is learned then."""
        self.folder.setEnabled(on)
        self.preset.setEnabled(on)

    def _update_summary(self) -> None:
        self.summary.setText(f"Applies to: {APPLIES_SUMMARY[self.value()]}")
        self.summary.updateGeometry()
        self.summary.update()


class CorrectionBar(QWidget):
    """Shown when the user changes a rating: away from the model's stars, or again after an
    earlier change (back to the model's stars too). An optional reason becomes this change's
    rule for later photos; "Not this time" (one-off) switches it off. Under it, every rating
    change of the photo that has a reason, newest first, each with a switch for its own rule
    and, while that rule is off, a small × to delete it. Without a current change only the
    listed changes show."""

    reason_entered = Signal(str, str)  # reason, where it applies ('both', 'folder', 'preset')
    applies_changed = Signal(str)  # a tick change for the saved reason (U9)
    rule_deleted = Signal(int)  # a change's correction ID
    one_off_changed = Signal(bool)
    rule_switched = Signal(int, bool)  # an earlier change's correction ID, on
    PLACEHOLDER = "Why? Optional. Enter saves it as a rule for later photos"
    UNSAVED = "Not saved: Enter saves"  # a tick changed beside text not saved yet (U9)

    def __init__(self):
        super().__init__()
        self.reason = QLineEdit()
        self.reason.setPlaceholderText(self.PLACEHOLDER)
        self.reason.setMaxLength(300)
        self.reason.returnPressed.connect(self._enter)
        self.reason.textChanged.connect(self._show_unsaved)
        self.applies = AppliesTo()  # shown only when the folder has a preset
        self.applies.changed.connect(self._ticked)
        self.one_off = Toggle("Not this time")
        self.one_off.setToolTip("Keep this rating, but learn nothing from it")
        self.one_off.toggled.connect(self._one_off)
        self.saved = QLabel("")
        self.saved.setObjectName("correctionSaved")
        self.saved.setStyleSheet(f"color: {theme.TEXT_DIM};")
        self.history = QWidget()
        self.history.setObjectName("correctionHistory")
        self._history_grid = QGridLayout(self.history)
        self._history_grid.setContentsMargins(0, 0, 0, 0)
        self._history_grid.setHorizontalSpacing(theme.SPACE + theme.SPACE // 2)
        self._history_grid.setVerticalSpacing(2)
        self._history_grid.setColumnStretch(2, 1)
        self._lines: list[str] = []
        self.rule_switches: dict[int, RuleSwitch] = {}  # correction ID -> its line's switch
        self.rule_deletes: dict[int, RuleDeleteButton] = {}  # correction ID -> its line's ×
        self._current: int | None = None
        self._saved_reason: str | None = None  # of the current change, as stored
        self._saved_applies = "both"
        self._status = ""  # status_text of the current change
        self._shown: tuple | None = None  # the current change on display
        self._shown_history: tuple | None = None
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(theme.SPACE)
        row.addWidget(self.reason, 1)
        row.addWidget(self.one_off)
        row.addWidget(self.saved)
        column = QVBoxLayout(self)
        column.setContentsMargins(theme.SPACE // 2, 0, theme.SPACE // 2, theme.SPACE // 2)
        column.setSpacing(theme.SPACE // 2)
        column.addLayout(row)
        column.addWidget(self.applies)
        column.addWidget(self.history)
        self.hide()

    def history_lines(self) -> list[str]:
        """The history as plain text, one line per change, newest first."""
        return list(self._lines)

    def show_for(self, state: dict | None, history: list[dict] | None = None) -> None:
        """state: the frame's current correction (memory.correction) or None. history: the
        photo's changes (memory.photo_history), newest first; only those with a reason are
        listed (a deleted rule's change has none)."""
        history = [c for c in (history or []) if c["text"]]
        if state is None:
            self._shown = self._current = self._saved_reason = None
            for widget in (self.reason, self.applies, self.one_off, self.saved):
                widget.hide()
            self._show_history(history)
            self.setVisible(bool(history))
            return
        for widget in (self.reason, self.one_off, self.saved):
            widget.show()
        self._current = state["id"]
        shown = (state["id"], state["rule_id"], state["rule_version"], state["state"],
                 state["scope"], state["applies_to"])
        if shown != self._shown:  # unchanged: keep what the user is typing (frequent refresh)
            new_change = self._shown is None or self._shown[0] != state["id"]
            # the × just deleted the change's rule or kept draft (its last event)
            just_deleted = (state["state"] == "deleted"
                            and state["events"][-1]["kind"] == "deleted")
            self._shown = shown
            off = state["state"] == "off"  # one-off, or a rule 'removed' (2026-12-07 stores)
            self.one_off.blockSignals(True)
            self.one_off.setChecked(off)
            self.one_off.blockSignals(False)
            self._saved_reason = state["reason"]
            self._saved_applies = state["applies_to"] or "both"
            self._status = status_text(state)
            applies = state["applies_to"]
            if not new_change and state["text"] is None and not just_deleted:
                applies = self.applies.value()  # no text to hold a tick: keep it (U10);
            # a rule deleted just now starts the ticks afresh (both)
            self.applies.show_for(state["preset_name"], applies, collapse=new_change)
            self.applies.set_ticks_enabled(not off)
            self.reason.setText(state["reason"] or "")
            self.reason.setEnabled(not off)
            self._show_unsaved()
        self._show_history(history)
        self.show()

    def _show_history(self, history: list[dict]) -> None:
        shown = tuple((c["id"], c["text"], c["state"]) for c in history)
        if shown != self._shown_history:
            self._shown_history = shown
            self._fill_history(history)
        self.history.setVisible(bool(history))

    def _fill_history(self, history: list[dict]) -> None:
        grid = self._history_grid
        while grid.count():
            widget = grid.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self._lines = [history_line_text(c) for c in history]
        self.rule_switches, self.rule_deletes = {}, {}
        for row, c in enumerate(history):
            when = QLabel(_local_time(c["created_at"]))
            change = QLabel(change_text(c))
            reason = QLabel(c["text"] or "no reason")
            reason.setWordWrap(True)
            for label in (when, change, reason):
                label.setObjectName("historyText")
                label.setTextFormat(Qt.TextFormat.PlainText)
            if not c["text"]:
                reason.setObjectName("historyDim")
            grid.addWidget(when, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(change, row, 1, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(reason, row, 2, Qt.AlignmentFlag.AlignTop)
            if has_rule_switch(c):
                switch = RuleSwitch(c["state"] == "active")
                switch.clicked.connect(lambda on, cid=c["id"]: self._switch(cid, on))
                self.rule_switches[c["id"]] = switch
                grid.addWidget(switch, row, 3, Qt.AlignmentFlag.AlignTop)
                if c["state"] == "off":
                    delete = RuleDeleteButton()
                    delete.clicked.connect(lambda _=False, cid=c["id"]: self.rule_deleted.emit(cid))
                    self.rule_deletes[c["id"]] = delete
                    grid.addWidget(delete, row, 4, Qt.AlignmentFlag.AlignTop)
            elif c["state"]:
                state = QLabel(c["state"])
                state.setObjectName("historyDim")
                state.setIndent(RuleSwitch.TRACK_W + 8)
                grid.addWidget(state, row, 3, Qt.AlignmentFlag.AlignTop)

    def _switch(self, correction_id: int, on: bool):
        if correction_id == self._current:
            self.one_off.setChecked(not on)  # the current change: the same as "Not this time"
        else:
            self.rule_switched.emit(correction_id, on)

    def _enter(self):
        if self.reason.text().strip():
            self.reason_entered.emit(self.reason.text(), self.applies.value())
        elif self._saved_reason and self.unsaved():  # an empty box stands for the saved
            self.reason_entered.emit(self._saved_reason, self.applies.value())  # reason (U10)

    def _shows_saved_reason(self) -> bool:
        """The box holds exactly the saved reason, or nothing, which stands for it (U10,
        review Y1): Enter on an empty box never deletes the reason. Any other text, the saved
        reason with a space added included, is an edit, as in T-8 (U11, K1)."""
        text = self.reason.text()
        return bool(self._saved_reason) and (not text.strip() or text == self._saved_reason)

    def _ticked(self, value: str):
        """A tick click: saved at once when the box shows the saved reason (U9, review X1;
        U10: or is empty); otherwise it goes with the text when Enter saves it, and the bar
        says so. See the state table in the U10 evidence."""
        if value != self._saved_applies and self._shows_saved_reason():
            self.applies_changed.emit(value)
        self._show_unsaved()

    def unsaved(self) -> bool:
        """A tick differs from the stored one and waits for Enter: with the text in the box, or
        with an empty box standing for the saved reason (U10)."""
        return (self._current is not None and self.applies.value() != self._saved_applies
                and bool(self.reason.text().strip() or self._saved_reason))

    def _show_unsaved(self, _text: str = ""):
        self.saved.setText(self.UNSAVED if self.unsaved() else self._status)

    def _one_off(self, on: bool):
        self.reason.setEnabled(not on)
        self.applies.set_ticks_enabled(not on)
        self.one_off_changed.emit(on)


def status_text(state: dict) -> str:
    """What happened to the correction's rule, in a few words. A rule 'removed' in a store of
    2026-12-07 is off and reads as "Not this time" (U10)."""
    if state["state"] == "off":
        return "Not this time: rule off" if state["rule_id"] else "Not this time"
    if state["state"] == "active":
        return "Rule updated" if state["rule_version"] > 1 else "Saved as a rule"
    return ""


def mismatch_box(parent, text: str, remaining: int) -> tuple[QMessageBox, QCheckBox | None]:
    """The warning for a photo whose files say 0 while the app holds a rating: Apply (the
    default button) and Skip (closing it is Skip), and a tick to use the answer for the
    remaining photos when any are left (None when none are)."""
    box = QMessageBox(QMessageBox.Icon.Warning, "File and app disagree", text, parent=parent)
    apply = box.addButton("Apply", QMessageBox.ButtonRole.AcceptRole)
    skip = box.addButton("Skip", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(apply)
    box.setEscapeButton(skip)
    check = None
    if remaining:
        check = QCheckBox(f"Use this decision for all remaining ({remaining})")
        box.setCheckBox(check)
    return box, check


def ask_mismatch(parent, text: str, remaining: int) -> tuple[bool, bool]:
    """Shows the warning; returns (apply, use the answer for all remaining)."""
    box, check = mismatch_box(parent, text, remaining)
    box.exec()
    clicked = box.clickedButton()
    apply = clicked is not None and clicked.text() == "Apply"
    return apply, check is not None and check.isChecked()


class ViewerPane(QWidget):
    """The single-image pane: large image; under it file info, the rating bar and auto-advance."""

    rated = Signal(int)
    EMPTY_TEXT = "Open a folder (Ctrl+O). Keys 1-5 rate, 0, ` or Backspace clears."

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
        self.correction = CorrectionBar()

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
        layout.addWidget(self.correction)

    def show_frame(self, frame: Frame, info: RatingInfo | None,
                   answer: dict | None = None, ok_answer: dict | None = None) -> None:
        """answer: the model's latest answer, shown as text; ok_answer: its latest successful
        one (the faded stars, which "Apply model stars" writes); default answer if ok."""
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
        if ok_answer is None and answer and answer.get("status") == "ok":
            ok_answer = answer
        suggestion = ok_answer["stars"] if ok_answer else 0
        self.rating_bar.set_rating(rating, suggestion if rating == 0 else 0)
        self.rating_bar.setEnabled(True)
        # Once the user has rated the frame the model's view stays readable but dimmed.
        colour = theme.TEXT_DIM if rating != 0 else theme.TEXT
        self.model_view.setStyleSheet(f"color: {colour}; padding: 0 {theme.SPACE // 2}px;")
        self.model_view.setText(model_view_text(answer, dim=rating != 0))

    def clear(self) -> None:
        """No current frame: no image, no file info, rating bar off."""
        self.image.set_image(None)
        self.info.setText(self.EMPTY_TEXT)
        self.rating_bar.set_rating(0)
        self.rating_bar.setEnabled(False)
        self.model_view.setText("")
        self.correction.hide()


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
        self.ok_answers: dict[str, dict] = {}  # stem -> its latest successful answer, any file
        self._answers_loaded = False  # the background answer lookup of the folder has finished
        self.source_hashes: dict[str, str] = {}  # stem -> hash of the preview source file
        self.frame_hashes: dict[str, list[str]] = {}  # stem -> all its files, source first
        self._saved_corrections: dict[str, dict] = {}  # stem -> latest correction in the store
        self._answers_generation = 0

        self.grid = ThumbnailGrid(self.model)
        self.grid.selectionModel().currentChanged.connect(self._on_current_changed)
        self.model.dataChanged.connect(lambda *_: self._update_info())
        self.model.ratings_loaded.connect(self._on_ratings_loaded)
        self._opened_stem: str | None = None

        self.viewer = ViewerPane()
        self.viewer.rated.connect(self.rate_current)
        self.viewer.correction.reason_entered.connect(self._save_reason)
        self.viewer.correction.one_off_changed.connect(self._set_one_off)
        self.viewer.correction.applies_changed.connect(self._set_applies)
        self.viewer.correction.rule_switched.connect(self._switch_rule)
        self.viewer.correction.rule_deleted.connect(self._delete_rule)
        self.folder: Path | None = None
        self.corrections: dict[str, int] = {}  # stem -> the correction the bar shows
        self.view = self.viewer.image

        splitter = QSplitter()
        splitter.addWidget(self.grid)
        splitter.addWidget(self.viewer)
        splitter.setSizes([700, 700])
        splitter.setChildrenCollapsible(False)
        splitter.setContentsMargins(theme.SPACE, theme.SPACE, theme.SPACE, theme.SPACE)
        self.setCentralWidget(splitter)

        self.open_action = QAction("Open folder…", self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.triggered.connect(self.choose_folder)
        toolbar = self.addToolBar("Main")
        toolbar.setMovable(False)
        toolbar.addAction(self.open_action)
        toolbar.addSeparator()
        toolbar.addWidget(QLabel("Sort"))
        self.sort_key = PopupComboBox()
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
        toolbar.addSeparator()
        self.apply_action = QAction("Apply model stars", self)
        self.apply_action.setToolTip("Give every photo you have not rated the model's stars, "
                                     "written to the files like your own ratings")
        self.apply_action.triggered.connect(lambda: self.apply_model_stars())
        self.apply_action.setEnabled(False)  # until a folder's ratings and answers are loaded
        toolbar.addAction(self.apply_action)
        for value in range(6):
            action = QAction("Clear rating" if value == 0 else f"Rate {value}", self)
            if value == 0:  # ` sits next to 1-5, so one hand can rate and clear; Backspace too
                # (a text field with focus keeps Backspace for its own editing)
                action.setShortcuts([QKeySequence("0"), QKeySequence("`"),
                                     QKeySequence(Qt.Key.Key_Backspace)])
            else:
                action.setShortcut(QKeySequence(str(value)))
            action.triggered.connect(lambda _=False, v=value: self.rate_selected(v))
            self.addAction(action)
        reload_action = QAction("Reload model answers", self)
        reload_action.setShortcut(QKeySequence("F5"))
        reload_action.triggered.connect(self.load_answers)
        self.addAction(reload_action)
        self._add_run_panel()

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
        self.folder = folder
        self.corrections = {}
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
        self._update_apply()
        self._opened_stem = None
        if frames:
            self.grid.setCurrentIndex(self.model.index(0))
            self._opened_stem = frames[0].stem
            self.grid.setFocus()
        self.run_panel.folder_opened()

    def load_answers(self):
        """Look up the model's answers for the open folder in the background (F5 reloads)."""
        if self.store is None:
            self.store = Store()
        self._answers_generation += 1
        self._answers_loaded = False
        self._update_apply()
        self.answers, self.source_hashes, self.frame_hashes = {}, {}, {}
        self.ok_answers = {}
        self._saved_corrections = {}
        self.model.suggestions = {}
        self.model.refused = set()
        self.model.pool.start(_AnswersJob(self._signals, self._answers_generation,
                                          list(self.model.frames), self.store))

    def _on_answers(self, generation, answers, ok_answers, hashes, corrections):
        if generation != self._answers_generation:
            return
        # Frames rated before this arrived were looked up then (_look_up); keep those.
        self.answers = answers | self.answers
        # A frame already looked up here (it has hashes) keeps that lookup, even when it found
        # no successful answer: this job's older reading must not bring back stale stars.
        self.ok_answers = ({stem: a for stem, a in ok_answers.items()
                            if stem not in self.frame_hashes} | self.ok_answers)
        self.frame_hashes = hashes | self.frame_hashes
        self.source_hashes = {stem: order[0] for stem, order in self.frame_hashes.items()}
        self._saved_corrections = corrections
        self._restore_corrections()
        self.model.suggestions = {stem: a["stars"] for stem, a in self.ok_answers.items()}
        self.model.refused = {stem for stem, a in self.answers.items() if a["status"] == "refused"}
        self._answers_loaded = True
        self._update_apply()
        if self.model.frames:
            self.model.dataChanged.emit(self.model.index(0),
                                        self.model.index(len(self.model.frames) - 1))
        self._update_info()

    def _restore_corrections(self):
        """After reopening: a frame whose rating is still the one its latest correction
        recorded shows that correction again (reason, rule, one-off)."""
        for stem, saved in self._saved_corrections.items():
            info = self.model.ratings.get(stem)
            if stem not in self.corrections and info and info.rating == saved["user_stars"]:
                self.corrections[stem] = saved["id"]

    def _update_apply(self):
        """"Apply model stars" only once the folder's ratings and model answers are loaded:
        before that an unrated-looking photo may be one whose rating is still being read."""
        running = getattr(self, "run_panel", None) is not None and self.run_panel.busy
        self.apply_action.setEnabled(self.model.ratings_complete and self._answers_loaded
                                     and not running)

    def _on_ratings_loaded(self):
        self._update_apply()
        self._restore_corrections()
        self._update_info()
        self._go_to_first_after_rating_sort()

    def _go_to_first_after_rating_sort(self):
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

    def _selected_frames(self) -> list[Frame]:
        """Every selected frame (the current one when nothing is selected)."""
        rows = sorted({i.row() for i in self.grid.selectionModel().selectedIndexes()})
        if not rows and self.grid.currentIndex().isValid():
            rows = [self.grid.currentIndex().row()]
        return [self.model.frames[row] for row in rows]

    def _current_frames(self) -> list[Frame]:
        current = self.grid.currentIndex()
        return [self.model.frames[current.row()]] if current.isValid() else []

    def rate_selected(self, rating: int):
        """Keys: rate every selected frame (the current one when nothing is selected)."""
        self._rate(self._selected_frames(), rating)

    def rate_current(self, rating: int):
        """Star bar: rate only the frame shown above it, whatever else is selected."""
        self._rate(self._current_frames(), rating)

    def _rate(self, frames: list[Frame], rating: int):
        """Rate the frames. rating 0 is Clear (Lucas, final spec 2026-12-08): it acts only on
        frames the user has rated; each shows the faded model stars again (file unrated), is a
        change like any other, and the photo's earlier rules are switched off. A rating still
        being read in the background is read now, so a rated frame is never taken for unrated.
        When the app cannot record a rating, the files get their previous rating back."""
        model = self.model
        previous = {}
        for frame in frames:
            info = model.ensure_rating(model.row_of(frame.stem))
            if info is not None:
                previous[frame.stem] = info.rating
        if rating == 0:
            frames = [f for f in frames if previous.get(f.stem, 0) != 0]
        if not frames:
            return
        next_stem = None  # auto-advance target: the frame after the rated one, before re-sorting
        row = model.row_of(frames[0].stem)
        if self.viewer.auto_advance.isChecked() and len(frames) == 1 and row + 1 < len(model.frames):
            next_stem = model.frames[row + 1].stem
        errors, corrected, rules_off = [], set(), 0
        for frame in frames:
            row = model.row_of(frame.stem)
            before = previous.get(frame.stem)
            try:
                model.set_rating(row, rating, resort=False)
            except Exception as exc:  # noqa: BLE001 - report every failure, keep rating the others
                errors.append(f"{frame.stem}: {exc}")
                continue
            try:
                changed, off = self._record(frame, rating, before)
            except Exception as exc:  # noqa: BLE001 - nothing was recorded: undo the file write
                errors.append(self._put_back(row, before, exc))
                continue
            rules_off += off
            if changed:
                corrected.add(frame.stem)
        model.resort()
        self._update_info()  # the correction bar needs the corrections recorded above
        current = self.grid.currentIndex()
        if errors:
            QMessageBox.warning(self, "Rating not written", "\n".join(errors[:20]))
        else:
            if rating == 0:
                done = f"Cleared {len(frames)} frame(s)"
                if rules_off:
                    done += "; their earlier rules are off"
            else:
                done = f"Rated {len(frames)} frame(s): {rating}"
            self.statusBar().showMessage(done, 3000)
            if len(frames) == 1 and frames[0].stem in corrected:
                # differs from the model: show that frame so a reason can be typed for it
                current = model.index(model.row_of(frames[0].stem))
                self.grid.setCurrentIndex(current)
                answer = self.answers.get(frames[0].stem)
                if rating == 0:
                    done = "Cleared the rating" + (", earlier rules off" if rules_off else "")
                else:
                    what = ("back to the model's stars" if answer and answer["stars"] == rating
                            else "unlike the model")
                    done = f"Rated {rating}, {what}"
                if next_stem is not None:  # auto-advance waits; arrows move on
                    self.statusBar().showMessage(
                        f"{done}. Type why, or move on with the arrow keys", 6000)
                else:
                    self.statusBar().showMessage(f"{done}. Type why if you like", 4000)
            elif next_stem is not None:  # (agrees or no model answer)
                current = model.index(model.row_of(next_stem))
                self.grid.setCurrentIndex(current)
        if current.isValid():
            self.grid.scrollTo(current)

    def _look_up(self, frame: Frame) -> None:
        """A frame whose hashes and answer are still loading is looked up now."""
        if self.store is None:
            self.store = Store()
        if frame.stem not in self.frame_hashes:
            order = frame_hashes(self.store, frame)
            self.frame_hashes[frame.stem] = order
            self.source_hashes[frame.stem] = order[0]
            row = self.store.latest_assessment(order)
            if row is not None:  # shown from now on, so the correction cites what is shown
                self.answers[frame.stem] = dict(row)
            row = self.store.latest_ok_assessment(order)
            if row is not None:
                self.ok_answers[frame.stem] = dict(row)

    def _record(self, frame: Frame, rating: int, previous: int | None = None) -> tuple[bool, int]:
        """Store the app rating and, when it is a change against the answer shown, the
        correction; for Clear also switch the photo's earlier rules off (all files of its
        frame). One transaction: all of it is recorded, or nothing (then this raises). A frame
        whose answer is still loading is looked up now, so nothing is skipped. The same rating
        again is no change: nothing new is recorded. Returns (the frame has a correction, the
        number of rules switched off)."""
        if previous is not None and rating == previous:
            return frame.stem in self.corrections, 0
        self._look_up(frame)
        hashes = self.frame_hashes[frame.stem]
        answer = self.answers.get(frame.stem)
        shown = answer["id"] if answer is not None and answer["status"] == "ok" else None
        correction, off = None, []
        with self.store.transaction():
            self.store.record_rating(hashes[0], rating, "app")
            if shown is not None or (rating == 0 and previous):
                correction = memory.record_correction(
                    self.store, source_hash=hashes[0], folder=self.folder, file=frame.stem,
                    user_stars=rating, assessment_id=shown, previous=previous,
                    frame_hashes=hashes)
            if rating == 0:  # Clear: the photo's earlier rules off (each can go on again)
                off = memory.switch_off_rules(self.store, hashes, keep=correction)
        if correction is None:
            self.corrections.pop(frame.stem, None)
            return False, len(off)
        self.corrections[frame.stem] = correction
        return True, len(off)

    def _put_back(self, row: int, previous: int | None, exc: Exception) -> str:
        """The app could not record a rating just written: write the previous one back, so the
        files and the app agree and the action can simply be tried again. Returns the message."""
        stem = self.model.frames[row].stem
        if previous is None:
            return f"{stem}: rating written, but not recorded in the app: {exc}"
        try:
            self.model.set_rating(row, previous, resort=False)
        except Exception as undo:  # noqa: BLE001 - both are reported
            return (f"{stem}: rating written, but not recorded in the app: {exc}; "
                    f"writing the previous rating back failed: {undo}")
        return f"{stem}: rating not changed; the app could not record it: {exc}"

    def _delete_rule(self, correction_id: int):
        """The × on a history line whose rule is off: the rule is deleted for good (it stays in
        the records) and the line goes."""
        if self.store is None:
            return
        if memory.delete_rule(self.store, correction_id):
            self.statusBar().showMessage("Rule deleted; it is never sent again", 4000)
        self._update_info()
        self.grid.setFocus()

    def apply_model_stars(self):
        """Toolbar: every frame of the folder without a user rating that has a successful model
        answer gets the model's stars as its rating, written to its files like a rating set by
        hand (then drawn opaque). Rated frames are untouched; no correction or history is
        recorded. Asks once, with the count, before writing.

        Unrated means: its rating has been read, all its files agree on 0, and the app holds no
        rating of its own for it; each file is read again just before writing. The stars are
        the latest successful answer of any of its files. Nothing happens while the folder's
        ratings or answers are still loading.

        Then, for each frame whose files agree on 0 while the app holds a rating above 0
        (another program reset the file), a warning names it with both ratings and offers
        Apply or Skip, with a tick to use the answer for all remaining ones. Apply writes the
        model's stars exactly as above; Skip leaves the frame as it is. Rules are untouched.
        With no unrated frames the first question is not asked. The status bar gives the total
        written."""
        model = self.model
        if not (model.ratings_complete and self._answers_loaded):
            self.statusBar().showMessage("Ratings and model answers are still loading", 4000)
            return
        if self.store is None:
            self.store = Store()

        def files_say_zero(frame: Frame) -> bool:
            info = model.ratings.get(frame.stem)
            return (info is not None and info.consistent and info.rating == 0
                    and frame.stem in self.frame_hashes)

        todo, mismatched = [], []
        for f in model.frames:
            if f.stem not in self.ok_answers or not files_say_zero(f):
                continue
            stars = self.ok_answers[f.stem]["stars"]
            in_app = self.store.app_rating(self.frame_hashes[f.stem])
            if in_app:
                mismatched.append((f, stars, in_app))
            else:
                todo.append((f, stars))
        if not todo and not mismatched:
            self.statusBar().showMessage("No unrated photos with a model answer", 4000)
            return
        if todo:
            answer = QMessageBox.question(
                self, "Apply model stars",
                f"Write the model's stars to {len(todo)} unrated photos?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        errors, applied = [], 0
        for frame, stars in todo:
            applied += self._write_model_stars(frame, stars, errors)
        decision = None  # set once "use this decision for all remaining" is ticked
        for i, (frame, stars, in_app) in enumerate(mismatched):
            apply = decision
            if apply is None:
                apply, for_all = ask_mismatch(
                    self, f"{frame.stem}: your rating in the app is {in_app} but the file "
                    f"says 0. Write the model's {stars} stars?", len(mismatched) - i - 1)
                if for_all:
                    decision = apply
            if apply:
                applied += self._write_model_stars(frame, stars, errors)
        model.resort()
        self._update_info()
        if errors:
            QMessageBox.warning(self, "Rating not written", "\n".join(errors[:20]))
        else:
            self.statusBar().showMessage(f"Applied model stars to {applied} photos", 4000)

    def _write_model_stars(self, frame: Frame, stars: int, errors: list[str]) -> int:
        """Writes the model's stars as the frame's rating to its files and the app copy, if
        its files still agree on 0 when read again now; 1 when done, else 0 (a failure is
        added to errors)."""
        try:
            info = read_rating(frame)  # as it is now, not as it was when asked
            if info.rating != 0 or not info.consistent:
                return 0
            self.model.set_rating(self.model.row_of(frame.stem), stars, resort=False)
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            errors.append(f"{frame.stem}: {exc}")
            return 0
        self.corrections.pop(frame.stem, None)  # an earlier change is no longer current
        try:
            self.store.record_rating(self.source_hashes[frame.stem], stars, "app")
        except Exception as exc:  # noqa: BLE001 - the file has the rating; say what is missing
            errors.append(f"{frame.stem}: rating written, but not recorded in the app: {exc}")
            return 0
        return 1

    def _current_correction(self) -> int | None:
        index = self.grid.currentIndex()
        if not index.isValid():
            return None
        return self.corrections.get(self.model.frames[index.row()].stem)

    def _save_reason(self, reason: str, applies_to: str):
        correction = self._current_correction()
        if correction is None or self.store is None:
            return
        state = memory.correction(self.store, correction)
        if not (state["state"] == "active" and reason == state["reason"]
                and state["applies_to"] == applies_to):  # Enter again on the saved reason
            memory.add_reason(self.store, correction, reason, scope=applies_to)  # writes nothing
        text = status_text(memory.correction(self.store, correction))
        self.statusBar().showMessage(f"{text}; it is sent with later photos", 4000)
        self._update_info()
        self.grid.setFocus()

    def _set_applies(self, applies_to: str):
        """A tick changed for the saved reason: the reason takes it, no second wording (U9)."""
        correction = self._current_correction()
        if correction is None or self.store is None:
            return
        if memory.set_applies_to(self.store, correction, applies_to) is not None:
            self.statusBar().showMessage(
                f"Applies to: {memory.APPLIES_WORDS[applies_to]}; saved", 4000)
        self._update_info()

    def _set_one_off(self, on: bool):
        correction = self._current_correction()
        if correction is None or self.store is None:
            return
        bar = self.viewer.correction
        if on:  # a reason typed but not saved is kept, and used if the one-off is undone
            memory.mark_one_off(self.store, correction, draft=bar.reason.text(),
                                scope=bar.applies.value())
            self.statusBar().showMessage("Not this time: rule off", 4000)
        else:
            if memory.clear_one_off(self.store, correction) is not None:
                self.statusBar().showMessage("Rule on again; it is sent with later photos", 4000)
        self._update_info()

    def _switch_rule(self, correction_id: int, on: bool):
        """A switch on an earlier change's history line: its rule off ("not this time" for
        that change) or on again; the same append-only events as the current change's."""
        if self.store is None:
            return
        if on:
            if memory.clear_one_off(self.store, correction_id) is not None:
                self.statusBar().showMessage("Rule on again; it is sent with later photos", 4000)
        else:
            memory.mark_one_off(self.store, correction_id)
            self.statusBar().showMessage("Rule off; it is no longer sent", 4000)
        self._update_info()
        self.grid.setFocus()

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
                               self.answers.get(frame.stem), self.ok_answers.get(frame.stem))
        correction = self.corrections.get(frame.stem)
        hashes = self.frame_hashes.get(frame.stem)
        if correction is not None:
            state = memory.correction(self.store, correction, hashes=hashes)
            history = state["history"]
        else:
            state = None
            history = (memory.photo_history(self.store, hashes)
                       if hashes and self.store is not None else [])
        self.viewer.correction.show_for(state, history)

    # ---- rating from the window (photocull.ui.run_panel) ----

    def _add_run_panel(self):
        """The second toolbar row: model, memory, preset, Memory… and Rate folder."""
        self.run_panel = RunPanel(self)
        self.addToolBarBreak()
        self.addToolBar(self.run_panel.toolbar)

    def refresh_answers(self, stems):
        """Show the latest model answers of these frames while a run stores them, without
        emptying the others first as load_answers (F5) does; selection and scroll stay."""
        if self.store is None:
            return
        for stem in stems:
            row = self.model.row_of(stem)
            if row is None:
                continue
            order = self.frame_hashes.get(stem)
            if order is None:
                try:
                    order = frame_hashes(self.store, self.model.frames[row])
                except Exception:  # noqa: BLE001, S112 - an unreadable file just has no answer
                    continue
                self.frame_hashes[stem] = order
                self.source_hashes[stem] = order[0]
            latest = self.store.latest_assessment(order)
            if latest is not None:
                self.answers[stem] = dict(latest)
            if latest is not None and latest["status"] == "refused":
                self.model.refused.add(stem)
            else:
                self.model.refused.discard(stem)
            ok = self.store.latest_ok_assessment(order)
            if ok is not None:
                self.ok_answers[stem] = dict(ok)
                self.model.suggestions[stem] = ok["stars"]
            else:  # a newer refusal: the older stars are no longer a suggestion
                self.ok_answers.pop(stem, None)
                self.model.suggestions.pop(stem, None)
            index = self.model.index(row)
            self.model.dataChanged.emit(index, index)  # the current frame's line follows

    def closeEvent(self, event):
        """While a rating run or compile goes on, ask before closing; yes stops it."""
        if not self.run_panel.confirm_close():
            event.ignore()
            return
        super().closeEvent(event)
