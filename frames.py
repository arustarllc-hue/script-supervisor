"""Frames from a video, with optional planted faults that have a known answer."""
import io
import subprocess
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageDraw, ImageFont

WIDTH, HEIGHT = 540, 960
KINDS = ("duplicate", "vanish", "caption_low", "blank")
# What the planted mistakes look like; the short names are kept so that old results can still be read.
LOOKS_LIKE = {"duplicate": "second copy of a piece", "vanish": "middle covered with what is beside it",
              "caption_low": "second caption too low", "blank": "black picture"}
JUMP_FPS, JUMP_SIZE, BLOCKS = 5, (108, 192), (6, 10)
# How much more a block changes than in the step before and after. Set on the two clean practice tales only: the lowest
# value tried (6, 8, 12, 16...) at which the quieter one, The Shade, lists nothing.
JUMP = 16
MOST = 0.75  # share of the blocks that change in a cut or fade
CAPTIONS = (0.62, 0.80)  # where our captions are, as a share of the height


@dataclass(frozen=True)
class Fault:
    kind: str
    start: float
    end: float

    def covers(self, t):
        return self.start <= t < self.end


def duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True)
    return float(out.stdout)


def _plant(img, kind):
    w, h = img.size
    img = img.copy()
    if kind == "duplicate":  # a piece of the middle of the picture appears twice
        piece = img.crop((int(w * .35), int(h * .40), int(w * .60), int(h * .55)))
        img.paste(piece, (int(w * .68), int(h * .22)))
    elif kind == "vanish":  # the middle is covered with what is beside it
        img.paste(img.crop((0, int(h * .35), int(w * .35), int(h * .60))), (int(w * .33), int(h * .35)))
    elif kind == "caption_low":  # the lower third slides under the phone's buttons
        band = img.crop((0, int(h * .62), w, int(h * .82)))
        img.paste(band, (0, int(h * .80)))
    elif kind == "blank":
        img.paste((0, 0, 0), (0, 0, w, h))
    else:
        raise ValueError(kind)
    return img


class Clip:
    def __init__(self, path, fault=None):
        self.path, self.fault, self.length = path, fault, duration(path)

    def frame(self, t):
        if not 0 <= t < self.length:
            raise ValueError(f"time must be from 0 to {self.length:.1f} seconds")
        # The last frame starts slightly before the end of the file.
        seek = min(t, self.length - 0.15)
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{seek:.3f}", "-i", self.path, "-frames:v", "1",
             "-vf", f"scale={WIDTH}:{HEIGHT}", "-f", "image2pipe", "-c:v", "png", "-"],
            capture_output=True, check=True).stdout
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if self.fault and self.fault.covers(t):
            img = _plant(img, self.fault.kind)
        return img

    def sheet(self, start, end, count):
        """Frames side by side, left to right in time."""
        times = [start + (end - start) * i / max(count - 1, 1) for i in range(count)]
        out = Image.new("RGB", (270 * count, 480))
        for i, t in enumerate(times):
            out.paste(self.frame(t).resize((270, 480)), (270 * i, 0))
        return out, times

    def pair(self, before, after):
        """Two large frames next to each other, labelled."""
        out = Image.new("RGB", (820, 760), "white")
        for x, label, t in ((0, "before", before), (415, "after", after)):
            ImageDraw.Draw(out).text((x + 140, 4), label, fill="black", font=ImageFont.load_default(28))
            out.paste(self.frame(t).resize((405, 720)), (x, 40))
        return out

    def _small_frames(self):
        """(time, picture) five times a second, with the planted fault in it."""
        w, h = JUMP_SIZE
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", self.path, "-vf", f"fps={JUMP_FPS},scale={w}:{h}", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        for n in range(len(raw) // (w * h * 3)):
            t = n / JUMP_FPS
            img = Image.frombytes("RGB", (w, h), raw[n * w * h * 3:(n + 1) * w * h * 3])
            yield t, _plant(img, self.fault.kind) if self.fault and self.fault.covers(t) else img

    def jumps(self, limit=10, skip_captions=False):
        """Ordinary code, no AI: times where part of the picture changes at once, and times where nearly all of it does.

        A time is the first frame after the change. Movement and fades change a block in several steps in a row,
        so a block only counts by how far it stands out from the step before and the step after.
        With skip_captions nothing inside the normal caption band counts, because captions change there all the time."""
        frames = list(self._small_frames())
        counted = BLOCKS[0] * BLOCKS[1]
        if skip_captions:
            w, h = JUMP_SIZE
            band = (0, round(h * CAPTIONS[0]), w, round(h * CAPTIONS[1]))
            counted -= BLOCKS[0] * 2  # the two rows of blocks that are, but for a sliver, inside the band
        steps = []
        for (_, a), (_, b) in zip(frames, frames[1:]):
            change = ImageChops.difference(a, b).convert("L")
            if skip_captions:
                change.paste(0, band)
            steps.append(change.resize(BLOCKS, Image.BOX).tobytes())
        none, partial, whole = bytes(BLOCKS[0] * BLOCKS[1]), [], []
        for i, step in enumerate(steps):
            before, after = steps[i - 1] if i else none, steps[i + 1] if i + 1 < len(steps) else none
            strength = sum(x for x in (d - max(b, a) for d, b, a in zip(step, before, after)) if x > JUMP)
            time = frames[i + 1][0]
            if sum(d > JUMP for d in step) >= MOST * counted:
                whole.append((sum(step), time))
            elif strength:
                partial.append((strength, time))
        return _strongest(partial, limit), _strongest(whole, limit)


def _strongest(found, limit):
    """Neighbours up to 0.4 s apart become one, at the time of the strongest."""
    groups = []
    for strength, time in found:
        if groups and time - groups[-1][-1][1] <= 0.41:
            groups[-1].append((strength, time))
        else:
            groups.append([(strength, time)])
    return sorted(time for _, time in sorted((max(g) for g in groups), reverse=True)[:limit])
