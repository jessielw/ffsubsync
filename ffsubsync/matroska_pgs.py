"""Read a PGS track's packets through the Matroska Cue index.

The EBML and Cue reading code is adapted from VideoForge's core/matroska.py.

Copyright (c) 2026 jessielw

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from typing import BinaryIO, Dict, Iterator, List, NamedTuple, Optional, Tuple
import zlib

_EBML, _DOC_TYPE, _SEGMENT = 0x1A45DFA3, 0x4282, 0x18538067
_SEEK_HEAD, _SEEK, _SEEK_ID, _SEEK_POSITION = 0x114D9B74, 0x4DBB, 0x53AB, 0x53AC
_INFO, _TIMESTAMP_SCALE = 0x1549A966, 0x2AD7B1
_TRACKS, _TRACK, _NUMBER, _UID, _TYPE, _CODEC = (
    0x1654AE6B,
    0xAE,
    0xD7,
    0x73C5,
    0x83,
    0x86,
)
_TRACK_SCALE, _CODEC_DELAY, _TRACK_OFFSET, _DEFAULT_DURATION = (
    0x23314F,
    0x56AA,
    0x537F,
    0x23E383,
)
_ENCODINGS, _ENCODING, _ORDER, _SCOPE, _ENCODING_TYPE = (
    0x6D80,
    0x6240,
    0x5031,
    0x5032,
    0x5033,
)
_COMPRESSION, _ALGO, _SETTINGS = 0x5034, 0x4254, 0x4255
_CUES, _CUE_POINT, _CUE_TIME, _CUE_POSITIONS = 0x1C53BB6B, 0xBB, 0xB3, 0xB7
_CUE_TRACK, _CUE_CLUSTER, _CUE_RELATIVE = 0xF7, 0xF1, 0xF0
_CLUSTER, _TIMESTAMP, _SIMPLE_BLOCK, _BLOCK_GROUP, _BLOCK = (
    0x1F43B675,
    0xE7,
    0xA3,
    0xA0,
    0xA1,
)
_BLOCK_DURATION = 0x9B
_TAGS, _TAG, _TARGETS, _TARGET_TRACK_UID = 0x1254C367, 0x7373, 0x63C0, 0x63C5
_SIMPLE_TAG, _TAG_NAME, _TAG_STRING = 0x67C8, 0x45A3, 0x4487
_VOID, _CRC = 0xEC, 0xBF
_SUBTITLE_TYPE, _PGS_CODEC = 0x11, b"S_HDMV/PGS"
_MAX_METADATA = 32 * 1024 * 1024
_MAX_BLOCK = 16 * 1024 * 1024
_BLOCK_READ = 16 * 1024
_READERS = 8  # Independent seeks hide the latency of a network share.


class MatroskaIndexError(ValueError):
    """The selected track needs to be read by the demuxer."""


class _Cue(NamedTuple):
    cluster: int
    relative: int
    time: int


# Presentation time and duration in seconds, decompressed payload size in bytes.
PgsPacket = Tuple[float, Optional[float], int]


def _uint(data: bytes) -> int:
    return int.from_bytes(data, "big")


def _vint(data: bytes, pos: int, keep_marker: bool = False) -> Tuple[int, int]:
    if pos >= len(data) or not data[pos]:
        raise MatroskaIndexError("invalid EBML integer")
    first = data[pos]
    width = 9 - first.bit_length()
    end = pos + width
    if end > len(data):
        raise MatroskaIndexError("truncated EBML integer")
    value = _uint(data[pos:end])
    return (value if keep_marker else value ^ (1 << (7 * width))), end


def _header(data: bytes, pos: int = 0) -> Tuple[int, Optional[int], int]:
    element, size_start = _vint(data, pos, keep_marker=True)
    size, start = _vint(data, size_start)
    unknown = size == (1 << (7 * (start - size_start))) - 1
    return element, None if unknown else size, start


def _children(data: bytes) -> Iterator[Tuple[int, bytes]]:
    pos = 0
    while pos < len(data):
        element, size, start = _header(data, pos)
        if size is None or start + size > len(data):
            raise MatroskaIndexError("invalid EBML child size")
        pos = start + size
        yield element, data[start:pos]


def _at(file: BinaryIO, pos: int, limit: int) -> Tuple[int, int, int]:
    if not 0 <= pos < limit:
        raise MatroskaIndexError("EBML position outside its parent")
    file.seek(pos)
    element, size, offset = _header(file.read(min(12, limit - pos)))
    start = pos + offset
    end = limit if size is None else start + size
    if end > limit or (size is None and element != _SEGMENT):
        raise MatroskaIndexError("unsupported EBML element size")
    return element, start, end


def _read(file: BinaryIO, start: int, size: int, maximum: int) -> bytes:
    if size > maximum:
        raise MatroskaIndexError("EBML element exceeds the index reader's size limit")
    file.seek(start)
    data = file.read(size)
    if len(data) != size:
        raise MatroskaIndexError("truncated EBML element")
    return data


def _metadata(file: BinaryIO, segment: int, end: int) -> Dict[int, bytes]:
    wanted = {_INFO, _TRACKS, _CUES, _TAGS}
    found: Dict[int, bytes] = {}
    seek_heads = {}
    pos = segment
    while pos < end:
        element, start, stop = _at(file, pos, end)
        if element == _CLUSTER:
            break
        if element == _SEEK_HEAD:
            seek_heads[pos] = _read(file, start, stop - start, _MAX_METADATA)
        elif element in wanted:
            found[element] = _read(file, start, stop - start, _MAX_METADATA)
        pos = stop

    seen = set(seek_heads)
    while seek_heads and not wanted.issubset(found):
        _, data = seek_heads.popitem()
        for element, seek in _children(data):
            if element != _SEEK:
                continue
            fields = dict(_children(seek))
            target = _uint(fields.get(_SEEK_ID, b""))
            if target not in wanted and target != _SEEK_HEAD:
                continue
            if target in found or _SEEK_POSITION not in fields:
                continue
            pos = segment + _uint(fields[_SEEK_POSITION])
            if target == _SEEK_HEAD and pos in seen:
                continue
            element, start, stop = _at(file, pos, end)
            if element != target:
                raise MatroskaIndexError("SeekHead points at the wrong element")
            data = _read(file, start, stop - start, _MAX_METADATA)
            if target == _SEEK_HEAD:
                seen.add(pos)
                seek_heads[pos] = data
            else:
                found[target] = data
    return found


def _frame_count(tags: bytes, uid: int) -> int:
    counts = set()
    for element, tag in _children(tags):
        if element != _TAG:
            continue
        fields = list(_children(tag))
        targets = [value for eid, value in fields if eid == _TARGETS]
        if len(targets) != 1:
            continue
        track_uids = [
            _uint(value)
            for eid, value in _children(targets[0])
            if eid == _TARGET_TRACK_UID
        ]
        if track_uids != [uid]:
            continue
        for eid, value in fields:
            if eid == _SIMPLE_TAG:
                simple = dict(_children(value))
                if simple.get(_TAG_NAME) == b"NUMBER_OF_FRAMES":
                    count = simple.get(_TAG_STRING, b"")
                    if not count.isdigit() or len(count) > 20:
                        raise MatroskaIndexError("invalid track packet count")
                    counts.add(int(count))
    if len(counts) != 1 or 0 in counts:
        raise MatroskaIndexError("no reliable track packet count")
    return counts.pop()


def _track_compression(track: Dict[int, bytes]) -> Tuple[Optional[int], bytes]:
    if _ENCODINGS not in track:
        return None, b""
    entries = list(_children(track[_ENCODINGS]))
    if len(entries) != 1 or entries[0][0] != _ENCODING:
        raise MatroskaIndexError("unsupported track content encodings")
    fields = dict(_children(entries[0][1]))
    if (
        _uint(fields.get(_ORDER, b"")) != 0
        or _uint(fields.get(_SCOPE, b"\x01")) != 1
        or _uint(fields.get(_ENCODING_TYPE, b"")) != 0
        or _COMPRESSION not in fields
    ):
        raise MatroskaIndexError("unsupported track content encoding")
    compression = dict(_children(fields[_COMPRESSION]))
    algo = _uint(compression.get(_ALGO, b""))
    if algo not in (0, 3):
        raise MatroskaIndexError("unsupported track compression")
    return algo, compression.get(_SETTINGS, b"")


def _track_cues(cues: bytes, number: int, count: int) -> List[_Cue]:
    refs = {}
    for element, point in _children(cues):
        if element != _CUE_POINT:
            continue
        fields = list(_children(point))
        times = [value for eid, value in fields if eid == _CUE_TIME]
        for eid, value in fields:
            if eid != _CUE_POSITIONS:
                continue
            position = dict(_children(value))
            if _uint(position.get(_CUE_TRACK, b"")) != number:
                continue
            if len(times) != 1 or not {_CUE_CLUSTER, _CUE_RELATIVE} <= position.keys():
                raise MatroskaIndexError("subtitle cue has no direct block position")
            cluster = _uint(position[_CUE_CLUSTER])
            relative = _uint(position[_CUE_RELATIVE])
            cue = _Cue(cluster, relative, _uint(times[0]))
            if refs.setdefault((cluster, relative), cue) != cue:
                raise MatroskaIndexError("conflicting timestamps for an indexed block")
    if len(refs) != count:
        raise MatroskaIndexError("subtitle Cues do not cover every packet")
    return sorted(refs.values())


def _block_at(file: BinaryIO, pos: int, limit: int) -> Tuple[bytes, Optional[int]]:
    if not pos < limit:
        raise MatroskaIndexError("subtitle cue points outside its Cluster")
    file.seek(pos)
    data = file.read(min(_BLOCK_READ, limit - pos))
    element, size, start = _header(data)
    if (
        element not in (_SIMPLE_BLOCK, _BLOCK_GROUP)
        or size is None
        or pos + start + size > limit
        or size > _MAX_BLOCK
    ):
        raise MatroskaIndexError("subtitle cue does not point at a supported block")
    stop = start + size
    if stop > len(data):
        data += _read(file, pos + len(data), stop - len(data), _MAX_BLOCK)
    body = data[start:stop]
    if element == _SIMPLE_BLOCK:
        return body, None
    fields = dict(_children(body))
    return fields.get(_BLOCK, b""), _uint(fields.get(_BLOCK_DURATION, b"")) or None


def _read_packets(
    fname: str,
    segment: int,
    end: int,
    number: int,
    compression: Tuple[Optional[int], bytes],
    cues: List[_Cue],
) -> List[PgsPacket]:
    packets: List[PgsPacket] = []
    cluster_pos = -1
    with open(fname, "rb") as file:
        for cue in cues:
            if cue.cluster != cluster_pos:
                element, cluster_start, cluster_end = _at(
                    file, segment + cue.cluster, end
                )
                if element != _CLUSTER:
                    raise MatroskaIndexError("cue does not point at a Cluster")
                eid, start, stop = _at(file, cluster_start, cluster_end)
                while eid in (_VOID, _CRC):
                    eid, start, stop = _at(file, stop, cluster_end)
                if eid != _TIMESTAMP:
                    raise MatroskaIndexError("Cluster has no leading timestamp")
                timestamp = _uint(_read(file, start, stop - start, 8))
                cluster_pos = cue.cluster

            body, duration = _block_at(file, cluster_start + cue.relative, cluster_end)
            block_track, pos = _vint(body, 0)
            if block_track != number or pos + 3 > len(body) or body[pos + 2] & 0x06:
                raise MatroskaIndexError("wrong track or unsupported block lacing")
            time = timestamp + int.from_bytes(body[pos : pos + 2], "big", signed=True)
            if time != cue.time:
                raise MatroskaIndexError("subtitle Cue and block timestamps differ")
            payload = body[pos + 3 :]
            algo, settings = compression
            if algo == 0:
                decoder = zlib.decompressobj()
                size = len(decoder.decompress(payload, _MAX_BLOCK))
                if not decoder.eof:
                    raise MatroskaIndexError("truncated or oversized compressed block")
            else:
                size = len(payload) + (len(settings) if algo == 3 else 0)
            packets.append(
                (time / 1000, None if duration is None else duration / 1000, size)
            )
    return packets


def read_pgs_packets(fname: str, subtitle_index: int) -> List[PgsPacket]:
    """Read each indexed packet of an ffmpeg-style subtitle ordinal, in file order."""
    with open(fname, "rb") as file:
        length = os.fstat(file.fileno()).st_size
        element, start, stop = _at(file, 0, length)
        if (
            element != _EBML
            or dict(_children(_read(file, start, stop - start, 4096))).get(_DOC_TYPE)
            != b"matroska"
        ):
            raise MatroskaIndexError("reference is not Matroska")
        element, segment, end = _at(file, stop, length)
        if element != _SEGMENT or end != length:
            raise MatroskaIndexError("expected one Matroska Segment")
        metadata = _metadata(file, segment, end)

    info = dict(_children(metadata.get(_INFO, b"")))
    if _uint(info.get(_TIMESTAMP_SCALE, b"\x0f\x42\x40")) != 1_000_000:
        raise MatroskaIndexError("nonstandard Segment timestamp scale")
    tracks = [
        dict(_children(value))
        for eid, value in _children(metadata.get(_TRACKS, b""))
        if eid == _TRACK
    ]
    subtitles = [
        track for track in tracks if _uint(track.get(_TYPE, b"")) == _SUBTITLE_TYPE
    ]
    if not 0 <= subtitle_index < len(subtitles) or any(
        not track.get(_CODEC, b"").startswith((b"S_", b"D_")) for track in subtitles
    ):
        raise MatroskaIndexError("subtitle ordinal cannot be resolved")
    track = subtitles[subtitle_index]
    if track[_CODEC] != _PGS_CODEC:
        raise MatroskaIndexError("selected track is not PGS")
    # TrackTimestampScale, codec delay, TrackOffset and DefaultDuration can
    # change the timestamps/durations reported by the demuxer.
    if _TRACK_SCALE in track or any(
        _uint(track.get(eid, b""))
        for eid in (_CODEC_DELAY, _TRACK_OFFSET, _DEFAULT_DURATION)
    ):
        raise MatroskaIndexError("nonstandard PGS track timestamps")
    number, uid = _uint(track.get(_NUMBER, b"")), _uint(track.get(_UID, b""))
    if not number or not uid:
        raise MatroskaIndexError("missing track number or UID")
    count = _frame_count(metadata.get(_TAGS, b""), uid)
    cues = _track_cues(metadata.get(_CUES, b""), number, count)
    compression = _track_compression(track)
    read = partial(_read_packets, fname, segment, end, number, compression)
    chunk_size = (len(cues) + _READERS - 1) // _READERS
    if len(cues) == 1:
        return read(cues)
    with ThreadPoolExecutor(max_workers=_READERS) as pool:
        chunks = (
            cues[start : start + chunk_size]
            for start in range(0, len(cues), chunk_size)
        )
        return [packet for chunk in pool.map(read, chunks) for packet in chunk]
