"""Exercise indexed PGS reads and the packet-scan fallback without muxer tools."""

from unittest.mock import patch
import zlib

import numpy as np
import pytest

from ffsubsync.speech_transformers import PGSSpeechTransformer, _get_pgs_timings


def _uint(value):
    return value.to_bytes(max(1, (value.bit_length() + 7) // 8), "big")


def _element(eid, *parts):
    payload = b"".join(parts)
    width = 1
    while len(payload) >= (1 << (7 * width)) - 1:
        width += 1
    size = (len(payload) | (1 << (7 * width))).to_bytes(width, "big")
    return _uint(eid) + size + payload


def _track(number, uid, kind, codec, *settings):
    return _element(
        0xAE,
        _element(0xD7, _uint(number)),
        _element(0x73C5, _uint(uid)),
        _element(0x83, _uint(kind)),
        _element(0x86, codec),
        *settings,
    )


def _statistics(uid, count):
    return _element(
        0x7373,
        _element(0x63C0, _element(0x63C5, _uint(uid))),
        _element(
            0x67C8,
            _element(0x45A3, b"NUMBER_OF_FRAMES"),
            _element(0x4487, str(count).encode("ascii")),
        ),
    )


def _cue_seek_head(position):
    return _element(
        0x114D9B74,
        _element(
            0x4DBB,
            _element(0x53AB, _uint(0x1C53BB6B)),
            _element(0x53AC, position.to_bytes(4, "big")),
        ),
    )


def _mkv(path, compress=False, issue=None):
    settings = ()
    if compress:
        settings = (_element(0x6D80, _element(0x6240, _element(0x5034))),)
    tracks = _element(
        0x1654AE6B,
        _track(1, 11, 1, b"V_MPEG4/ISO/AVC"),
        _track(4, 14, 0x11, b"S_TEXT/UTF8"),
        _track(9, 19, 0x11, b"S_HDMV/PGS"),
        _track(5, 15, 0x11, b"S_HDMV/PGS", *settings),
    )
    statistics = b"" if issue == "no-statistics" else _statistics(15, 3)
    tags = _element(0x1254C367, _statistics(19, 20), statistics)

    cluster = _element(0xE7, _uint(1000))
    cluster_position = len(tracks) + len(tags) + len(_cue_seek_head(0))
    points = []
    for relative_time, size, duration in [
        (0, 120, None),
        (900, 20, None),
        (1900, 100, 600),
    ]:
        payload = b"X" * size
        if compress:
            payload = zlib.compress(payload)
        body = (
            b"\x85" + relative_time.to_bytes(2, "big", signed=True) + b"\x00" + payload
        )
        block_relative = len(cluster)
        if duration is None:
            cluster += _element(0xA3, body)
        else:
            cluster += _element(
                0xA0, _element(0x9B, _uint(duration)), _element(0xA1, body)
            )
        if issue == "missing-cue" and relative_time == 0:
            continue
        relative = (
            _element(0xF0, _uint(block_relative))
            if issue != "no-relative-position"
            else b""
        )
        points.append(
            _element(
                0xBB,
                _element(0xB3, _uint(1000 + relative_time)),
                _element(
                    0xB7,
                    _element(0xF7, b"\x05"),
                    _element(0xF1, _uint(cluster_position)),
                    relative,
                ),
            )
        )
    cues = _element(0x1C53BB6B, *points) if issue != "no-cues" else b""
    cluster = _element(0x1F43B675, cluster)
    seek_head = _cue_seek_head(cluster_position + len(cluster)) if cues else b""
    document = _element(0x1A45DFA3, _element(0x4282, b"matroska"))
    path.write_bytes(
        document + _element(0x18538067, tracks, seek_head, tags, cluster, cues)
    )
    return str(path)


@pytest.mark.parametrize("compress", [False, True])
def test_selected_pgs_track_uses_cues(tmp_path, compress):
    reference = _mkv(tmp_path / "reference.mkv", compress=compress)
    with patch("ffsubsync.speech_transformers._get_pgs_timings_via_ffprobe") as probe:
        assert _get_pgs_timings(reference, "0:s:2", None, False) == [
            (1.0, 1.9),
            (2.9, 3.5),
        ]
        pipe = PGSSpeechTransformer(sample_rate=100, ref_stream="s:2").fit(reference)
        np.testing.assert_array_equal(
            pipe.transform().nonzero()[0], np.r_[100:190, 290:350]
        )
    probe.assert_not_called()


@pytest.mark.parametrize(
    "issue", ["no-cues", "missing-cue", "no-relative-position", "no-statistics"]
)
def test_unverified_cues_fall_back_to_ffprobe(tmp_path, issue):
    reference = _mkv(tmp_path / "reference.mkv", issue=issue)
    with patch(
        "ffsubsync.speech_transformers._get_pgs_timings_via_ffprobe",
        return_value=[(1.0, 1.9)],
    ) as probe:
        assert _get_pgs_timings(reference, "0:s:2", "tools", True) == [(1.0, 1.9)]
    probe.assert_called_once_with(reference, "0:s:2", "tools", True)


@pytest.mark.parametrize(
    "reference,stream", [("movie.m2ts", "0:s:2"), ("movie.mkv", "0:5")]
)
def test_other_containers_and_stream_specifiers_use_ffprobe(reference, stream):
    with (
        patch("ffsubsync.speech_transformers._get_pgs_timings_via_ffprobe") as probe,
        patch("ffsubsync.speech_transformers.read_pgs_packets") as indexed,
    ):
        _get_pgs_timings(reference, stream, None, False)
    indexed.assert_not_called()
    probe.assert_called_once_with(reference, stream, None, False)
