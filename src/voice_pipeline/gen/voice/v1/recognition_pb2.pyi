from collections.abc import Iterable as _Iterable
from collections.abc import Mapping as _Mapping
from typing import ClassVar as _ClassVar

from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from google.protobuf.internal import containers as _containers

DESCRIPTOR: _descriptor.FileDescriptor

class AudioChunk(_message.Message):
    __slots__ = ("session_id", "pcm", "offset_ms")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    PCM_FIELD_NUMBER: _ClassVar[int]
    OFFSET_MS_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    pcm: bytes
    offset_ms: int
    def __init__(self, session_id: str | None = ..., pcm: bytes | None = ..., offset_ms: int | None = ...) -> None: ...

class SpeakerEvent(_message.Message):
    __slots__ = ("window_end_ms", "speaker", "speaker_id", "score", "margin", "gallery_size")
    WINDOW_END_MS_FIELD_NUMBER: _ClassVar[int]
    SPEAKER_FIELD_NUMBER: _ClassVar[int]
    SPEAKER_ID_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    MARGIN_FIELD_NUMBER: _ClassVar[int]
    GALLERY_SIZE_FIELD_NUMBER: _ClassVar[int]
    window_end_ms: int
    speaker: str
    speaker_id: str
    score: float
    margin: float
    gallery_size: int
    def __init__(self, window_end_ms: int | None = ..., speaker: str | None = ..., speaker_id: str | None = ..., score: float | None = ..., margin: float | None = ..., gallery_size: int | None = ...) -> None: ...

class AudioClip(_message.Message):
    __slots__ = ("pcm", "session_id", "idx", "transcript", "archive")
    PCM_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    IDX_FIELD_NUMBER: _ClassVar[int]
    TRANSCRIPT_FIELD_NUMBER: _ClassVar[int]
    ARCHIVE_FIELD_NUMBER: _ClassVar[int]
    pcm: bytes
    session_id: str
    idx: int
    transcript: str
    archive: bool
    def __init__(self, pcm: bytes | None = ..., session_id: str | None = ..., idx: int | None = ..., transcript: str | None = ..., archive: bool | None = ...) -> None: ...

class SpeakerResult(_message.Message):
    __slots__ = ("speaker", "speaker_id", "score", "margin", "dur_s", "gallery_size", "utterance_id", "mixed")
    SPEAKER_FIELD_NUMBER: _ClassVar[int]
    SPEAKER_ID_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    MARGIN_FIELD_NUMBER: _ClassVar[int]
    DUR_S_FIELD_NUMBER: _ClassVar[int]
    GALLERY_SIZE_FIELD_NUMBER: _ClassVar[int]
    UTTERANCE_ID_FIELD_NUMBER: _ClassVar[int]
    MIXED_FIELD_NUMBER: _ClassVar[int]
    speaker: str
    speaker_id: str
    score: float
    margin: float
    dur_s: float
    gallery_size: int
    utterance_id: str
    mixed: bool
    def __init__(self, speaker: str | None = ..., speaker_id: str | None = ..., score: float | None = ..., margin: float | None = ..., dur_s: float | None = ..., gallery_size: int | None = ..., utterance_id: str | None = ..., mixed: bool | None = ...) -> None: ...

class GalleryRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class Gallery(_message.Message):
    __slots__ = ("rev", "model", "speakers")
    REV_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    SPEAKERS_FIELD_NUMBER: _ClassVar[int]
    rev: int
    model: str
    speakers: _containers.RepeatedCompositeFieldContainer[Speaker]
    def __init__(self, rev: int | None = ..., model: str | None = ..., speakers: _Iterable[Speaker | _Mapping] | None = ...) -> None: ...

class Speaker(_message.Message):
    __slots__ = ("speaker_id", "name", "n_utterances", "seconds", "enrolled")
    SPEAKER_ID_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    N_UTTERANCES_FIELD_NUMBER: _ClassVar[int]
    SECONDS_FIELD_NUMBER: _ClassVar[int]
    ENROLLED_FIELD_NUMBER: _ClassVar[int]
    speaker_id: str
    name: str
    n_utterances: int
    seconds: float
    enrolled: bool
    def __init__(self, speaker_id: str | None = ..., name: str | None = ..., n_utterances: int | None = ..., seconds: float | None = ..., enrolled: bool | None = ...) -> None: ...
