"""Voice recognition: who is speaking to the robot.

One job, one container. Utterances arrive from the realtime gateway, each is
embedded with a WeSpeaker model, matched against a gallery of named voices, and
anything the gallery cannot place is clustered and queued for a human to name.
Naming a group rebuilds that voice's centre, which is what makes the next pass
need less of a person.

    fbank    Kaldi-compatible filterbank features, in numpy
    embed    WeSpeaker ONNX embeddings
    diarize  is this one voice or a room, and where does it change
    pitch    median f0, shown in the UI to make groups legible
    group    clustering, assignment, the gallery, enrolment health
    evaluate leave-one-out scoring of the gallery against its own labels
    extract  gateway session logs -> utterance clips + embeddings
    store    the object store, where everything durable lives
"""

__version__ = "0.1.0"
