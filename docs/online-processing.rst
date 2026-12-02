Downbeat tracking options
=========================

``WindowedDownBeatTrackingProcessor`` assigns bar positions to causal beat detections. It runs the bundled bidirectional downbeat network on completed audio windows and applies the evidence to later beats. It never revises a returned event. Existing processors and command-line defaults do not change.

.. code-block:: python

    import numpy as np
    from madmom.audio.signal import Signal
    from madmom.features.downbeats import WindowedDownBeatTrackingProcessor

    audio = Signal('song.wav', sample_rate=44100,
                   num_channels=1, dtype=np.float32)
    with WindowedDownBeatTrackingProcessor() as tracker:
        for first in range(0, len(audio), 441):
            rows = tracker(audio[first:first + 441], reset=False)
            downbeats = rows[rows[:, 1] == 1, 0]

Each row contains an event time in seconds and its beat number within the bar. Zero means that bar position is unknown. Input must be mono floating point PCM at 44100 Hz. Use ``reset=False`` to continue a stream. The first frame refers to sample zero; later frames advance by 441 samples. There is no tail padding or flush operation.

The default window is 6 seconds with a 2-second hop, candidate meters are 3 and 4, and beat times are preserved. You can select other meters from 2 to 16 beats per bar. To acquire a meter, a window must contain at least two observed beats at each position in that meter. At 60 bpm, a 6-second window cannot acquire four-beat labels even after more audio arrives; a longer window is necessary. ``window`` and ``hop`` must be positive multiples of 10 ms, with ``hop <= window``.

Synchronous inference pauses the caller and gives the same labels for every input chunk size. With ``background=True``, one worker skips windows while busy; its completion time can change which beat first receives a label. Use one calling thread per instance and ``close()`` or a context manager to release resources. Supplied beat processors remain caller-owned. Optional ``fill_gaps=True`` inserts bounded missing beats only after a later detection confirms a gap, so those inserted events arrive late. ``max_fill`` limits insertion, not beat-index inference. On a stable grid, gaps up to the largest candidate bar preserve beat indices; longer or irregular gaps clear bar evidence. Saving waits for running inference; loading starts a new stream with the saved configuration.

``BarPhaseVotingProcessor`` accepts beat times and completed downbeat activation windows separately. Both inputs must use the same time base. The processor emits beats before it applies new evidence. A late beat dated before the latest window end gets an unknown label. An inferred gap beat before that cutoff is skipped. Flat windows do not extend the time before evidence expires. Its ``confidence`` is a phase margin, not a calibrated probability. A wrong beat grid can give stable wrong bar labels.

Optional meter priors
---------------------

The offline ``DBNDownBeatTrackingProcessor`` accepts ``beats_per_bar_weights`` in the order of ``beats_per_bar``:

.. code-block:: python

    from madmom.features.downbeats import DBNDownBeatTrackingProcessor

    tracker = DBNDownBeatTrackingProcessor(
        [3, 4], fps=100, beats_per_bar_weights=[9, 1])

Weights must be finite and non-negative, with at least one positive value. Zero excludes a meter. The decoder adds the normalized log prior once when selecting a meter for the complete recording. Omitted or equal weights preserve default decoding. Supply a preference only when there is independent information about meter. This option adapts `madmom PR #408 <https://github.com/CPJKU/madmom/pull/408>`_ by declension.

.. autoclass:: madmom.features.downbeats.BarPhaseVotingProcessor
    :members:

.. autoclass:: madmom.features.downbeats.WindowedDownBeatTrackingProcessor
    :members:
