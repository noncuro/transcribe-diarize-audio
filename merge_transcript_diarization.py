def merge_diarization_with_transcript(diarization_segments, words):
    """
    Improved algorithm to merge speaker diarization with word-level transcription.

    Args:
        diarization_segments: List of DiarizationSegment objects with start, end, speaker
        words: List of Word objects with text, start, end, confidence

    Returns:
        List of segments with speaker-attributed words and timing info
    """

    # Convert word times to seconds for consistency
    words_with_times = [(w.start / 1000, w.end / 1000, w) for w in words]

    # Assign each word to the most likely speaker
    word_assignments = []

    for word_start, word_end, word in words_with_times:
        word_mid = (word_start + word_end) / 2

        # Find overlapping segments
        overlapping_segments = []
        for seg in diarization_segments:
            # Check if word overlaps with segment
            if word_start < seg.end and word_end > seg.start:
                overlap_start = max(word_start, seg.start)
                overlap_end = min(word_end, seg.end)
                overlap_duration = overlap_end - overlap_start
                overlapping_segments.append((seg, overlap_duration))

        # Assign to speaker with maximum overlap
        if overlapping_segments:
            best_segment = max(overlapping_segments, key=lambda x: x[1])[0]
            speaker = best_segment.speaker
        else:
            speaker = "UNKNOWN"

        word_assignments.append(
            {
                "word": word.text,
                "start": word_start,
                "end": word_end,
                "speaker": speaker,
                "confidence": word.confidence,
            }
        )

    # Group consecutive words by speaker for output
    grouped_segments = []
    current_segment = None

    for word_info in word_assignments:
        if (
            current_segment is None
            or current_segment["speaker"] != word_info["speaker"]
        ):
            # Start new segment
            if current_segment:
                grouped_segments.append(current_segment)
            current_segment = {
                "speaker": word_info["speaker"],
                "start": word_info["start"],
                "end": word_info["end"],
                "words": [word_info],
            }
        else:
            # Extend current segment
            current_segment["end"] = word_info["end"]
            current_segment["words"].append(word_info)

    if current_segment:
        grouped_segments.append(current_segment)

    return grouped_segments


def format_output_overlap_aware(segments):
    """Format showing potential speaker overlaps/transitions"""
    output = []

    for i, seg in enumerate(segments):
        words = seg["words"]
        speaker = seg["speaker"]

        # Check for very short segments that might be crosstalk
        is_crosstalk = len(words) <= 3 and (seg["end"] - seg["start"]) < 1.0

        if is_crosstalk:
            header = f"\n[{speaker}]: "  # Different formatting for brief interruptions
        else:
            header = f"\n{speaker} ({seg['start']:.3f}-{seg['end']:.3f}):\n"

        output.append(header)
        output.append(" ".join(w["word"] for w in words))

        # Add confidence indicator for low-confidence boundaries
        if i < len(segments) - 1:
            next_seg = segments[i + 1]
            gap = next_seg["start"] - seg["end"]
            if gap < 0.1:  # Very small gap or overlap
                output.append(f" [overlap: {gap:.3f}s]")

    return "".join(output).strip()


