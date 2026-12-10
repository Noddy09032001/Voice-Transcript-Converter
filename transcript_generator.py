#!/usr/bin/env python3
"""
Transcript Timestamp Finder

Features:
1. Accepts MP3, MP4, WAV, M4A and other FFmpeg-supported media.
2. Reads an existing transcript from a TXT file.
3. Generates word-level timestamps using WhisperX.
4. Matches the supplied transcript against the recognized speech.
5. Generates sentence-level timestamps.
6. Finds the starting timestamp of supplied quotes.
7. Supports minor differences in punctuation and wording.
8. Exports results to TXT, JSON and CSV.

Example:
    python timestamp_finder.py \
        --media input/interview.mp3 \
        --transcript input/transcript.txt \
        --quotes input/quotes.txt

CPU usage is supported. GPU/CUDA is optional.
"""

import argparse
import csv
import json
import re
import sys
import logging

from pathlib import Path
from difflib import SequenceMatcher
from typing import Optional


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_MODEL = "small"

# CPU is suitable for macOS.
# Change to "cuda" if you have a compatible NVIDIA GPU.
DEFAULT_DEVICE = "cpu"

# CPU: int8 is generally more memory efficient.
# GPU: float16 is generally appropriate.
DEFAULT_COMPUTE_TYPE = "int8"

DEFAULT_OUTPUT_DIR = "output"

# Minimum similarity required for approximate quote matching.
QUOTE_SIMILARITY_THRESHOLD = 0.75

# Logging configuration.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)

logger = logging.getLogger(__name__)


# ============================================================
# TEXT PROCESSING
# ============================================================

def normalize_word(word: str) -> str:
    """
    Normalize a word by removing punctuation and
    converting it to lowercase.
    """

    return re.sub(r"[^a-z0-9']", "", word.lower())


def tokenize(text: str) -> list:
    """
    Split text into words while preserving punctuation.
    """

    return re.findall(r"\S+", text)


def get_normalized_tokens(text: str) -> list:
    """
    Return normalized tokens from text.
    """

    return [
        normalize_word(word)
        for word in tokenize(text)
        if normalize_word(word)
    ]


def format_timestamp(seconds: Optional[float]) -> str:
    """
    Convert seconds into mm:ss format.

    Example:
        125.8 -> 02:05
        65.2  -> 01:05

    Uses floor rounding to show the second in which
    the speech begins.
    """

    if seconds is None:
        return "NOT FOUND"

    total_seconds = max(0, int(seconds))

    minutes = total_seconds // 60
    remaining_seconds = total_seconds % 60

    return f"{minutes:02d}:{remaining_seconds:02d}"


# ============================================================
# WHISPERX PROCESSING
# ============================================================

def process_media(
    media_path: str,
    model_name: str,
    device: str,
    compute_type: str
) -> tuple:
    """
    Process media using WhisperX.

    Returns:
        aligned_words:
            List of words with their start/end timestamps.

        duration:
            Duration of media in seconds.

        language:
            Detected language.
    """

    try:
        import whisperx

    except ImportError:
        raise RuntimeError(
            "WhisperX is not installed.\n"
            "Install it using: pip install whisperx"
        )

    media_path = str(Path(media_path).resolve())

    if not Path(media_path).exists():
        raise FileNotFoundError(
            f"Media file not found: {media_path}"
        )

    logger.info("Loading media file: %s", media_path)

    # --------------------------------------------------------
    # Load audio from MP3 / MP4 / WAV etc.
    # WhisperX uses FFmpeg for media decoding.
    # --------------------------------------------------------

    audio = whisperx.load_audio(media_path)

    duration = len(audio) / 16000

    logger.info("Media duration: %.2f seconds", duration)

    # --------------------------------------------------------
    # Load Whisper model.
    # --------------------------------------------------------

    logger.info("Loading Whisper model: %s", model_name)

    model = whisperx.load_model(
        model_name,
        device=device,
        compute_type=compute_type
    )

    # --------------------------------------------------------
    # Perform speech recognition.
    # --------------------------------------------------------

    logger.info("Starting speech recognition...")

    result = model.transcribe(
        audio,
        batch_size=4
    )

    language = result["language"]

    logger.info("Detected language: %s", language)

    # Release the transcription model before alignment
    # to reduce memory consumption.
    del model

    # --------------------------------------------------------
    # Load language-specific alignment model.
    # --------------------------------------------------------

    logger.info("Loading alignment model...")

    align_model, metadata = whisperx.load_align_model(
        language_code=language,
        device=device
    )

    # --------------------------------------------------------
    # Generate word-level timestamps.
    # --------------------------------------------------------

    logger.info("Aligning recognized speech...")

    aligned_result = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio,
        device,
        return_char_alignments=False
    )

    # --------------------------------------------------------
    # Extract words.
    # --------------------------------------------------------

    aligned_words = []

    for segment in aligned_result["segments"]:

        for word_info in segment.get("words", []):

            word = word_info.get("word", "").strip()

            start = word_info.get("start")
            end = word_info.get("end")

            if not word:
                continue

            if start is None or end is None:
                continue

            aligned_words.append({
                "word": word,
                "normalized": normalize_word(word),
                "start": float(start),
                "end": float(end)
            })

    if not aligned_words:
        raise RuntimeError(
            "No word-level timestamps were generated. "
            "Check the audio quality and language."
        )

    logger.info(
        "Successfully aligned %d words.",
        len(aligned_words)
    )

    return aligned_words, duration, language


# ============================================================
# TRANSCRIPT ALIGNMENT
# ============================================================

def map_transcript_to_audio(
    transcript_words: list,
    audio_words: list
) -> list:
    """
    Match the supplied transcript with the recognized,
    word-aligned audio transcript.

    SequenceMatcher handles:
        - Different punctuation
        - Capitalization
        - Missing words
        - Extra recognized words
        - Minor transcription differences

    Returns one mapping for each supplied transcript word.

    Each mapping contains:
        start
        end
        confidence
    """

    transcript_normalized = [
        normalize_word(word)
        for word in transcript_words
    ]

    audio_normalized = [
        word["normalized"]
        for word in audio_words
    ]

    matcher = SequenceMatcher(
        None,
        transcript_normalized,
        audio_normalized,
        autojunk=False
    )

    mapping = [None] * len(transcript_words)

    # --------------------------------------------------------
    # Match transcript tokens with recognized audio tokens.
    # --------------------------------------------------------

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():

        if tag == "equal":

            for offset in range(i2 - i1):

                mapping[i1 + offset] = {
                    "start": audio_words[j1 + offset]["start"],
                    "end": audio_words[j1 + offset]["end"],
                    "confidence": 1.0
                }

        elif tag == "replace":

            # Map replacement words proportionally.
            transcript_count = i2 - i1
            audio_count = j2 - j1

            if audio_count == 0:
                continue

            for offset in range(transcript_count):

                audio_offset = min(
                    int(offset * audio_count / transcript_count),
                    audio_count - 1
                )

                audio_word = audio_words[j1 + audio_offset]

                mapping[i1 + offset] = {
                    "start": audio_word["start"],
                    "end": audio_word["end"],
                    "confidence": 0.5
                }

    # --------------------------------------------------------
    # Interpolate timestamps for unmatched transcript words.
    # --------------------------------------------------------

    valid_indices = [
        i for i, item in enumerate(mapping)
        if item is not None
    ]

    if not valid_indices:

        logger.warning(
            "Transcript did not match recognized audio. "
            "Timestamps cannot be reliably assigned."
        )

        return mapping

    first_index = valid_indices[0]
    last_index = valid_indices[-1]

    # Estimate unmatched words using nearby anchors.
    for i in range(len(mapping)):

        if mapping[i] is not None:
            continue

        previous = [
            index for index in valid_indices
            if index < i
        ]

        following = [
            index for index in valid_indices
            if index > i
        ]

        if previous and following:

            left = previous[-1]
            right = following[0]

            left_time = mapping[left]["end"]
            right_time = mapping[right]["start"]

            fraction = (i - left) / (right - left)

            estimated = (
                left_time +
                fraction * (right_time - left_time)
            )

        elif previous:

            left = previous[-1]

            estimated = mapping[left]["end"] + 0.25 * (
                i - left
            )

        elif following:

            right = following[0]

            estimated = max(
                0,
                mapping[right]["start"] - 0.25 * (right - i)
            )

        else:
            continue

        mapping[i] = {
            "start": estimated,
            "end": estimated,
            "confidence": 0.0
        }

    return mapping


# ============================================================
# SENTENCE EXTRACTION
# ============================================================

def generate_sentence_timestamps(
    transcript: str,
    word_mappings: list
) -> list:
    """
    Generate sentence-level timestamps from the
    supplied transcript.

    Sentence start = first word start.
    Sentence end   = last word end.
    """

    words = tokenize(transcript)

    sentences = []

    current_words = []
    current_indices = []

    for index, word in enumerate(words):

        current_words.append(word)
        current_indices.append(index)

        # Detect sentence-ending punctuation.
        if re.search(r'[.!?]["\')\]]*$', word):

            valid_mappings = [
                word_mappings[i]
                for i in current_indices
                if i < len(word_mappings)
                and word_mappings[i] is not None
            ]

            if valid_mappings:

                sentences.append({
                    "sentence": " ".join(current_words),
                    "start": valid_mappings[0]["start"],
                    "end": valid_mappings[-1]["end"],
                    "start_timestamp": format_timestamp(
                        valid_mappings[0]["start"]
                    ),
                    "end_timestamp": format_timestamp(
                        valid_mappings[-1]["end"]
                    )
                })

            current_words = []
            current_indices = []

    # Process remaining words if the transcript does
    # not end with sentence-ending punctuation.

    if current_words:

        valid_mappings = [
            word_mappings[i]
            for i in current_indices
            if i < len(word_mappings)
            and word_mappings[i] is not None
        ]

        if valid_mappings:

            sentences.append({
                "sentence": " ".join(current_words),
                "start": valid_mappings[0]["start"],
                "end": valid_mappings[-1]["end"],
                "start_timestamp": format_timestamp(
                    valid_mappings[0]["start"]
                ),
                "end_timestamp": format_timestamp(
                    valid_mappings[-1]["end"]
                )
            })

    return sentences


# ============================================================
# QUOTE MATCHING
# ============================================================

def find_quote_timestamp(
    quote: str,
    transcript_words: list,
    word_mappings: list,
    threshold: float = QUOTE_SIMILARITY_THRESHOLD
) -> dict:
    """
    Find the starting timestamp of a quote.

    First attempts an exact normalized word match.

    If exact matching fails, uses approximate matching
    with SequenceMatcher.

    Returns:
        quote
        timestamp
        start_seconds
        matched_text
        similarity
        status
    """

    quote_tokens = get_normalized_tokens(quote)

    transcript_tokens = [
        normalize_word(word)
        for word in transcript_words
    ]

    if not quote_tokens:
        return {
            "quote": quote,
            "timestamp": "NOT FOUND",
            "start_seconds": None,
            "matched_text": "",
            "similarity": 0.0,
            "status": "INVALID QUOTE"
        }

    quote_length = len(quote_tokens)
    transcript_length = len(transcript_tokens)

    if quote_length > transcript_length:
        return {
            "quote": quote,
            "timestamp": "NOT FOUND",
            "start_seconds": None,
            "matched_text": "",
            "similarity": 0.0,
            "status": "NOT FOUND"
        }

    best_score = 0.0
    best_position = None
    best_length = None

    # --------------------------------------------------------
    # Search for an exact match first.
    # --------------------------------------------------------

    for start in range(transcript_length - quote_length + 1):

        candidate = transcript_tokens[
            start:start + quote_length
        ]

        if candidate == quote_tokens:

            best_position = start
            best_length = quote_length
            best_score = 1.0
            break

    # --------------------------------------------------------
    # Approximate matching if exact matching fails.
    # --------------------------------------------------------

    if best_position is None:

        # Allow small length differences.
        min_length = max(1, quote_length - 2)
        max_length = quote_length + 2

        for start in range(transcript_length):

            for window_length in range(
                min_length,
                max_length + 1
            ):

                end = start + window_length

                if end > transcript_length:
                    continue

                candidate = transcript_tokens[start:end]

                score = SequenceMatcher(
                    None,
                    quote_tokens,
                    candidate,
                    autojunk=False
                ).ratio()

                if score > best_score:

                    best_score = score
                    best_position = start
                    best_length = window_length

    # --------------------------------------------------------
    # Reject weak matches.
    # --------------------------------------------------------

    if (
        best_position is None
        or best_score < threshold
    ):

        return {
            "quote": quote,
            "timestamp": "NOT FOUND",
            "start_seconds": None,
            "matched_text": "",
            "similarity": round(best_score, 3),
            "status": "NOT FOUND"
        }

    # --------------------------------------------------------
    # Retrieve the timestamp of the first matched word.
    # --------------------------------------------------------

    first_mapping = word_mappings[best_position]

    if first_mapping is None:

        return {
            "quote": quote,
            "timestamp": "NOT FOUND",
            "start_seconds": None,
            "matched_text": "",
            "similarity": round(best_score, 3),
            "status": "TIMESTAMP UNAVAILABLE"
        }

    start_seconds = first_mapping["start"]

    matched_text = " ".join(
        transcript_words[
            best_position:best_position + best_length
        ]
    )

    return {
        "quote": quote,
        "timestamp": format_timestamp(start_seconds),
        "start_seconds": round(start_seconds, 3),
        "matched_text": matched_text,
        "similarity": round(best_score, 3),
        "status": (
            "EXACT MATCH"
            if best_score == 1.0
            else "APPROXIMATE MATCH"
        )
    }


# ============================================================
# OUTPUT GENERATION
# ============================================================

def save_sentence_csv(sentences, output_dir):

    output_path = output_dir / "transcript_timestamps.csv"

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "sentence",
                "start_timestamp",
                "end_timestamp",
                "start",
                "end"
            ]
        )

        writer.writeheader()

        for sentence in sentences:
            writer.writerow(sentence)

    logger.info("Saved CSV: %s", output_path)


def save_word_csv(words, mappings, output_dir):

    output_path = output_dir / "word_timestamps.csv"

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "word",
            "start_timestamp",
            "end_timestamp",
            "start_seconds",
            "end_seconds",
            "confidence"
        ])

        for word, mapping in zip(words, mappings):

            if mapping is None:
                writer.writerow([
                    word, "NOT FOUND", "NOT FOUND",
                    "", "", 0
                ])
                continue

            writer.writerow([
                word,
                format_timestamp(mapping["start"]),
                format_timestamp(mapping["end"]),
                round(mapping["start"], 3),
                round(mapping["end"], 3),
                mapping["confidence"]
            ])

    logger.info("Saved word CSV: %s", output_path)


def save_quotes_txt(quotes, output_dir):

    output_path = output_dir / "quote_timestamps.txt"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("=" * 70 + "\n")
        file.write("QUOTE TIMESTAMP RESULTS\n")
        file.write("=" * 70 + "\n\n")

        for index, result in enumerate(quotes, 1):

            file.write(f"Quote {index}:\n")
            file.write(f"Text: {result['quote']}\n")
            file.write(
                f"Timestamp: {result['timestamp']}\n"
            )
            file.write(
                f"Matched text: {result['matched_text']}\n"
            )
            file.write(
                f"Similarity: {result['similarity']}\n"
            )
            file.write(
                f"Status: {result['status']}\n"
            )
            file.write("-" * 70 + "\n\n")

    logger.info("Saved quote results: %s", output_path)


def save_all_json(
    transcript,
    sentences,
    words,
    mappings,
    quotes,
    duration,
    language,
    output_dir
):

    output_path = output_dir / "complete_results.json"

    word_results = []

    for word, mapping in zip(words, mappings):

        word_results.append({
            "word": word,
            "start": (
                mapping["start"]
                if mapping else None
            ),
            "end": (
                mapping["end"]
                if mapping else None
            ),
            "start_timestamp": (
                format_timestamp(mapping["start"])
                if mapping else "NOT FOUND"
            ),
            "end_timestamp": (
                format_timestamp(mapping["end"])
                if mapping else "NOT FOUND"
            ),
            "confidence": (
                mapping["confidence"]
                if mapping else 0
            )
        })

    data = {
        "media_duration_seconds": duration,
        "language": language,
        "transcript": transcript,
        "sentences": sentences,
        "words": word_results,
        "quotes": quotes
    }

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info("Saved JSON: %s", output_path)


def save_transcript_txt(sentences, output_dir):

    output_path = output_dir / "timestamped_transcript.txt"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("TIMESTAMPED TRANSCRIPT\n")
        file.write("=" * 70 + "\n\n")

        for sentence in sentences:

            file.write(
                f"[{sentence['start_timestamp']} - "
                f"{sentence['end_timestamp']}] "
                f"{sentence['sentence']}\n\n"
            )

    logger.info("Saved timestamped transcript: %s", output_path)


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_pipeline(args):

    media_path = Path(args.media)
    transcript_path = Path(args.transcript)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Validate input files.
    # --------------------------------------------------------

    if not media_path.exists():
        raise FileNotFoundError(
            f"Media file does not exist: {media_path}"
        )

    if not transcript_path.exists():
        raise FileNotFoundError(
            f"Transcript file does not exist: {transcript_path}"
        )

    # --------------------------------------------------------
    # Read provided transcript.
    # --------------------------------------------------------

    transcript = transcript_path.read_text(
        encoding="utf-8-sig"
    ).strip()

    if not transcript:
        raise ValueError("Transcript file is empty.")

    transcript_words = tokenize(transcript)

    logger.info(
        "Loaded transcript containing %d words.",
        len(transcript_words)
    )

    # --------------------------------------------------------
    # Process audio/video.
    # --------------------------------------------------------

    audio_words, duration, language = process_media(
        str(media_path),
        args.model,
        args.device,
        args.compute_type
    )

    # --------------------------------------------------------
    # Map transcript to audio.
    # --------------------------------------------------------

    logger.info("Matching supplied transcript with audio...")

    mappings = map_transcript_to_audio(
        transcript_words,
        audio_words
    )

    matched_count = sum(
        1 for item in mappings
        if item is not None and item["confidence"] > 0
    )

    match_percentage = (
        matched_count / len(transcript_words) * 100
    )

    logger.info(
        "Transcript matching: %.2f%%",
        match_percentage
    )

    # --------------------------------------------------------
    # Generate sentence-level timestamps.
    # --------------------------------------------------------

    logger.info("Generating sentence timestamps...")

    sentences = generate_sentence_timestamps(
        transcript,
        mappings
    )

    # --------------------------------------------------------
    # Load quotes.
    # --------------------------------------------------------

    quotes = []

    if args.quotes:

        quotes_path = Path(args.quotes)

        if not quotes_path.exists():
            raise FileNotFoundError(
                f"Quotes file not found: {quotes_path}"
            )

        quotes = [
            line.strip()
            for line in quotes_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if line.strip()
        ]

    # --------------------------------------------------------
    # Interactive quote input if no quotes file supplied.
    # --------------------------------------------------------

    elif not args.no_interactive:

        print("\nEnter quotes to search.")
        print("Enter one quote per line.")
        print("Press ENTER on an empty line to finish.\n")

        while True:

            quote = input("Quote: ").strip()

            if not quote:
                break

            quotes.append(quote)

    # --------------------------------------------------------
    # Find quote timestamps.
    # --------------------------------------------------------

    quote_results = []

    for quote in quotes:

        logger.info("Searching for quote: %s", quote)

        result = find_quote_timestamp(
            quote,
            transcript_words,
            mappings,
            threshold=args.threshold
        )

        quote_results.append(result)

        print(
            f"\nQuote: {quote}\n"
            f"Timestamp: {result['timestamp']}\n"
            f"Status: {result['status']}\n"
        )

    # --------------------------------------------------------
    # Save all results.
    # --------------------------------------------------------

    logger.info("Saving output files...")

    save_sentence_csv(sentences, output_dir)

    save_word_csv(
        transcript_words,
        mappings,
        output_dir
    )

    save_transcript_txt(sentences, output_dir)

    save_quotes_txt(quote_results, output_dir)

    save_all_json(
        transcript,
        sentences,
        transcript_words,
        mappings,
        quote_results,
        duration,
        language,
        output_dir
    )

    # --------------------------------------------------------
    # Final summary.
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PROCESSING COMPLETED")
    print("=" * 70)

    print(f"Media duration: {format_timestamp(duration)}")
    print(f"Transcript words: {len(transcript_words)}")
    print(f"Matched words: {matched_count}")
    print(f"Match percentage: {match_percentage:.2f}%")
    print(f"Sentences timestamped: {len(sentences)}")
    print(f"Quotes searched: {len(quote_results)}")

    print(f"\nOutput directory: {output_dir.resolve()}")

    print("\nGenerated files:")

    for filename in [
        "timestamped_transcript.txt",
        "transcript_timestamps.csv",
        "word_timestamps.csv",
        "quote_timestamps.txt",
        "complete_results.json"
    ]:

        print(f"  - {filename}")


# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate transcript timestamps and "
            "find exact quote starting timestamps."
        )
    )

    parser.add_argument(
        "--media",
        required=True,
        help="Path to MP3, MP4, WAV or other media file."
    )

    parser.add_argument(
        "--transcript",
        required=True,
        help="Path to the supplied transcript TXT file."
    )

    parser.add_argument(
        "--quotes",
        default=None,
        help="Optional TXT file containing quotes, one per line."
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory."
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=[
            "tiny",
            "base",
            "small",
            "medium",
            "large-v2",
            "large-v3"
        ],
        help="Whisper model size."
    )

    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        choices=["cpu", "cuda"],
        help="Processing device."
    )

    parser.add_argument(
        "--compute_type",
        default=DEFAULT_COMPUTE_TYPE,
        help="WhisperX computation type."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=QUOTE_SIMILARITY_THRESHOLD,
        help="Minimum quote matching similarity."
    )

    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="Do not request quotes interactively."
    )

    args = parser.parse_args()

    try:

        run_pipeline(args)

    except KeyboardInterrupt:

        logger.error("Processing interrupted by user.")
        sys.exit(1)

    except Exception as error:

        logger.exception("Processing failed: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
