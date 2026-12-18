import asyncio
import base64
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import edge_tts
import requests
from PIL import Image, ImageDraw, ImageFont

# --- PATHS & DEFAULTS ---
BASE_DIR = Path(__file__).resolve().parent
EPISODE_FILE = BASE_DIR / "episode.json"
CUSTOM_SCRIPT_FILE = BASE_DIR / "custom_script.txt"
ASSETS_DIR = BASE_DIR / "assets"
OUTPUT_DIR = BASE_DIR / "output"
TEMP_DIR = OUTPUT_DIR / "tmp"
PLACEHOLDER_DIR = OUTPUT_DIR / "placeholders"
GENERATED_IMAGES_DIR = OUTPUT_DIR / "generated_images"

DEFAULT_VOICE = "en-GB-RyanNeural"
DEFAULT_RATE = "+1%"
DEFAULT_PITCH = "-4Hz"
DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
DEFAULT_CF_MODEL = "@cf/black-forest-labs/flux-1-schnell"
DEFAULT_CF_STEPS = 4
CF_MAX_PROMPT_CHARS = 2048
CF_RETRIES = 3

DEFAULT_HOOK_STYLE_SUFFIX = (
    ", candid cinematic still, dramatic low-angle framing, clear focal subject, "
    "warm amber rim light against deep dark shadows, subtle 35mm film grain, "
    "sharp focus, vertical 9:16 composition, no readable text, no gibberish writing, "
    "no blank white screens, phones angled away from camera, no watermarks"
)

DEFAULT_STYLE_SUFFIX = (
    ", candid cinematic vertical short film still, natural human expressions, "
    "varied camera angles, warm amber and dark slate contrast, soft film grain, "
    "photorealistic, vertical 9:16 composition, no readable text, no gibberish writing, "
    "no blank white screens, phones and laptops angled away from camera, no watermarks"
)

SCENE_PAUSE_SECONDS = 0.20
HOOK_ZOOM_PEAK = 1.16
STORY_ZOOM_PEAK = 1.12

# Duration is unrestricted (None) so scripts and voiceovers can pass 20 minutes.
MAX_DURATION_SECONDS = None
SOFT_DURATION_NOTICE_SECONDS = 20 * 60
BASE_WPM = 150.0

WIDTH = 1080
HEIGHT = 1920
FPS = 30
AUDIO_SAMPLE_RATE = 44100
AUDIO_CHANNELS = 2
VIDEO_TRACK_TIMESCALE = 90000
MAX_TTS_CHARS = 1800
TTS_RETRIES = 3
GEMINI_RETRIES = 4
PASTED_SCENE_TARGET_WORDS = 55
SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
CLEANUP_TEMP_FILES = True
ENABLE_CAPTIONS = os.environ.get("ENABLE_CAPTIONS", "true").strip().lower() != "false"
CAPTION_MAX_WORDS = 4
CAPTION_MAX_CHARS = 28
CAPTION_PAUSE_BREAK_SECONDS = 0.22
CAPTION_MARGIN_V = 340
MAX_SENTENCE_WORDS_STRICT = 24

DRAFT_MARKER_PATTERNS = (
    r"\[todo\]",
    r"\[insert[^\]]*\]",
    r"\bTBD\b",
    r"<placeholder[^>]*>",
    r"\[your [^\]]+\]",
)
CTA_HINT_PATTERNS = (
    r"\bsubscribe\b",
    r"\bfollow\s+for\b",
    r"\blink\s+in\s+bio\b",
)

# Catches stiff textbook / AI phrasing so generated scripts stay simple and human.
AI_STYLE_PATTERNS = (
    (r"—", "em-dash '—' (use simple commas or periods instead)"),
    (r";", "semicolon ';' (split into two short sentences)"),
    (r"\bsub-?conscious(ly)?\b", "'subconscious/subconsciously' (use plain words like 'without even noticing')"),
    (r"\bpsycholog(y|ical|ically)\b", "'psychology/psychological' (show the feeling instead of naming it)"),
    (r"\bresponsiveness\b", "'responsiveness' (say 'how fast he replied')"),
    (r"\bperception\b", "'perception' (say 'how people see you')"),
    (r"\baccess\s+friction\b|\bfriction\b", "'friction/access friction' (say 'hard to reach' or 'too easy')"),
    (r"\beffortless(ly)?\b", "'effortless' (say 'easy' or 'no effort')"),
    (r"\bdissolv(e|es|ed|ing)\b", "'dissolves' (say 'fades' or 'turns into')"),
    (r"\bintentional(\s+delay|ly)?\b", "'intentional/intentional delay' (say 'on purpose' or 'waited')"),
    (r"\bregardless\b", "'regardless' (say 'no matter')"),
    (r"\butiliz(e|es|ed|ing)\b", "'utilize' (say 'use')"),
    (r"\bfacilitat(e|es|ed|ing)\b", "'facilitate' (say 'help')"),
    (r"\bfurthermore\b|\bmoreover\b|\bconsequently\b|\bsubsequently\b|\bnevertheless\b", "formal essay word"),
    (r"\bdelv(e|es|ed|ing)\b|\btapestry\b|\bparadigm\b|\btestament\b|\bmanifest(s|ed|ing)?\b", "AI buzzword"),
    (r"\bobserve\b", "'observe' (say 'watch' or 'see')"),
    (r"\bestablished\s+by\b|\benforc(e|es|ed|ing)\b", "heavy phrase ('established by'/'enforce')"),
    (r"\bassigns?\s+lower\s+value\b|\bpresence\s+had\s+a\s+cost\b", "stiff robotic phrasing"),
    (r"\bnot\s+(?:to|about|just)\b[^.!?]{2,55},\s*but\b", "AI 'not X, but Y' sentence pattern"),
    (r"\b(marcus|elena|julian|clara|ethan|lucas|adrian)\b", "overused AI story name"),
)

EPISODE_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "title": {"type": "STRING"},
        "character_description": {"type": "STRING"},
        "hook": {"type": "STRING"},
        "hook_prompt": {"type": "STRING"},
        "story_scenes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "image": {"type": "STRING"},
                    "prompt": {"type": "STRING"},
                    "narration": {"type": "STRING"},
                },
                "required": ["image", "prompt", "narration"],
            },
        },
        "moral": {"type": "STRING"},
        "moral_prompt": {"type": "STRING"},
        "cta": {"type": "STRING"},
        "cta_prompt": {"type": "STRING"},
    },
    "required": ["title", "hook", "story_scenes", "moral", "cta"],
}


def check_ffmpeg_tools() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"Missing required system tools on PATH: {', '.join(missing)}. "
            "Install FFmpeg before running this script."
        )


def estimate_wpm(rate_str: str) -> float:
    match = re.match(r"^([+-]?\d+)%$", rate_str.strip())
    pct = int(match.group(1)) if match else 0
    pct = max(-50, min(100, pct))
    return BASE_WPM * (1.0 + pct / 100.0)


def validate_safe_filename(name: str, field_label: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        raise ValueError(f"Script check failed: empty filename in {field_label}.")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or Path(cleaned).name != cleaned:
        raise ValueError(
            f"Script check failed: unsafe image filename '{cleaned}' in {field_label}. "
            "Use a plain filename like 'scene_01.jpg'."
        )
    return cleaned


def has_complete_ending(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped.endswith("..."):
        return False
    stripped = stripped.rstrip("\"'”’)]")
    return bool(stripped) and stripped[-1] in ".!?"


def find_draft_marker(text: str) -> str | None:
    for pattern in DRAFT_MARKER_PATTERNS:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def find_style_issues(segments: list[dict]) -> list[str]:
    issues: list[str] = []
    for seg in segments:
        text = seg["text"]
        label = seg["label"]
        for pattern, reason in AI_STYLE_PATTERNS:
            if re.search(pattern, text, flags=re.IGNORECASE):
                issues.append(f"[{label}] Avoid {reason}.")
        for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
            word_count = len(sent.split())
            if word_count > MAX_SENTENCE_WORDS_STRICT:
                issues.append(
                    f"[{label}] Sentence is too long ({word_count} words). Keep sentences short and spoken."
                )
    return issues


def extract_json_object(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned[match.start():])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    raise json.JSONDecodeError("No valid JSON object found in model output.", cleaned, 0)


def split_story_into_scenes(story_text: str) -> list[dict]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", story_text.strip()) if p.strip()]

    if len(paragraphs) == 1 and len(paragraphs[0].split()) > PASTED_SCENE_TARGET_WORDS * 1.4:
        sentences = re.split(r"(?<=[.!?])\s+", paragraphs[0])
        grouped: list[str] = []
        current: list[str] = []
        current_words = 0
        for sentence in sentences:
            s_words = len(sentence.split())
            if current and current_words + s_words > PASTED_SCENE_TARGET_WORDS:
                grouped.append(" ".join(current))
                current = [sentence]
                current_words = s_words
            else:
                current.append(sentence)
                current_words += s_words
        if current:
            grouped.append(" ".join(current))
        paragraphs = grouped

    scenes: list[dict] = []
    for idx, para in enumerate(paragraphs, start=1):
        normalized = re.sub(r"\s+", " ", para).strip()
        if not normalized:
            continue
        snippet = normalized[:120].rstrip(" ,;:")
        scenes.append(
            {
                "image": f"scene_{idx:02d}.jpg",
                "prompt": f"Natural cinematic vertical shot matching this moment: {snippet}",
                "narration": normalized,
            }
        )
    return scenes


def parse_custom_script_text(raw_text: str, fallback_title: str = "") -> dict:
    text = raw_text.strip()
    if not text:
        raise ValueError("No script text provided.")

    if text.startswith("{") and text.endswith("}"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Pasted JSON must be a JSON object.")
        return parsed

    line_marker_re = re.compile(r"(?im)^\s*(TITLE|STORY|MORAL|CTA)\s*:\s*")
    inline_marker_re = re.compile(r"(?:\s|^)(TITLE|STORY|MORAL|CTA)\s*:\s*")

    matches = list(line_marker_re.finditer(text))
    found_labels = {m.group(1).upper() for m in matches}
    used_inline = False

    if "MORAL" not in found_labels or "CTA" not in found_labels:
        inline_matches = list(inline_marker_re.finditer(text))
        inline_labels = {m.group(1).upper() for m in inline_matches}
        if "MORAL" in inline_labels and "CTA" in inline_labels:
            matches = inline_matches
            found_labels = inline_labels
            used_inline = True

    if "MORAL" not in found_labels or "CTA" not in found_labels:
        raise ValueError(
            "Pasted script must include 'MORAL:' and 'CTA:' labels so the order can be verified. "
            "Format:\nTITLE: Your Title\nSTORY: Your full story...\nMORAL: Clear lesson...\nCTA: Call to action."
        )

    moral_pos = next(m.start() for m in matches if m.group(1).upper() == "MORAL")
    cta_pos = next(m.start() for m in matches if m.group(1).upper() == "CTA")
    if cta_pos < moral_pos:
        raise ValueError(
            "Order check failed: 'CTA:' appears before 'MORAL:'. "
            "Move the moral to the end of the story, right before the CTA."
        )

    if used_inline and "TITLE" in found_labels and "STORY" not in found_labels:
        raise ValueError(
            "On a single-line paste with 'TITLE:', also include 'STORY:' right before the story text "
            "so the title and narration stay cleanly separated."
        )

    sections: dict[str, str] = {}
    first_start = matches[0].start()
    preamble = text[:first_start].strip()

    for idx, match in enumerate(matches):
        label = match.group(1).upper()
        if label in sections:
            raise ValueError(f"Duplicate section label '{label}:' found in pasted script.")
        content_start = match.end()
        content_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[label] = text[content_start:content_end].strip()

    title = sections.get("TITLE") or fallback_title.strip() or "Untitled Episode"
    story = sections.get("STORY") or preamble
    if not story:
        raise ValueError("Script check failed: story body is empty.")

    moral = re.sub(r"\s+", " ", sections.get("MORAL", "")).strip()
    cta = re.sub(r"\s+", " ", sections.get("CTA", "")).strip()

    scenes = split_story_into_scenes(story)
    if not scenes:
        raise ValueError("Script check failed: could not split story body into scenes.")

    return {
        "title": title,
        "story_scenes": scenes,
        "moral": moral,
        "cta": cta,
    }


def apply_episode_defaults(episode: dict, voice_override: str = "") -> dict:
    merged = dict(episode)
    merged["voice"] = (
        voice_override.strip()
        or str(merged.get("voice") or "").strip()
        or DEFAULT_VOICE
    )
    merged["voice_rate"] = str(merged.get("voice_rate") or "").strip() or DEFAULT_RATE
    merged["voice_pitch"] = str(merged.get("voice_pitch") or "").strip() or DEFAULT_PITCH
    merged["style_suffix"] = str(merged.get("style_suffix") or DEFAULT_STYLE_SUFFIX)
    return merged


def normalize_generated_scene_filenames(episode: dict) -> dict:
    scenes = episode.get("story_scenes")
    if isinstance(scenes, list):
        for idx, scene in enumerate(scenes, start=1):
            if isinstance(scene, dict):
                raw_name = str(scene.get("image") or "").strip()
                bad_name = (
                    not raw_name
                    or "/" in raw_name
                    or "\\" in raw_name
                    or ".." in raw_name
                    or Path(raw_name).name != raw_name
                )
                if bad_name:
                    scene["image"] = f"scene_{idx:02d}.jpg"
    return episode


def is_auth_or_config_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "API_KEY_INVALID",
            "PERMISSION_DENIED",
            "UNAUTHENTICATED",
            "401",
            "403",
            "NOT_FOUND",
        )
    )


def is_transient_api_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        token in msg
        for token in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "TIMEOUT")
    )


def generate_episode_with_gemini(
    idea: str, target_minutes: str, voice_override: str
) -> dict:
    idea = idea.strip()
    if not idea:
        raise ValueError(
            "mode='idea' requires 'movie_idea' to be filled in with a title or concept."
        )

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY secret. Create a free API key in Google AI Studio and add it under "
            "GitHub repo Settings -> Secrets and variables -> Actions -> New repository secret as GEMINI_API_KEY."
        )

    model_name = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is not installed. Make sure requirements.txt is installed before running mode='idea'."
        ) from exc

    if target_minutes.strip():
        pacing_line = (
            f"Target length: around {target_minutes.strip()} minute(s). "
            "Keep the pacing natural and complete. Do not rush or pad."
        )
    else:
        pacing_line = (
            "Target length: flexible. Tell the whole story clearly at a natural pace."
        )

    base_prompt = (
        "Write a short spoken video script that sounds like a real person talking honestly to a friend.\n\n"
        f"Topic / Title: {idea}\n"
        f"{pacing_line}\n\n"
        "Writing Rules (follow every single one):\n"
        "1. Use simple, everyday English that anyone understands the first time they hear it.\n"
        "   - Good example: 'When you reply in two seconds every time, people stop valuing your time.'\n"
        "   - Bad example: 'Human perception assigns lower value to things with zero access friction.'\n"
        "2. Use contractions naturally (you're, don't, it's, won't, he'd, didn't). Write short sentences (mostly 6 to 15 words).\n"
        "3. Tell a real-feeling everyday moment (work, friends, family, texting, money) using plain, fresh names "
        "(or talk straight to 'you'). Never use generic AI names like Marcus, Elena, Julian, Clara, Ethan, Lucas, or Adrian.\n"
        "4. NO heavy grammar, NO textbook terms, NO corporate words, NO AI clichés.\n"
        "   Never use words like: subconsciously, psychological, responsiveness, perception, friction, effortless, dissolves, "
        "intentional, regardless, utilize, facilitate, furthermore, moreover, consequently, delve, tapestry, paradigm, "
        "testament, observe, enforce, established by.\n"
        "5. NO em-dashes (—), NO semicolons (;), NO hyphens inside normal words (like 'sub-consciously'), "
        "and NO 'not to X, but to Y' or 'not just X, but Y' phrasing.\n"
        "6. Keep each story scene short and visual (about 12 to 28 words per scene) so the picture changes smoothly every few seconds.\n"
        "7. If the story follows one main person, provide 'character_description' with exact consistent details "
        "(age, gender, hair, facial hair, clothing, e.g. 'a 28-year-old Black man with short faded hair and a dark olive hoodie'). "
        "Keep every visual prompt matching that exact same person and outfit so they never swap mid-video.\n"
        "8. Provide distinct, concrete visual prompts with zero on-screen text for:\n"
        "   - 'hook_prompt' (opening shot matching the hook line)\n"
        "   - each scene's 'prompt' (matches the exact action and emotion; keep phone/laptop screens turned away from camera, "
        "never describe readable text or blank glowing screens, never put phones on food plates)\n"
        "   - 'moral_prompt' (quiet, relatable closing shot matching the lesson)\n"
        "   - 'cta_prompt' (clean final shot matching the CTA; if CTA says to put the phone away, show it face-down or absent)\n"
        "9. Order: punchy 'hook' (1 to 2 simple sentences), 'story_scenes' ('scene_01.jpg', 'scene_02.jpg', ...), "
        "clear plain-English 'moral' AFTER the story, then short natural 'cta' AT THE END.\n"
        "10. Every narration field must end with '.', '!', or '?'. No placeholders, no [TODO], no 'subscribe'/'follow for' in story_scenes or moral.\n"
        "11. Return strictly valid JSON matching the requested schema."
    )

    client = genai.Client(api_key=api_key)
    feedback = ""
    last_error: Exception | None = None

    for attempt in range(1, GEMINI_RETRIES + 1):
        prompt_text = f"{base_prompt}\n\n{feedback}".strip()
        try:
            print(f"[Gemini] Generating episode with model '{model_name}' (attempt {attempt}/{GEMINI_RETRIES})...")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=EPISODE_RESPONSE_SCHEMA,
                    temperature=0.85,
                ),
            )
            raw_text = (getattr(response, "text", None) or "").strip()
            if not raw_text:
                raise ValueError("Model returned empty text (check safety filters or output limits).")

            episode = extract_json_object(raw_text)
            episode = normalize_generated_scene_filenames(episode)
            episode = apply_episode_defaults(episode, voice_override)
            validate_episode(episode, strict_style=True)
            return episode

        except Exception as exc:
            last_error = exc
            if is_auth_or_config_error(exc):
                raise RuntimeError(
                    f"Gemini API auth/config error with model '{model_name}': {exc}"
                ) from exc

            if isinstance(exc, (ValueError, json.JSONDecodeError)):
                feedback = (
                    f"Your previous draft broke these rules: {exc}\n"
                    "Rewrite it in plain, everyday spoken English with short sentences and return valid JSON."
                )
                print(f"[Gemini retry {attempt}/{GEMINI_RETRIES}] Check failed: {exc}")
                continue

            if is_transient_api_error(exc) and attempt < GEMINI_RETRIES:
                wait_seconds = 5 * (2 ** (attempt - 1))
                print(f"[Gemini retry {attempt}/{GEMINI_RETRIES}] Transient error: {exc} -> waiting {wait_seconds}s")
                time.sleep(wait_seconds)
                continue

            raise RuntimeError(f"Gemini generation failed: {exc}") from exc

    raise RuntimeError(f"Gemini failed to produce a valid plain-English episode after {GEMINI_RETRIES} attempts: {last_error}")


def validate_episode(episode: dict, strict_style: bool = False) -> tuple[list[dict], list[str]]:
    if not isinstance(episode, dict):
        raise ValueError("Episode root must be a JSON object.")

    title = str(episode.get("title") or "").strip()
    hook = str(episode.get("hook") or "").strip()
    hook_prompt = str(episode.get("hook_prompt") or "").strip()
    scenes = episode.get("story_scenes")
    moral = str(episode.get("moral") or "").strip()
    moral_prompt = str(episode.get("moral_prompt") or "").strip()
    cta = str(episode.get("cta") or "").strip()
    cta_prompt = str(episode.get("cta_prompt") or "").strip()

    if not title:
        raise ValueError("Script check failed: 'title' is missing.")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("Script check failed: 'story_scenes' must be a non-empty list.")
    if not moral:
        raise ValueError("Script check failed: missing 'moral' before the CTA.")
    if not cta:
        raise ValueError("Script check failed: missing 'cta' at the end.")

    warnings: list[str] = []
    segments: list[dict] = []

    if hook:
        if len(hook.split()) < 4:
            raise ValueError("Script check failed: 'hook' is too short.")
        if not has_complete_ending(hook):
            raise ValueError("Script check failed: 'hook' does not end with a complete sentence.")
        hook_marker = find_draft_marker(hook)
        if hook_marker:
            raise ValueError(f"Script check failed: 'hook' contains draft marker '{hook_marker}'.")
        segments.append(
            {
                "kind": "hook",
                "label": "hook_00",
                "text": hook,
                "image": "hook_00.jpg",
                "prompt": hook_prompt
                or "Close-up of a person looking down at a buzzing phone screen in a dim room, real candid tension",
            }
        )

    for idx, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise ValueError(f"Script check failed: story scene {idx} must be an object.")
        narration = str(scene.get("narration") or "").strip()
        prompt = str(scene.get("prompt") or "").strip()
        image_name = validate_safe_filename(
            str(scene.get("image") or f"scene_{idx:02d}.jpg"),
            f"story_scenes[{idx}].image",
        )

        if len(narration.split()) < 5:
            raise ValueError(f"Script check failed: story scene {idx} narration is too short.")
        if not has_complete_ending(narration):
            raise ValueError(
                f"Script check failed: story scene {idx} does not end with a complete sentence."
            )
        marker = find_draft_marker(narration)
        if marker:
            raise ValueError(
                f"Script check failed: story scene {idx} contains draft marker '{marker}'."
            )

        for pattern in CTA_HINT_PATTERNS:
            if re.search(pattern, narration, flags=re.IGNORECASE):
                warnings.append(
                    f"Scene {idx} contains '{pattern}' inside the story body. "
                    "Verify the CTA stays at the end after the moral."
                )

        segments.append(
            {
                "kind": "story",
                "label": f"story_{idx:02d}",
                "text": narration,
                "image": image_name,
                "prompt": prompt,
            }
        )

    if len(moral.split()) < 5:
        raise ValueError("Script check failed: 'moral' is too short to be a clear takeaway.")
    if not has_complete_ending(moral):
        raise ValueError("Script check failed: 'moral' does not end with a complete sentence.")
    moral_marker = find_draft_marker(moral)
    if moral_marker:
        raise ValueError(f"Script check failed: 'moral' contains draft marker '{moral_marker}'.")

    if len(cta.split()) < 4:
        raise ValueError("Script check failed: 'cta' is too short.")
    if not has_complete_ending(cta):
        raise ValueError("Script check failed: 'cta' does not end with a complete sentence.")
    cta_marker = find_draft_marker(cta)
    if cta_marker:
        raise ValueError(f"Script check failed: 'cta' contains draft marker '{cta_marker}'.")

    if moral.lower() == cta.lower():
        raise ValueError("Script check failed: 'moral' and 'cta' must not be identical.")

    # Strict playback order: Hook -> Story -> Moral -> CTA, each with its own image
    segments.append(
        {
            "kind": "moral",
            "label": "moral",
            "text": moral,
            "image": "moral.jpg",
            "prompt": moral_prompt
            or "Calm medium shot of a person placing their phone face down on a wooden table by a sunlit window",
        }
    )
    segments.append(
        {
            "kind": "cta",
            "label": "cta",
            "text": cta,
            "image": "cta.jpg",
            "prompt": cta_prompt
            or "Clean moody wide shot of an empty chair and warm lamp light fading softly at dusk",
        }
    )

    style_issues = find_style_issues(segments)
    if style_issues:
        if strict_style:
            raise ValueError(" | ".join(style_issues[:8]))
        warnings.extend(style_issues[:5])

    rate_str = str(episode.get("voice_rate") or DEFAULT_RATE)
    est_wpm = estimate_wpm(rate_str)
    total_words = sum(len(seg["text"].split()) for seg in segments)
    est_seconds = (total_words / est_wpm) * 60.0

    if MAX_DURATION_SECONDS is not None and est_seconds > MAX_DURATION_SECONDS:
        raise ValueError(
            f"Script rejected: estimated runtime ({est_seconds / 60:.2f} min) "
            f"exceeds MAX_DURATION_SECONDS ({MAX_DURATION_SECONDS / 60:.2f} min)."
        )

    if est_seconds > SOFT_DURATION_NOTICE_SECONDS:
        warnings.append(
            f"Estimated runtime is {est_seconds / 60:.2f} min (over 20 min). "
            "Allowed—expect longer rendering time and a larger MP4 artifact."
        )

    print(
        f"[CHECK PASSED] Title='{title}' | Scenes={len(scenes)} | Words={total_words} | "
        f"Rough Est.={est_seconds / 60:.2f} min | Order=Hook -> Story -> Moral -> CTA"
    )
    for note in warnings:
        print(f"[NOTICE] {note}")

    return segments, warnings


def load_episode_from_mode() -> tuple[dict, str]:
    mode = os.environ.get("MODE", "use_episode_json").strip().lower() or "use_episode_json"
    movie_idea = os.environ.get("MOVIE_IDEA", "")
    pasted_script = os.environ.get("PASTED_SCRIPT", "")
    target_minutes = os.environ.get("TARGET_MINUTES", "")
    voice_override = os.environ.get("VOICE_OVERRIDE", "")

    if mode == "idea":
        episode = generate_episode_with_gemini(movie_idea, target_minutes, voice_override)
        return episode, mode

    if mode == "paste_script":
        if not pasted_script.strip():
            raise ValueError(
                "mode='paste_script' requires text in 'pasted_script'. "
                "For long scripts, use mode='custom_script_file' and edit custom_script.txt."
            )
        episode = parse_custom_script_text(pasted_script, fallback_title=movie_idea)
        return apply_episode_defaults(episode, voice_override), mode

    if mode == "custom_script_file":
        if not CUSTOM_SCRIPT_FILE.exists():
            raise FileNotFoundError(
                f"Missing {CUSTOM_SCRIPT_FILE}. Upload custom_script.txt to the repo root first."
            )
        raw_text = CUSTOM_SCRIPT_FILE.read_text(encoding="utf-8")
        episode = parse_custom_script_text(raw_text, fallback_title=movie_idea)
        return apply_episode_defaults(episode, voice_override), mode

    if mode == "use_episode_json":
        if not EPISODE_FILE.exists():
            raise FileNotFoundError(f"Missing {EPISODE_FILE}. Upload episode.json to the repo root.")
        episode = json.loads(EPISODE_FILE.read_text(encoding="utf-8"))
        return apply_episode_defaults(episode, voice_override), mode

    raise ValueError(
        f"Unknown MODE='{mode}'. Choose one of: idea, paste_script, custom_script_file, use_episode_json."
    )


def resolve_scene_image(image_name: str) -> Path | None:
    direct = ASSETS_DIR / image_name
    if direct.exists() and direct.is_file():
        return direct
    stem = Path(image_name).stem
    for ext in SUPPORTED_IMAGE_EXTS:
        candidate = ASSETS_DIR / f"{stem}{ext}"
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def generate_image_cloudflare(prompt: str, out_path: Path) -> bool:
    """Generates a scene image via Cloudflare Workers AI FLUX.1 schnell."""
    enabled = os.environ.get("AUTO_IMAGES", "true").strip().lower() != "false"
    if not enabled:
        return False

    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        return False

    model = os.environ.get("CLOUDFLARE_IMAGE_MODEL", DEFAULT_CF_MODEL).strip() or DEFAULT_CF_MODEL
    steps_raw = os.environ.get("CLOUDFLARE_IMAGE_STEPS", str(DEFAULT_CF_STEPS)).strip()
    try:
        steps = max(1, min(8, int(steps_raw)))
    except ValueError:
        steps = DEFAULT_CF_STEPS

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "prompt": prompt[:CF_MAX_PROMPT_CHARS],
        "steps": steps,
    }

    for attempt in range(1, CF_RETRIES + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            if resp.status_code == 200:
                data = resp.json()
                b64_img = (data.get("result") or {}).get("image")
                if not b64_img:
                    raise ValueError(f"Cloudflare response missing result.image: {data}")
                out_path.write_bytes(base64.b64decode(b64_img))
                if out_path.exists() and out_path.stat().st_size > 0:
                    return True
                raise ValueError("Decoded image file is empty.")

            if resp.status_code in (401, 403):
                print(f"[Cloudflare] Auth error ({resp.status_code}): check CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN.")
                return False

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < CF_RETRIES:
                wait_seconds = 3 * (2 ** (attempt - 1))
                print(f"[Cloudflare retry {attempt}/{CF_RETRIES}] HTTP {resp.status_code} -> waiting {wait_seconds}s")
                time.sleep(wait_seconds)
                continue

            print(f"[Cloudflare] Image generation failed (HTTP {resp.status_code}): {resp.text[:300]}")
            return False
        except Exception as exc:
            if attempt < CF_RETRIES:
                wait_seconds = 3 * (2 ** (attempt - 1))
                print(f"[Cloudflare retry {attempt}/{CF_RETRIES}] {exc} -> waiting {wait_seconds}s")
                time.sleep(wait_seconds)
                continue
            print(f"[Cloudflare] Error generating image: {exc}")
            return False

    return False


def load_readable_font(size: int):
    font_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    )
    for font_path in font_candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_placeholder_frame(path: Path, heading: str, prompt_text: str) -> None:
    img = Image.new("RGB", (WIDTH, HEIGHT), color=(10, 14, 20))
    draw = ImageDraw.Draw(img)

    draw.rectangle([64, 160, WIDTH - 64, HEIGHT - 160], outline=(45, 75, 98), width=4)
    draw.rectangle([92, 188, WIDTH - 92, HEIGHT - 188], outline=(24, 42, 56), width=2)

    title_font = load_readable_font(48)
    body_font = load_readable_font(34)
    foot_font = load_readable_font(26)

    bbox = draw.textbbox((0, 0), heading, font=title_font)
    title_w = bbox[2] - bbox[0]
    draw.text(((WIDTH - title_w) / 2, 620), heading, fill=(140, 205, 225), font=title_font)

    wrapped = textwrap.wrap(prompt_text or "Cinematic placeholder scene", width=34)[:10]
    y = 740
    for line in wrapped:
        line_box = draw.textbbox((0, 0), line, font=body_font)
        line_w = line_box[2] - line_box[0]
        draw.text(((WIDTH - line_w) / 2, y), line, fill=(195, 212, 224), font=body_font)
        y += 52

    footer = "Set Cloudflare secrets or upload to assets/"
    fbox = draw.textbbox((0, 0), footer, font=foot_font)
    draw.text(((WIDTH - (fbox[2] - fbox[0])) / 2, 1640), footer, fill=(110, 138, 158), font=foot_font)
    img.save(path)


def split_text_into_chunks(text: str, max_chars: int = MAX_TTS_CHARS) -> list[str]:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            words = sentence.split()
            word_chunk = ""
            for word in words:
                candidate = f"{word_chunk} {word}".strip()
                if len(candidate) <= max_chars:
                    word_chunk = candidate
                else:
                    if word_chunk:
                        chunks.append(word_chunk)
                    word_chunk = word
            if word_chunk:
                chunks.append(word_chunk)
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)
    return chunks


def escape_concat_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", r"'\''")


def write_concat_file(paths: list[Path], concat_file: Path) -> None:
    with open(concat_file, "w", encoding="utf-8") as handle:
        for file_path in paths:
            handle.write(f"file '{escape_concat_path(file_path)}'\n")


def run_subprocess(cmd: list[str]) -> subprocess.CompletedProcess:
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        err_tail = (result.stderr or "")[-1500:]
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(cmd)}\n{err_tail}"
        )
    return result


async def synthesize_chunk_with_boundaries(
    text: str, out_mp3: Path, voice: str, rate: str, pitch: str
) -> list[dict]:
    supports_boundary = "boundary" in inspect.signature(edge_tts.Communicate.__init__).parameters
    last_error: Exception | None = None

    for attempt in range(1, TTS_RETRIES + 1):
        try:
            if out_mp3.exists():
                out_mp3.unlink()

            kwargs = {"text": text, "voice": voice, "rate": rate, "pitch": pitch}
            if supports_boundary:
                kwargs["boundary"] = "WordBoundary"
            communicate = edge_tts.Communicate(**kwargs)

            boundaries: list[dict] = []
            with open(out_mp3, "wb") as audio_file:
                async for chunk in communicate.stream():
                    ctype = chunk.get("type")
                    if ctype == "audio":
                        audio_file.write(chunk["data"])
                    elif ctype == "WordBoundary":
                        word_text = str(chunk.get("text") or "").strip()
                        if word_text:
                            start_s = float(chunk["offset"]) / 10_000_000.0
                            dur_s = float(chunk["duration"]) / 10_000_000.0
                            boundaries.append(
                                {
                                    "text": word_text,
                                    "start": max(0.0, start_s),
                                    "end": max(start_s + 0.04, start_s + dur_s),
                                }
                            )

            if out_mp3.exists() and out_mp3.stat().st_size > 0:
                return boundaries
            raise RuntimeError("TTS returned an empty audio file.")
        except Exception as exc:
            last_error = exc
            if out_mp3.exists():
                out_mp3.unlink(missing_ok=True)
            if attempt < TTS_RETRIES:
                wait_seconds = 2 ** attempt
                print(f"[TTS retry {attempt}/{TTS_RETRIES}] {exc} -> waiting {wait_seconds}s")
                await asyncio.sleep(wait_seconds)

    raise RuntimeError(f"TTS failed after {TTS_RETRIES} attempts: {last_error}")


def _norm_token(token: str) -> str:
    return re.sub(r"[^a-z0-9]", "", token.lower())


def align_words_with_punctuation(
    original_text: str, word_events: list[dict], max_duration: float
) -> list[dict]:
    tokens = [t for t in re.split(r"\s+", original_text.strip()) if t]
    if not tokens or not word_events:
        return []

    aligned: list[dict | None] = [None] * len(tokens)
    ev_idx = 0
    n_events = len(word_events)

    for t_idx, tok in enumerate(tokens):
        norm_tok = _norm_token(tok)
        if not norm_tok:
            continue

        matched_start = None
        matched_end = None
        for step in range(min(4, n_events - ev_idx)):
            ev = word_events[ev_idx + step]
            norm_ev = _norm_token(ev["text"])
            if not norm_ev:
                continue
            if norm_ev == norm_tok:
                matched_start = ev["start"]
                matched_end = ev["end"]
                ev_idx = ev_idx + step + 1
                break
            if norm_tok.startswith(norm_ev) and ev_idx + step + 1 < n_events:
                combined = norm_ev
                end_pos = ev_idx + step
                while len(combined) < len(norm_tok) and end_pos + 1 < n_events:
                    next_ev = _norm_token(word_events[end_pos + 1]["text"])
                    if next_ev and norm_tok.startswith(combined + next_ev):
                        combined += next_ev
                        end_pos += 1
                    else:
                        break
                if combined == norm_tok:
                    matched_start = ev["start"]
                    matched_end = word_events[end_pos]["end"]
                    ev_idx = end_pos + 1
                    break

        if matched_start is not None and matched_end is not None:
            aligned[t_idx] = {
                "text": tok,
                "start": max(0.0, min(max_duration, matched_start)),
                "end": max(0.0, min(max_duration, matched_end)),
            }

    matched_count = sum(1 for item in aligned if item is not None)
    if matched_count < max(1, int(len(tokens) * 0.4)):
        return []

    results: list[dict] = []
    i = 0
    while i < len(tokens):
        if aligned[i] is not None:
            results.append(aligned[i])  # type: ignore[arg-type]
            i += 1
            continue
        j = i
        while j < len(tokens) and aligned[j] is None:
            j += 1
        prev_end = results[-1]["end"] if results else 0.0
        next_start = aligned[j]["start"] if j < len(tokens) else max_duration  # type: ignore[index]
        span = max(0.06 * (j - i), next_start - prev_end)
        weights = [max(1, len(_norm_token(tokens[k]))) for k in range(i, j)]
        total_w = sum(weights)
        cursor = prev_end
        for offset_idx, k in enumerate(range(i, j)):
            part = span * (weights[offset_idx] / total_w)
            end_t = next_start if (j < len(tokens) and offset_idx == j - i - 1) else cursor + part
            end_t = min(max_duration, max(cursor + 0.04, end_t))
            results.append({"text": tokens[k], "start": cursor, "end": end_t})
            cursor = end_t
        i = j

    for idx in range(len(results)):
        if idx > 0 and results[idx]["start"] < results[idx - 1]["start"]:
            results[idx]["start"] = results[idx - 1]["end"]
        results[idx]["start"] = min(max_duration, max(0.0, results[idx]["start"]))
        results[idx]["end"] = min(max_duration, max(results[idx]["start"] + 0.04, results[idx]["end"]))
    return results


async def generate_voice_wav(
    text: str, out_wav: Path, voice: str, rate: str, pitch: str, temp_prefix: str
) -> tuple[Path, list[dict]]:
    chunks = split_text_into_chunks(text, MAX_TTS_CHARS)
    wav_chunks: list[Path] = []
    aligned_events: list[dict] = []
    running_offset = 0.0

    pad_wav = TEMP_DIR / f"{temp_prefix}_pad.wav"
    run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={AUDIO_SAMPLE_RATE}:cl=stereo",
            "-t",
            str(SCENE_PAUSE_SECONDS),
            "-c:a",
            "pcm_s16le",
            str(pad_wav),
        ]
    )

    for c_idx, chunk in enumerate(chunks, start=1):
        mp3_path = TEMP_DIR / f"{temp_prefix}_c{c_idx:03d}.mp3"
        chunk_wav = TEMP_DIR / f"{temp_prefix}_c{c_idx:03d}.wav"
        raw_boundaries = await synthesize_chunk_with_boundaries(chunk, mp3_path, voice, rate, pitch)
        run_subprocess(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(mp3_path),
                "-ar",
                str(AUDIO_SAMPLE_RATE),
                "-ac",
                str(AUDIO_CHANNELS),
                "-c:a",
                "pcm_s16le",
                str(chunk_wav),
            ]
        )
        chunk_dur = get_media_duration(chunk_wav)
        chunk_aligned = align_words_with_punctuation(chunk, raw_boundaries, chunk_dur)
        for item in chunk_aligned:
            aligned_events.append(
                {
                    "text": item["text"],
                    "start": running_offset + item["start"],
                    "end": running_offset + item["end"],
                }
            )

        wav_chunks.append(chunk_wav)
        wav_chunks.append(pad_wav)
        running_offset += chunk_dur + SCENE_PAUSE_SECONDS

    concat_list = TEMP_DIR / f"{temp_prefix}_audio_concat.txt"
    write_concat_file(wav_chunks, concat_list)
    raw_wav = TEMP_DIR / f"{temp_prefix}_raw.wav"
    run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(raw_wav),
        ]
    )
    voice_filter = (
        "highpass=f=80,"
        "equalizer=f=150:width_type=o:width=1.2:g=2.5,"
        "acompressor=threshold=-18dB:ratio=3:attack=12:release=140:makeup=2,"
        "loudnorm=I=-14:TP=-1.5:LRA=11"
    )
    run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_wav),
            "-af",
            voice_filter,
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
    )
    return out_wav, aligned_events


def get_media_duration(media_path: Path) -> float:
    result = run_subprocess(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ]
    )
    value = float(result.stdout.strip())
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"Invalid media duration for {media_path}: {result.stdout!r}")
    return value


def _format_ass_time(seconds: float) -> str:
    cs = max(0, int(round(seconds * 100.0)))
    hours = cs // 360_000
    cs %= 360_000
    minutes = cs // 6000
    cs %= 6000
    secs = cs // 100
    centis = cs % 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def _estimate_word_events(text: str, duration: float) -> list[dict]:
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    if not words:
        return []
    speech_dur = max(0.25, duration - SCENE_PAUSE_SECONDS)

    weights: list[float] = []
    for w in words:
        letters = len(_norm_token(w))
        pause_bonus = 0.0
        if w.endswith((".", "!", "?")):
            pause_bonus = 4.0
        elif w.endswith((",", ";", ":")):
            pause_bonus = 2.0
        weights.append(max(2.0, float(letters) + 1.5) + pause_bonus)

    total_w = sum(weights)
    cursor = 0.0
    events: list[dict] = []
    for idx, (w, wt) in enumerate(zip(words, weights)):
        seg = speech_dur * (wt / total_w)
        end_t = speech_dur if idx == len(words) - 1 else min(speech_dur, cursor + seg)
        # Keep the spoken part tighter than the trailing punctuation pause
        speak_trim = 0.14 if w.endswith((".", "!", "?")) else (0.07 if w.endswith((",", ";", ":")) else 0.0)
        events.append(
            {
                "text": w,
                "start": cursor,
                "end": max(cursor + 0.08, end_t - speak_trim),
            }
        )
        cursor = end_t
    return events


def _group_words_into_cues(word_events: list[dict]) -> list[list[dict]]:
    cues: list[list[dict]] = []
    current: list[dict] = []
    current_len = 0

    for item in word_events:
        tok = item["text"]
        if current:
            prev = current[-1]
            gap = item["start"] - prev["end"]
            proj_len = current_len + 1 + len(tok)
            ends_sentence = prev["text"].rstrip("\"'”’)]").endswith((".", "!", "?"))
            ends_clause = prev["text"].rstrip("\"'”’)]").endswith((",", ";", ":"))
            if (
                ends_sentence
                or (ends_clause and len(current) >= 2)
                or gap >= CAPTION_PAUSE_BREAK_SECONDS
                or len(current) >= CAPTION_MAX_WORDS
                or proj_len > CAPTION_MAX_CHARS
            ):
                cues.append(current)
                current = []
                current_len = 0

        current.append(item)
        current_len = len(tok) if current_len == 0 else current_len + 1 + len(tok)

    if current:
        cues.append(current)
    return cues


def build_segment_ass(
    text: str,
    duration: float,
    out_ass: Path,
    word_events: list[dict] | None = None,
) -> Path:
    usable_events = word_events if word_events else _estimate_word_events(text, duration)
    if not usable_events:
        out_ass.write_text("", encoding="utf-8")
        return out_ass

    cues = _group_words_into_cues(usable_events)
    events: list[str] = []

    for idx, cue in enumerate(cues):
        start_t = max(0.0, cue[0]["start"] - 0.02)
        natural_end = cue[-1]["end"]
        if idx + 1 < len(cues):
            next_start = max(start_t + 0.12, cues[idx + 1][0]["start"] - 0.02)
            # Bridge tiny inter-word gaps cleanly so captions do not flicker
            if next_start - natural_end < 0.16:
                end_t = next_start
            else:
                end_t = min(next_start, natural_end + 0.06)
        else:
            end_t = min(duration, natural_end + 0.08)

        end_t = max(start_t + 0.12, end_t)
        line_text = _escape_ass_text(" ".join(item["text"] for item in cue))
        events.append(
            f"Dialogue: 0,{_format_ass_time(start_t)},{_format_ass_time(end_t)},"
            f"Caption,,95,95,{CAPTION_MARGIN_V},,{line_text}"
        )

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {WIDTH}\n"
        f"PlayResY: {HEIGHT}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Caption,DejaVu Sans,42,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,"
        f"-1,0,0,0,100,100,0,0,1,2.5,1.5,2,95,95,{CAPTION_MARGIN_V},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_ass


def _escape_ffmpeg_subtitles_path(path: Path) -> str:
    escaped = path.resolve().as_posix()
    escaped = escaped.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return escaped


def render_scene_clip(
    image_path: Path,
    audio_wav: Path,
    out_mp4: Path,
    duration: float,
    scene_index: int = 1,
    kind: str = "story",
    ass_path: Path | None = None,
) -> None:
    total_frames = max(2, math.ceil(duration * FPS) + 1)
    denom = max(total_frames - 1, 1)

    if kind == "hook":
        peak = HOOK_ZOOM_PEAK
        start_zoom = 1.04
        z_expr = f"min({start_zoom}+on*{(peak - start_zoom) / denom:.10f},{peak})"
        x_expr = "trunc((iw-iw/zoom)/2 + sin(on*0.08)*18)"
        y_expr = "trunc((ih-ih/zoom)/2 - on*0.4)"
    elif kind == "moral":
        z_expr = f"max(1.12-on*{0.08 / denom:.10f},1.04)"
        x_expr = "trunc(iw/2-(iw/zoom/2))"
        y_expr = "trunc(ih/2-(ih/zoom/2))"
    elif kind == "cta":
        z_expr = "1.04"
        x_expr = "trunc(iw/2-(iw/zoom/2))"
        y_expr = "trunc(ih/2-(ih/zoom/2))"
    else:
        pattern = scene_index % 4
        if pattern == 0:
            z_expr = f"min(1.0+on*{(STORY_ZOOM_PEAK - 1.0) / denom:.10f},{STORY_ZOOM_PEAK})"
            x_expr = "trunc(iw*0.18 + on*0.6)"
            y_expr = "trunc(ih/2-(ih/zoom/2))"
        elif pattern == 1:
            z_expr = f"min(1.02+on*{(STORY_ZOOM_PEAK - 1.02) / denom:.10f},{STORY_ZOOM_PEAK})"
            x_expr = "trunc(iw*0.82 - iw/zoom - on*0.6)"
            y_expr = "trunc(ih*0.28)"
        elif pattern == 2:
            z_expr = f"max({STORY_ZOOM_PEAK}-on*{0.09 / denom:.10f},1.03)"
            x_expr = "trunc(iw/2-(iw/zoom/2) + cos(on*0.05)*22)"
            y_expr = "trunc(ih*0.55 - ih/zoom/2)"
        else:
            z_expr = f"min(1.0+on*{0.12 / denom:.10f},1.12)"
            x_expr = "trunc(iw/2-(iw/zoom/2))"
            y_expr = "trunc(ih*0.72 - ih/zoom)"

    grade = "eq=contrast=1.08:brightness=-0.02:saturation=1.06,vignette=PI/6,noise=alls=4:allf=t"
    if kind == "cta":
        grade = f"{grade},fade=t=out:st={max(0.0, duration - 0.8):.2f}:d=0.8"

    vf = (
        f"scale={WIDTH * 2}:{HEIGHT * 2}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH * 2}:{HEIGHT * 2},"
        f"setsar=1,"
        f"zoompan=z='{z_expr}':d={total_frames}:"
        f"x='{x_expr}':y='{y_expr}':"
        f"s={WIDTH}x{HEIGHT}:fps={FPS},"
        f"{grade}"
    )
    if ENABLE_CAPTIONS and ass_path is not None and ass_path.exists() and ass_path.stat().st_size > 0:
        sub_path = _escape_ffmpeg_subtitles_path(ass_path)
        vf = f"{vf},ass='{sub_path}'"
    vf = f"{vf},format=yuv420p"

    run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(image_path),
            "-i",
            str(audio_wav),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-r",
            str(FPS),
            "-g",
            str(FPS * 2),
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            str(VIDEO_TRACK_TIMESCALE),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-shortest",
            str(out_mp4),
        ]
    )


def concat_clips(clips: list[Path], final_mp4: Path) -> None:
    concat_file = TEMP_DIR / "video_concat.txt"
    write_concat_file(clips, concat_file)
    run_subprocess(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
    )
    if not final_mp4.exists() or final_mp4.stat().st_size == 0:
        raise RuntimeError("Final MP4 was not created or is empty.")


def export_outputs(
    episode: dict,
    mode: str,
    segment_logs: list[dict],
    warnings: list[str],
    total_seconds: float,
    style_suffix: str,
) -> None:
    script_out = OUTPUT_DIR / "generated_episode.json"
    script_out.write_text(json.dumps(episode, indent=2), encoding="utf-8")

    prompts_path = OUTPUT_DIR / "prompts.txt"
    lines = [
        f"EPISODE: {episode['title']}",
        f"MODE: {mode}",
        f"TOTAL RUNTIME: {total_seconds / 60:.2f} min",
        "",
    ]
    for item in segment_logs:
        active_suffix = DEFAULT_HOOK_STYLE_SUFFIX if item["kind"] == "hook" else style_suffix
        lines.append(f"[{item['label']}] Upload as: assets/{item['expected_image']}")
        lines.append(f"{item['prompt']}{active_suffix}")
        lines.append("")
    prompts_path.write_text("\n".join(lines), encoding="utf-8")

    report = {
        "title": episode["title"],
        "mode": mode,
        "order": [item["kind"] for item in segment_logs],
        "total_duration_seconds": round(total_seconds, 2),
        "total_duration_minutes": round(total_seconds / 60.0, 2),
        "exceeded_20_minutes": total_seconds > SOFT_DURATION_NOTICE_SECONDS,
        "warnings": warnings,
        "segments": segment_logs,
    }
    report_path = OUTPUT_DIR / "episode_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as handle:
            handle.write(f"### Render Complete: {episode['title']}\n")
            handle.write(f"- **Mode:** `{mode}`\n")
            handle.write(f"- **Runtime:** {total_seconds / 60:.2f} min\n")
            handle.write(f"- **Order:** {' -> '.join(item['kind'] for item in segment_logs)}\n")
            handle.write("- **Downloads:** Scroll down to Artifacts for `final_episode.mp4` and `episode-script-and-prompts`.\n")


async def main() -> None:
    check_ffmpeg_tools()
    episode, mode = load_episode_from_mode()
    segments, warnings = validate_episode(episode, strict_style=False)

    voice = str(episode["voice"])
    rate = str(episode["voice_rate"])
    pitch = str(episode["voice_pitch"])
    style_suffix = str(episode["style_suffix"])

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLACEHOLDER_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    clips: list[Path] = []
    segment_logs: list[dict] = []
    running_seconds = 0.0
    generated_cache: dict[str, Path] = {}

    for idx, seg in enumerate(segments, start=1):
        prefix = f"{idx:02d}_{seg['label']}"
        wav_path = TEMP_DIR / f"{prefix}.wav"
        clip_path = TEMP_DIR / f"{prefix}.mp4"

        found_image = resolve_scene_image(seg["image"])
        image_source = "uploaded_asset"

        if found_image is None and seg["image"] in generated_cache:
            found_image = generated_cache[seg["image"]]
            image_source = "cloudflare_reused"
        elif found_image is None:
            gen_path = GENERATED_IMAGES_DIR / f"{Path(seg['image']).stem}.jpg"
            active_suffix = DEFAULT_HOOK_STYLE_SUFFIX if seg["kind"] == "hook" else style_suffix
            char_desc = str(episode.get("character_description") or "").strip()
            char_prefix = f"Consistent main character across all scenes: {char_desc}. " if char_desc else ""
            full_prompt = (
                f"{char_prefix}{seg['prompt']}{active_suffix}"
                if seg["prompt"]
                else f"{char_prefix}Natural candid cinematic scene{active_suffix}"
            )
            if generate_image_cloudflare(full_prompt, gen_path):
                found_image = gen_path
                generated_cache[seg["image"]] = gen_path
                image_source = "cloudflare_generated"
                print(f"[{seg['label']}] Generated image via Cloudflare Workers AI -> {gen_path.name}")
            else:
                found_image = PLACEHOLDER_DIR / f"{Path(seg['image']).stem}.png"
                make_placeholder_frame(found_image, seg["label"].upper(), seg["prompt"])
                image_source = "placeholder"
                print(f"[{seg['label']}] Using placeholder frame -> {found_image.name}")
        else:
            print(f"[{seg['label']}] Using uploaded asset: {found_image.name}")

        _, word_events = await generate_voice_wav(seg["text"], wav_path, voice, rate, pitch, prefix)
        seg_duration = get_media_duration(wav_path)
        running_seconds += seg_duration

        if MAX_DURATION_SECONDS is not None and running_seconds > MAX_DURATION_SECONDS:
            raise RuntimeError(
                f"Duration cap exceeded at {seg['label']}: {running_seconds / 60:.2f} min"
            )

        ass_path = TEMP_DIR / f"{prefix}.ass"
        build_segment_ass(seg["text"], seg_duration, ass_path, word_events=word_events)
        render_scene_clip(
            found_image,
            wav_path,
            clip_path,
            seg_duration,
            scene_index=idx,
            kind=seg["kind"],
            ass_path=ass_path,
        )
        clips.append(clip_path)

        sync_mode = "word_boundary" if word_events else "estimated_fallback"
        segment_logs.append(
            {
                "label": seg["label"],
                "kind": seg["kind"],
                "expected_image": seg["image"],
                "image_source": image_source,
                "caption_sync": sync_mode,
                "prompt": seg["prompt"],
                "duration_seconds": round(seg_duration, 2),
            }
        )
        print(
            f"[{seg['label']}] Rendered ({seg_duration:.1f}s) | Source: {image_source} | "
            f"Captions: {sync_mode} | Running total: {running_seconds / 60:.2f} min"
        )

    final_output = OUTPUT_DIR / "final_episode.mp4"
    concat_clips(clips, final_output)
    final_duration = get_media_duration(final_output)

    if final_duration > SOFT_DURATION_NOTICE_SECONDS:
        print(f"[INFO] Final video passed 20 minutes ({final_duration / 60:.2f} min), as allowed.")

    export_outputs(episode, mode, segment_logs, warnings, final_duration, style_suffix)

    if CLEANUP_TEMP_FILES:
        shutil.rmtree(TEMP_DIR, ignore_errors=True)

    print(f"\nDONE! Final MP4: {final_output} ({final_duration / 60:.2f} min)")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
