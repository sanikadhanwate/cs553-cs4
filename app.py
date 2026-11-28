"""
Music-to-Art Generator -- Case Study 3 (Docker + Prometheus) version.

Genre classification is always LOCAL. Image generation can be toggled
between LOCAL (tiny-sd) and REMOTE (LLM prompt-writer + Qwen-Image API).
The prompt-writing LLM step has adaptive failover from the REMOTE hosted LLM
to a LOCAL LLM (circuit breaker, see "ADAPTIVE LLM FAILOVER" below).

What changed versus the Hugging Face Spaces version:
  * No ZeroGPU (`spaces`) and no HF OAuth login: neither exists outside a Space.
    The user pastes a Hugging Face token into a password box instead (or the
    container is started with -e HF_TOKEN=...).
  * Prometheus metrics are served on :8000/metrics (prometheus_client).
  * The app binds to 0.0.0.0:7860 so it is reachable from outside the container.
  * Audio is decoded with ffmpeg and cut to a 30 s clip before classification.

Run: python app.py
"""

import os
import time
from datetime import datetime

import gradio as gr
import torch
from diffusers import DiffusionPipeline
from huggingface_hub import InferenceClient
from prometheus_client import Counter, Gauge, Histogram, start_http_server
from transformers import pipeline
from transformers.pipelines.audio_utils import ffmpeg_read

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
GENRE_MODEL_ID = "dima806/music_genres_classification"
LOCAL_IMAGE_MODEL_ID = "segmind/tiny-sd"
TEXT_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
LOCAL_TEXT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REMOTE_IMAGE_MODEL_ID = "Qwen/Qwen-Image"

REMOTE_TIMEOUT_SECONDS = 15  # remote LLM: fail fast so failover kicks in
IMAGE_TIMEOUT_SECONDS = 60  # remote image generation is slower than text
REMOTE_COOLDOWN_SECONDS = 60
CLIP_SECONDS = 30  # the genre model was trained on 30-second clips

# Optional server-side token (docker run -e HF_TOKEN=...). A token typed into
# the UI takes priority. Never hard-code a token in this file.
HF_TOKEN = os.environ.get("HF_TOKEN")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = "generated_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FALLBACK_PROMPTS = {
    "rock": "a gritty, high-energy illustration with electric guitars, sparks, bold red and black tones",
    "pop": "a bright, glossy, colorful pop-art style illustration full of energy and glitter",
    "jazz": "a moody, smoky illustration of a jazz club with warm amber lighting and saxophones",
    "classical": "an elegant illustration of an orchestra hall with soft golden light and violins",
    "hiphop": "an urban street-art style illustration with bold graffiti colors and city skyline",
    "country": "a warm, rustic illustration of open fields, a guitar, and a sunset",
    "disco": "a vibrant retro illustration with disco balls, neon lights, and 70s colors",
    "metal": "a dark, intense illustration with jagged shapes, fire, and heavy shadows",
    "reggae": "a relaxed, sun-drenched illustration in green-yellow-red tones with palm trees",
    "blues": "a melancholic blue-toned illustration of a lone guitarist under a streetlamp",
}

# ---------------------------------------------------------------------------
# PROMETHEUS METRICS  (9 custom metrics, served on :8000/metrics)
# ---------------------------------------------------------------------------
REQUESTS_TOTAL = Counter(
    "app_requests_total", "Analyze requests received"
)
REQUESTS_FAILED = Counter(
    "app_failed_requests_total",
    "Requests that did not give the user a full result (error, no audio, or no artwork)",
)
REQUEST_DURATION = Histogram(
    "app_request_duration_seconds",
    "End-to-end time to handle one analyze request",
    buckets=(1, 2, 5, 10, 20, 30, 60, 120, 300),
)
CLASSIFY_DURATION = Histogram(
    "genre_classification_duration_seconds",
    "Time spent in the local genre classifier",
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
IMAGE_DURATION = Histogram(
    "image_generation_duration_seconds",
    "Time spent generating the artwork, by where it ran",
    ["mode"],  # local | remote
    buckets=(1, 2, 5, 10, 20, 30, 60, 120, 300),
)
GENRE_PREDICTIONS = Counter(
    "genre_predictions_total", "Genres predicted by the classifier", ["genre"]
)
GENRE_CONFIDENCE = Histogram(
    "genre_confidence",
    "Classifier confidence for the top genre",
    buckets=(0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0),
)
LLM_FAILOVER = Counter(
    "llm_failover_total",
    "Prompts written by the local LLM / template instead of the remote LLM",
    ["reason"],  # timeout | rate limited | unavailable | simulated | no token
)
IMAGE_FAILOVER = Counter(
    "image_failover_total",
    "Remote image failures that fell back to local tiny-sd",
)
REMOTE_CIRCUIT_OPEN = Gauge(
    "remote_llm_circuit_open",
    "1 while the remote LLM is in failover cooldown, otherwise 0",
)

# ---------------------------------------------------------------------------
# LOAD MODELS ONCE AT STARTUP
# ---------------------------------------------------------------------------
print("Loading local genre classifier...")
classifier = pipeline("audio-classification", model=GENRE_MODEL_ID, device=DEVICE)

local_image_pipe = None  # lazy-loaded on first local image request


def resolve_token(ui_token):
    """Token typed in the UI wins; otherwise fall back to the HF_TOKEN env var."""
    return (ui_token or "").strip() or HF_TOKEN


def get_client(token, timeout=REMOTE_TIMEOUT_SECONDS):
    return InferenceClient(token=token, timeout=timeout)


# ---------------------------------------------------------------------------
# AUDIO LOADING
# ---------------------------------------------------------------------------
def load_audio_clip(path):
    """Decode any audio file (mp3/wav/m4a/...) with ffmpeg to mono at the
    model's sampling rate, and keep the middle CLIP_SECONDS of it. A full
    4-minute song would make the classifier slow and memory hungry."""
    rate = classifier.feature_extractor.sampling_rate
    with open(path, "rb") as f:
        audio = ffmpeg_read(f.read(), rate)
    n = rate * CLIP_SECONDS
    if len(audio) > n:
        start = (len(audio) - n) // 2
        audio = audio[start : start + n]
    return audio


# ---------------------------------------------------------------------------
# ADAPTIVE LLM FAILOVER
#
# `create_visual_prompt` normally calls the REMOTE hosted LLM
# (TEXT_MODEL_ID via the HF Inference API). If that call fails -- connection
# error, timeout, or an HTTP 429 rate-limit -- the app automatically routes the
# same request to a small LOCAL LLM (LOCAL_TEXT_MODEL_ID, run on-device with
# transformers) instead of surfacing an error to the user.
#
# A lightweight circuit breaker avoids retrying a known-bad remote API on every
# single request: after a failure, remote calls are skipped for
# REMOTE_COOLDOWN_SECONDS and local is used directly. Once the cooldown
# expires, the next request tries remote again, so the app "heals" back to the
# remote model without any user action.
#
# A missing token is a per-user problem, so it falls back to the local LLM for
# that request only and does NOT open the shared circuit breaker.
# ---------------------------------------------------------------------------
_local_text_pipe = None


def _get_local_text_pipe():
    """Lazy-load the local text-generation model on first use, so a
    working remote API never pays the cost of loading it."""
    global _local_text_pipe
    if _local_text_pipe is None:
        print(f"Loading local LLM ({LOCAL_TEXT_MODEL_ID}) for failover...")
        _local_text_pipe = pipeline(
            "text-generation", model=LOCAL_TEXT_MODEL_ID, device=DEVICE
        )
    return _local_text_pipe


def generate_prompt_local(instruction):
    """Run the same prompt-writing instruction through the local LLM."""
    pipe = _get_local_text_pipe()
    output = pipe(
        [{"role": "user", "content": instruction}],
        max_new_tokens=100,
        do_sample=True,
        temperature=0.8,
    )
    return output[0]["generated_text"][-1]["content"].strip()


class _RemoteLLMCircuitBreaker:
    """Tracks whether the remote LLM is currently considered down."""

    def __init__(self):
        self.unavailable_until = 0.0
        self.last_reason = None

    def is_down(self):
        return time.time() < self.unavailable_until

    def mark_down(self, reason):
        self.unavailable_until = time.time() + REMOTE_COOLDOWN_SECONDS
        self.last_reason = reason
        print(
            f"[FAILOVER] Remote LLM marked unavailable for "
            f"{REMOTE_COOLDOWN_SECONDS}s ({reason}); routing to local LLM."
        )


_remote_breaker = _RemoteLLMCircuitBreaker()
# Evaluated at scrape time, so the gauge is always current.
REMOTE_CIRCUIT_OPEN.set_function(lambda: 1 if _remote_breaker.is_down() else 0)


def _classify_remote_failure(exc):
    """Best-effort classification of *why* the remote call failed, used for
    logging, the UI and the failover metric label."""
    msg = str(exc).lower()
    if "simulated" in msg:
        return "simulated"
    if isinstance(exc, TimeoutError) or "timed out" in msg or "timeout" in msg:
        return "timeout"
    if "429" in msg or "rate limit" in msg or "too many requests" in msg:
        return "rate limited"
    if "402" in msg or "payment required" in msg:
        return "credits exhausted"
    return "unavailable"


# ---------------------------------------------------------------------------
# STEP 1: Genre classification (LOCAL)
# ---------------------------------------------------------------------------
def classify_audio(audio_file):
    if audio_file is None:
        return "unknown", 0.0
    with CLASSIFY_DURATION.time():
        result = classifier(load_audio_clip(audio_file))
    genre = result[0]["label"]
    confidence = result[0]["score"]
    GENRE_PREDICTIONS.labels(genre=genre).inc()
    GENRE_CONFIDENCE.observe(confidence)
    return genre, confidence


# ---------------------------------------------------------------------------
# STEP 2: Genre -> creative prompt (REMOTE LLM, local failover)
# ---------------------------------------------------------------------------
def create_visual_prompt(genre, token, simulate_remote_failure=False):
    """Turns a genre into an image-generation prompt, preferring the remote
    LLM and automatically failing over to the local LLM (and, as a last
    resort, a static template) when the remote API is down.

    Returns (prompt_text, source_label) where source_label states which
    model actually produced the prompt.

    `simulate_remote_failure` lets the UI force a remote failure on demand, to
    demonstrate the failover behavior without waiting for a real outage.
    """
    instruction = f"""
    The uploaded music has been classified as {genre}.

    Create a detailed artistic prompt for an image generator.
    Capture the mood, atmosphere, instruments, colors,
    energy, and visual identity associated with {genre}.

    Return only the image generation prompt, nothing else.
    """

    if _remote_breaker.is_down():
        reason = _remote_breaker.last_reason or "unavailable"
        print(f"[FAILOVER] Remote LLM still in cooldown ({reason}); using local LLM.")
    elif simulate_remote_failure:
        reason = "simulated"
        _remote_breaker.mark_down(reason)
    elif not token:
        reason = "no token"
        print("[FAILOVER] No Hugging Face token supplied; using local LLM.")
    else:
        try:
            response = get_client(token).chat_completion(
                model=TEXT_MODEL_ID,
                messages=[{"role": "user", "content": instruction}],
                max_tokens=100,
            )
            return (
                response.choices[0].message.content.strip(),
                f"Remote LLM ({TEXT_MODEL_ID})",
            )
        except Exception as e:
            reason = _classify_remote_failure(e)
            _remote_breaker.mark_down(reason)
            print(f"[FAILOVER] Remote LLM call failed: {e}")

    LLM_FAILOVER.labels(reason=reason).inc()
    try:
        prompt = generate_prompt_local(instruction)
        return prompt, f"Local LLM ({LOCAL_TEXT_MODEL_ID}) - automatic failover ({reason})"
    except Exception as e:
        print(f"[WARN] Local LLM also failed, using static fallback prompt: {e}")
        fallback = FALLBACK_PROMPTS.get(
            genre.lower(), f"a colorful abstract illustration representing {genre} music"
        )
        return fallback, "Static fallback template (remote and local LLM both unavailable)"


# ---------------------------------------------------------------------------
# STEP 3: Prompt -> image, LOCAL or REMOTE
# ---------------------------------------------------------------------------
def generate_image_local(prompt):
    global local_image_pipe

    if local_image_pipe is None:
        print("Loading local image generator (tiny-sd)...")
        local_image_pipe = DiffusionPipeline.from_pretrained(LOCAL_IMAGE_MODEL_ID)
        local_image_pipe.to(DEVICE)

    with IMAGE_DURATION.labels(mode="local").time():
        return local_image_pipe(prompt, num_inference_steps=15).images[0]


def generate_image_remote(prompt, token):
    if not token:
        print("[ERROR] Remote image generation needs a Hugging Face token.")
        return None
    try:
        with IMAGE_DURATION.labels(mode="remote").time():
            client = get_client(token, timeout=IMAGE_TIMEOUT_SECONDS)
            return client.text_to_image(prompt, model=REMOTE_IMAGE_MODEL_ID)
    except Exception as e:
        print(f"[ERROR] Remote image generation failed: {e}")
        return None


# ---------------------------------------------------------------------------
# FULL PIPELINE
# ---------------------------------------------------------------------------
def analyze_music(audio_file, use_local_image_gen, simulate_remote_failure, hf_token):
    REQUESTS_TOTAL.inc()

    if audio_file is None:
        REQUESTS_FAILED.inc()
        return "No file uploaded", "N/A", "N/A", "N/A", None, None

    token = resolve_token(hf_token)

    try:
        with REQUEST_DURATION.time():
            # STEP 1
            genre, confidence = classify_audio(audio_file)

            # STEP 2: prompt-writing LLM, with automatic remote -> local failover
            visual_prompt, prompt_source = create_visual_prompt(
                genre, token, simulate_remote_failure=simulate_remote_failure
            )

            # STEP 3
            if use_local_image_gen:
                image = generate_image_local(visual_prompt)
            else:
                image = generate_image_remote(visual_prompt, token)
                if image is None:
                    print("[FAILOVER] Remote image failed; falling back to local tiny-sd.")
                    IMAGE_FAILOVER.inc()
                    image = generate_image_local(visual_prompt)
    except Exception as e:
        REQUESTS_FAILED.inc()
        print(f"[ERROR] Request failed: {e}")
        raise gr.Error(f"Something went wrong: {e}")

    saved_path = None
    if image is not None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = os.path.join(OUTPUT_DIR, f"{genre}_{timestamp}.png")
        image.save(saved_path)
    else:
        REQUESTS_FAILED.inc()
        gr.Warning(
            "No artwork was produced. Remote image generation needs a valid "
            "Hugging Face token; or tick 'Use Local Model' to generate locally."
        )

    return genre, f"{confidence:.2f}", prompt_source, visual_prompt, image, saved_path


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
with gr.Blocks(title="Music-to-Art Generator") as demo:
    gr.Markdown("# 🎵 Music-to-Art Generator")
    gr.Markdown(
        "Upload audio. A local model detects the genre. Toggle below to "
        "generate the artwork **locally (tiny-sd)** or **remotely (LLM + Qwen-Image API)**. "
        "Remote mode needs a Hugging Face token; local mode needs none."
    )

    audio_input = gr.Audio(type="filepath", label="Upload Audio")
    hf_token_box = gr.Textbox(
        label="Hugging Face token (only needed for remote mode)",
        placeholder="hf_...",
        type="password",
    )
    use_local_toggle = gr.Checkbox(label="Use Local Model for image generation", value=(os.environ.get("PRODUCT_MODE", "api") == "local"))
    simulate_failure_toggle = gr.Checkbox(
        label="Simulate remote LLM outage (demo: forces failover to the local LLM)",
        value=False,
    )
    analyze_btn = gr.Button("Analyze Music", variant="primary")

    with gr.Row():
        genre_output = gr.Textbox(label="Genre")
        confidence_output = gr.Textbox(label="Confidence")

    prompt_source_output = gr.Textbox(label="Prompt written by")
    prompt_output = gr.Textbox(label="AI Interpretation", lines=3)
    image_output = gr.Image(label="Generated Artwork")
    file_output = gr.File(label="Saved image file")

    analyze_btn.click(
        fn=analyze_music,
        inputs=[audio_input, use_local_toggle, simulate_failure_toggle, hf_token_box],
        outputs=[
            genre_output,
            confidence_output,
            prompt_source_output,
            prompt_output,
            image_output,
            file_output,
        ],
    )

if __name__ == "__main__":
    start_http_server(8000)  # Prometheus metrics at :8000/metrics
    print("Prometheus metrics available on port 8000 (/metrics)")
    demo.launch(server_name="0.0.0.0", server_port=7860)
