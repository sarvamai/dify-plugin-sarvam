# Sarvam

Official Sarvam AI models for Dify:

- **Chat (LLM):** Token Factory models through the OpenAI-compatible Chat Completions API at `https://api.sarvam.ai/v2`.
- **Text-to-speech:** Bulbul through `https://api.sarvam.ai/text-to-speech`.
- **Speech-to-text:** Saaras through `https://api.sarvam.ai/speech-to-text`.

## Chat models

| Model | Context | Vision | Reasoning | Input / output per 1M |
| --- | ---: | --- | --- | --- |
| `sarvam-105b` | 128,000 | no | `none`, `low`, `medium`, `high` (default `low`) | $0.1596 / $0.6383 |
| `sarvam-105b-conversations` | 32,000 | no | off | $0.1596 / $0.6383 |
| `glm5.3` | 1,048,576 | no | `low`, `high`, `max` (default `max`) | $1.3404 / $4.1489 |
| `glm5.3-flash` | 1,048,576 | yes | `low`, `high`, `max` (default `high`) | $0.1436 / $0.4787 |
| `gemma4` | 262,144 | yes | `none`, `low`, `high`, `max` (default `none`) | $0.3723 / $0.9574 |
| `deepseekv4.1-flash-1214` | 1,048,576 | yes | `none`, `low`, `high`, `max` (default `high`) | $0.1489 / $0.5851 |
| `deepseekv4.1-flash-1017` | 1,048,576 | yes | `none`, `low`, `high`, `max` (default `high`) | $0.1489 / $0.5851 |
| `deepseekv4.1-flash-1017-interactive` | 1,048,576 | yes | `none`, `low`, `high`, `max` (default `high`) | $0.2660 / $1.1170 |
| `qwen38-27b` | 262,144 | yes | on by default; `none` turns it off | $0.1915 / $2.4468 |

All models support streaming, tool calling, parallel tool calls, and structured output.

On `qwen38-27b`, the plugin turns reasoning off for JSON response formats unless you set Reasoning Effort yourself. Reasoning models return `reasoning_content`, which Dify shows as the model's collapsible thinking section.

## Text-to-speech model

| Model | Voices | Default voice | Price per 1,000 characters |
| --- | ---: | --- | --- |
| `bulbul:v4-flash` | 222 personas, named `<name>_<language>_<style>` | `shubh_enhi_ads` | $0.0213 (₹2) |

Bulbul speaks Bengali, English, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil and Telugu. There are no Malayalam or Odia personas yet, so text in those languages is spoken in the voice you pick. Dify does not pass a language to the model, so the plugin picks Bulbul's `language_code` from the script of the text (for example Tamil script uses `ta-IN`). Text in Latin script uses the persona's language, or `en-IN`. The model's reasoning and markdown formatting (headings, bullets, bold, tables, code marks) are removed before synthesis, so only the answer is read aloud. Text longer than 2,500 characters is split at sentence ends, including the Devanagari danda (।), and each part is synthesized in turn. Audio is returned as MP3.

With auto-play on, Dify sends a streamed answer to text-to-speech a few sentences at a time. A long reasoning trace can then span several of those parts, and a part from the middle of it carries no reasoning markers, so the plugin can't tell it is reasoning. For voice apps with auto-play, set Reasoning Effort to `none` where the model allows it.

See the [Bulbul voices guide](https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/voices) to hear the voices.

## Speech-to-text model

| Model | Languages | Max clip length |
| --- | --- | --- |
| `saaras:v4` | 22 Indian languages and English, detected automatically | 30 seconds |
| `saaras:v4-batch` | 22 Indian languages and English, detected automatically | Up to 2 hours (API limit) |

The transcript comes back in the language that was spoken. Saaras accepts WAV, MP3, AAC, AIFF, OGG, Opus, FLAC, MP4/M4A, AMR, WMA and WebM. For longer audio, select `saaras:v4-batch` explicitly. This initial batch path accepts WAV, keeps Dify's 25 MB upload limit, and waits up to 120 seconds for the batch job. Large files may still exceed the invocation timeout or the upload limit. Batch uses Sarvam's SDK to transfer files through Sarvam-provided storage URLs; the deployment must allow these URLs.

## Configure

1. Create an API key at [Sarvam key management](https://indus.sarvam.ai/key-management).
2. In Dify, open Settings, then Model Provider, then Sarvam.
3. Paste the API key. Chat uses `https://api.sarvam.ai/v2`; text-to-speech and speech-to-text use Sarvam's `/text-to-speech` and `/speech-to-text` endpoints.
4. Save. The provider validates the key with `sarvam-105b`.
5. To use voice, set Bulbul as the text-to-speech model and Saaras as the speech-to-text model under the system model settings, then turn on Text to Speech or Speech to Text in an app's features.

## Pricing

Prices are USD per 1M tokens at ₹94 per USD. `sarvam-105b` and `sarvam-105b-conversations` use the list rate of ₹15 input, ₹5 cached input, and ₹60 output per 1M tokens. Sarvam's introductory rate through the end of 2026 is lower, so Dify's cost display will overestimate during that period.

Bulbul is priced per 1,000 characters at the pay-as-you-go rate. Saaras is billed by Sarvam per minute of audio (₹0.49 per minute pay as you go); Dify has no per-minute price field for speech-to-text, so it shows no cost for Saaras.

Dify has no cached-input price field. Cached input is billed by Sarvam at a lower rate, but Dify's estimate uses the full input price.

## Limits

- `sarvam-105b` output is plan-capped at 4,096 tokens on Starter, 16,384 on Pro, and 128,000 on Business. The plugin defaults to 4,096 so the default works on every plan.
- Images must be inline base64 data URIs. Sarvam rejects remote `http(s)` image URLs.
- `n` must be `1`. Dify does not send `n` by default.
- `stop` is capped at 4 sequences on `sarvam-105b`, `glm5.3`, and `gemma4`.
- Provisioned Throughput models and `sarvam-prism` are not included. They need organisation-level access or a different model type.

## Links

- [Sarvam Token Factory documentation](https://docs.sarvam.ai/api/token-factory/chat-completions)
- [Bulbul text-to-speech documentation](https://docs.sarvam.ai/api-reference-docs/text-to-speech/convert)
- [Saaras speech-to-text documentation](https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe)
- [Sarvam pricing](https://docs.sarvam.ai/api/getting-started/pricing)
- [Plugin source](https://github.com/sarvamai/dify-plugin-sarvam)

## Contact

Maintained by Sarvam AI. For questions or issues, email support@sarvam.ai or open an issue in the [source repository](https://github.com/sarvamai/dify-plugin-sarvam).
