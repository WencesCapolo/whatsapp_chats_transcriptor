# whatsapp_chats_transcriptor

Transcribe WhatsApp voice notes (`.opus`) and inline them into a chat export.

WhatsApp exports leave audio messages as bare references:

```
[20/4/16, 07:30:48] Name: <adjunto: 00000040-AUDIO-...opus>
```

This script transcribes each audio with OpenAI `gpt-4o-transcribe` and appends
the text in place:

```
[20/4/16, 07:30:48] Name: <adjunto: 00000040-AUDIO-...opus> (transcripcion: hola, como andas)
```

The original `_chat.txt` is never modified — output goes to `_chat_transcribed.txt`.

Android exports are supported too: the chat file is named after the chat
(`Chat de WhatsApp con X.txt`) and audios appear as
`PTT-20230704-WA0009.opus (archivo adjunto)`. The output is written next to it as
`Chat de WhatsApp con X_transcribed.txt`.

Use `--prompt` to seed speaker names and vocabulary for each chat.

## Features

- **Resumable**: every transcription is cached to `transcripts.json`. Re-running
  skips finished audios and retries only failures.
- **Concurrent**: configurable worker pool with exponential backoff on rate limits.
- **Safe**: never touches the original export; failures get a clear marker and
  stay retryable.
- **Cheap**: ~$4–8 for ~1300 short clips on `gpt-4o-transcribe`.

## Usage

```bash
pip install openai
export OPENAI_API_KEY=sk-...

# Estimate scope and cost without calling the API
python transcribe_chat.py "WhatsApp Chat - Folder Name" --dry-run

# Run it
python transcribe_chat.py "WhatsApp Chat - Folder Name"
```

Options:

| Flag | Default | Meaning |
|------|---------|---------|
| `--model` | `gpt-4o-transcribe` | OpenAI transcription model |
| `--workers` | `6` | Concurrent API requests |
| `--dry-run` | off | Report counts/cost, make no API calls |

## Notes

- Audio language is hinted as Spanish (`language="es"`) and a context prompt seeds
  speaker names and domain vocabulary. Edit `CONTEXT_PROMPT` in the script for your
  own chat.
- `.opus` is sent directly to the API (a natively supported format) — no ffmpeg
  conversion needed.
- Private chat data (the export folder, audio, cache, outputs) is git-ignored.

## License

MIT
