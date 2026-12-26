# Raj Shamani YouTube Shorts n8n workflow

This workflow detects newly published videos on the Raj Shamani YouTube channel and sends each new video to an AI clipping/processing service.

The workflow deliberately defaults to `publishMode: "review"`; it does not upload or publish clips by itself.

## Import

1. Import `raj-shamani-shorts-workflow.json` in n8n.
2. Replace `REPLACE_WITH_PROCESSOR_HOST` with the public HTTPS host for your clipping engine.
3. Replace `REPLACE_WITH_PROCESSOR_API_TOKEN` with the processor API token.
4. Keep the workflow inactive and run it manually once.
5. Verify the processor receives the source URL and activate the workflow.

## Processor contract

Send `POST https://<processor-host>/api/shorts/process` with JSON:

```json
{
  "sourceChannel": "@rajshamani",
  "sourceChannelId": "UCshPyRiu9XTQb2gEagNt-3A",
  "videoId": "YOUTUBE_VIDEO_ID",
  "title": "VIDEO_TITLE",
  "publishedAt": "2026-12-26T12:00:00Z",
  "sourceUrl": "https://www.youtube.com/watch?v=YOUTUBE_VIDEO_ID",
  "requestedFormat": "9:16",
  "requestedLanguages": ["en", "hi"],
  "targetHookTitle": true,
  "publishMode": "review"
}
```

The processor should:

1. Download the source video.
2. Detect engaging segments.
3. Create 9:16 clips.
4. Generate English/Hindi subtitles.
5. Add hook-style titles and captions.
6. Return rendered clip metadata to n8n.
7. Optionally schedule publication to a configured YouTube Shorts channel after human review.
