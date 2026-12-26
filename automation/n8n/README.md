# Raj Shamani YouTube Shorts n8n workflow

This workflow detects new videos on Raj Shamani's YouTube channel, submits one unprocessed video per run to OpenShorts, and receives finished clip links through a webhook.

Finished clip download links appear in the **Clips ready for review** node's n8n execution output. The workflow does not publish clips.

## Import

1. Import `raj-shamani-shorts-workflow.json` in n8n.
2. Create an OpenShorts API key at [openshorts.app](https://www.openshorts.app/).
3. In n8n, create a **Header Auth** credential named `OpenShorts API key` with header name `Authorization` and value `Bearer osk_...`. Select it on the **Start OpenShorts clipping job** node. Keep the key in the n8n credential store; do not put it in the exported workflow.
4. Configure a public HTTPS base URL for your n8n instance and copy the **Production URL** from the **OpenShorts clips ready** webhook node. Keep this URL private; its unpredictable path acts as the callback credential.
5. Paste that Production URL into `webhook_url` in the **Start OpenShorts clipping job** node, save, then activate the workflow.
6. Execute once manually to check the API credential and request. Workflow static data is persisted by production executions, so use production runs to verify duplicate suppression.

The workflow checks the channel every 30 minutes and submits one unprocessed video per run. It remembers a video only after OpenShorts accepts the job, so a failed submission can be retried. Clips are returned asynchronously; review them in the webhook execution output. OpenShorts download links expire after 24 hours.

## Output and limitations

The request asks OpenShorts for four 15-60 second vertical clips. OpenShorts requires `acknowledged: true`, which attests that you have the rights to process the submitted source. A low-quality-source confirmation or API error stops that execution and leaves the video unmarked, so a later run can retry. The documented API generates captions but does not expose a bilingual subtitle-language option in this workflow; translated Hindi/English captions would need a separate supported step. No YouTube upload or scheduling is configured.

API reference: <https://api.openshorts.app/docs>
