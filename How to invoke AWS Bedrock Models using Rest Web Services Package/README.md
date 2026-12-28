# Bedrock Image Field Extraction Bot (Automation 360)

An Automation 360 (A360) bot that sends a scanned image (such as an invoice or receipt) to a Claude model on AWS Bedrock through the Converse API, then shows the extracted fields in a message box.

The bot calls AWS directly with the REST Web Services package instead of the native Generative AI packages. Newer models reject default inference parameters such as `top_k` and `temperature`, so the bot builds its own clean, model-compliant JSON payload.

## Prerequisites

- Automation 360 v26 or higher (recommended)
- Bot Creator license
- Packages: REST Web Services, Base64, JSON Object
- SigV4 signing helper set up as described in [How to include AWS Signature Authorization for AWS Bedrock in Rest Web Services Package](https://github.com/partnersolutiondesk/RPA/tree/main/How%20to%20include%20AWS%20Signature%20Authorization%20for%20AWS%20Bedrock)
- Python available on the bot runner, with the AWS signature script from that repo
- Active model access in Bedrock for the target region
- AWS credentials stored in a Credential Locker in the Control Room

## Inputs

| Variable (bot) | Example | Purpose |
|---|---|---|
| `ImagePath` | `C:\Invoices\invoice.png` | Path to the image to process |
| `ImageFormat` | `png`, `jpeg` | Image format sent to Bedrock (see notes on `jpg`) |
| `prompt` | Extract Invoice Number, Date, Total Amount, PO Number | Extraction instruction for the model |
| `accessID` | from Credential Locker | AWS access key ID |
| `secretAccessKey` | from Credential Locker | AWS secret access key |
| `sessionToken` | from Credential Locker | AWS session token (temporary credentials) |
| `sRegion` / `nRegion` | `us-east-1` | AWS region |
| `sModelId` | `anthropic.claude-sonnet-5-20260215-v1:0` | Bedrock model ID |
| `apiUrl` | built from region and model ID | Converse endpoint (see below) |

The endpoint is built as:

```
https://bedrock-runtime.<region>.amazonaws.com/model/<modelId>/converse
```

## Output

| Variable | Description |
|---|---|
| `ExtractedText` | The text the model returned, taken from `output.message.content[0].text` |

## Bot Workflow

1. **Base64 Encode** the image at `ImagePath`.
2. **Assign String** to build the single-line Bedrock JSON payload in `sPayload`.
3. **List: Add item** for `accessID`, `secretAccessKey`, `sessionToken`, `apiUrl`, `nRegion`, and `sPayload` into `list`.
4. **Python script: Open** the AWS signature script (`get_bedrock_signature`).
5. **Python script: Execute** `get_bedrock_signature` with `list`, then **Close** the script.
6. **JSON utilities: Start session** on the Python output.
7. **JSON utilities: Get node value** for `Authorization`, `x_amz_date`, and `x_amz_content_sha256`.
8. **JSON utilities: End session**.
9. **REST Web Services: Post** to `apiUrl` with the signing headers and `sPayload` as the raw body. The response goes to a dictionary variable.
10. **JSON utilities: Start session** on the response body.
11. **JSON utilities: Get node value** for `$.output.message.content[0].text`.
12. **JSON utilities: End session**.
13. **Message box**: show `ExtractedText`.

## Request Payload

The payload is a single line. Do not reformat it after it is built, because the signature depends on it.

```json
{"messages":[{"role":"user","content":[{"image":{"format":"png","source":{"bytes":"<BASE64_STRING>"}}},{"text":"<PROMPT>"}]}],"inferenceConfig":{"maxTokens":2048}}
```

## REST Web Services Configuration

- **URI:** the endpoint above
- **Authentication:** No Authentication (signing is handled by custom headers)
- **Custom headers:**

| Header | Value |
|---|---|
| `Content-Type` | `application/json` |
| `Accept` | `application/json` |
| `Authorization` | signature from the Python script |
| `x-amz-date` | date from the Python script |
| `x-amz-content-sha256` | payload hash from the Python script |
| `x-amz-security-token` | `sessionToken` (only with temporary credentials) |

- **Body:** Custom Body (Raw text), value `sPayload`

## Important Considerations

- **Image format enum:** Bedrock accepts only `jpeg`, `png`, `gif`, and `webp`. Send `jpeg` for `.jpg` and `.jpeg` files. A `jpg` value returns 400 Bad Request.
- **Base64 newlines:** Many encoders insert `\r` or `\n` every 76 characters. Strip them before building the payload, or the JSON is invalid.
- **Prompt for invoices and receipts:** tell the model to ignore values from seals, watermarks, and approval stamps. Those can contain misleading numbers, dates, or codes.
- **Prompt escaping:** the prompt is placed inside a JSON string, so avoid unescaped double quotes and line breaks in it.
- **Signing:** the payload sent in the REST action must be byte-for-byte the same as the payload the Python script hashed.
- **Service name:** the Python signer must use `bedrock`, not `s3`.
- **Clock:** the bot runner's clock must match UTC internet time. Requests delayed more than 5 minutes are rejected.

## Troubleshooting

| Error | Likely cause | Fix |
|---|---|---|
| 400 Bad Request | Format sent as `jpg` | Map all JPG files to `jpeg` |
| 400 Bad Request | Newlines in the Base64 string | Strip all `\r` and `\n` before building the payload |
| 403 SignatureDoesNotMatch | Payload changed between the Python call and the REST call | Pass `sPayload` unchanged to both |
| 403 SignatureDoesNotMatch | Signer service set to `s3` | Set the service name to `bedrock` in the Python helper |
| 403 RequestTimeTooSkewed | Clock out of sync, or request delayed over 5 minutes | Sync the runner clock with UTC |

## Security

- Never hardcode AWS credentials, session tokens, or signed authorization headers in the bot. Read them from a Credential Locker in the Control Room.
- Update the Python script path in the bot so it points to where the script is stored on the runner.

## References

- Signature helper and Python script: https://github.com/partnersolutiondesk/RPA/tree/main/How%20to%20include%20AWS%20Signature%20Authorization%20for%20AWS%20Bedrock
