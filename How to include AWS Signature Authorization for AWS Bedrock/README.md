# AWS Bedrock SigV4 Authentication for Automation 360

## What this bot does

This Automation Anywhere Automation 360 (A360) bot dynamically generates **AWS Signature Version 4 (SigV4) authentication headers** for invoking **Amazon Bedrock Runtime** through the **REST Web Services** package.

The standard **REST Web Services: POST** action does not natively calculate dynamic AWS SigV4 signatures. Unlike a GET request with an empty request body, Bedrock POST requests require the **exact JSON request body**, including prompt and any document or image content, to be hashed with SHA-256 and included in the signature. Changing the body after signing can invalidate the signature.

The bot builds the URL and payload, calls a Python helper to sign them, parses the returned headers, and uses those headers in a subsequent REST Web Services: POST request.

## How SigV4 works here

AWS Signature Version 4 uses a keyed cryptographic signature over a canonical representation of the request, including its method, URI, query parameters, selected headers, and payload hash. AWS can verify the request's authenticity and integrity.

1. The bot prepares the Bedrock endpoint URL and the **exact JSON payload string**.
2. The bot passes AWS credentials, endpoint URL, AWS Region, and payload to the Python helper.
3. The helper computes the SHA-256 payload hash, obtains the current UTC timestamp, and builds the SigV4 Authorization header with signing service **`bedrock`**.
4. The helper returns the signing headers as a JSON string.
5. The bot extracts the values and supplies them to the REST Web Services: POST action.

## Prerequisites

- Automation Anywhere Automation 360 with **Python script**, **String**, **List**, **JSON Object**, and **REST Web Services** packages.
- Python runtime compatible with `AWSBedrockSignature.py` and any dependencies imported by that file.
- Valid AWS Access Key ID and Secret Access Key; include a Session Token when using temporary AWS STS credentials.
- AWS IAM permissions and model access appropriate for the selected Bedrock model.
- A valid AWS Region and model ID.
- An accurate system clock, since SigV4 uses a time-bound UTC timestamp.

## Example request configuration

| Variable | Type | Purpose / example |
| --- | --- | --- |
| `$sRegion$` | String | AWS Region, e.g. `us-east-1` |
| `$sModelId$` | String | Model ID, e.g. `anthropic.claude-sonnet-5-20260215-v1:0` (illustrative; verify availability) |
| `$sApiUrl$` | String | Full Bedrock Converse endpoint |
| `$Prompt$` | String | Prompt text supplied by the automation |
| `$sPayload$` | String | Exact JSON body to sign and send |
| `$listParams$` | List of Strings | Ordered inputs to the Python function |
| `$sSignatureResponse$` | String | JSON string returned by the helper |
| `$sAuthorizationValue$` | String | Extracted `Authorization` header |
| `$sAmzDate$` | String | Extracted `x-amz-date` header |
| `$sPayloadSha256$` | String | Extracted `x-amz-content-sha256` header |

> **Naming note:** The original bot screenshot uses `$nRegion$`, `$apiUrl$`, and `$list$`. The names above follow the more descriptive configuration in this guide. Either convention works if used consistently.

### Sample Bedrock Converse payload

Assign the following **JSON string** to `$sPayload$`, substituting the actual prompt for `$Prompt$`:

```json
{"messages":[{"role":"user","content":[{"text":"$Prompt$"}]}],"inferenceConfig":{"maxTokens":1024}}
```

The body must remain **byte-for-byte identical** between signature generation and the POST request. Properly JSON-escape prompt text, including quotation marks, backslashes, and newlines. If using images or documents, include their content in the final payload **before signing**. Do not reformat or reserialize the body afterward.

## Bot logic steps

### Step 1: Define variables and construct request URL

1. Define `$sRegion$`, `$sModelId$`, and `$sApiUrl$` as String variables.
2. Use **String: Assign** to construct:

```text
https://bedrock-runtime.$sRegion$.amazonaws.com/model/$sModelId$/converse
```

3. Use **String: Assign** to prepare `$sPayload$` with the exact JSON body shown above.

### Step 2: Prepare input parameters list

1. Create `$listParams$` as a **List of Strings** and initialize it empty.
2. Add the following values **in this order** using **List: Add item**:

| Index | Parameter | Description |
| --- | --- | --- |
| 0 | AWS Access Key ID | Access key credential variable |
| 1 | AWS Secret Access Key | Secret key credential variable |
| 2 | AWS Session Token | STS session token, or `""` for long-lived credentials |
| 3 | `$sApiUrl$` | Complete endpoint URL |
| 4 | `$sRegion$` | Region for SigV4 credential scope |
| 5 | `$sPayload$` | Exact JSON body to hash and sign |

The list order is part of the Python helper's calling contract. Never log this list because it contains secrets.

### Step 3: Execute Python function

1. Use **Python script: Open** to load `AWSBedrockSignature.py` (or paste its code into the action).
2. Use **Python script: Execute function** with:
   - **Function name:** `get_bedrock_signature`
   - **Arguments:** `$listParams$`
   - **Assign output to:** `$sSignatureResponse$` (String)
3. Use **Python script: Close** to close the Python session.

### Step 4: Parse authentication headers

1. Use **JSON Object: Start session** with `$sSignatureResponse$`.
2. Extract the following JSON properties:

| JSON property / path | A360 output variable |
| --- | --- |
| `$.Authorization` | `$sAuthorizationValue$` |
| `$.x_amz_date` | `$sAmzDate$` |
| `$.x_amz_content_sha256` | `$sPayloadSha256$` |

3. Use **JSON Object: End session**.

### Step 5: Invoke Bedrock with REST Web Services: POST

Configure the **REST Web Services: POST** action:

- **URL:** `$sApiUrl$`
- **Request body:** `$sPayload$`, unchanged from signing
- **Content-Type:** `application/json`
- **Authorization:** `$sAuthorizationValue$`
- **x-amz-date:** `$sAmzDate$`
- **x-amz-content-sha256:** `$sPayloadSha256$`
- **x-amz-security-token:** The original session token **when temporary STS credentials are used**; it must be handled consistently with the Python helper's signed headers.

Ensure the helper's canonical request and `SignedHeaders` match the headers actually transmitted, including the `host` header and any other signed headers. Do not change the HTTP method, endpoint, body, or signed header values after signature generation.

For document/image examples, refer to your companion guide **How to invoke AWS Bedrock Models using Rest Web Services Package** (link not supplied).

## Python script: logic, parameters, and return value

**Script:** `AWSBedrockSignature.py`  
**Function:** `get_bedrock_signature`

### Input parameters

The function receives one ordered list containing **six strings**:

```python
[
    access_key_id,       # index 0
    secret_access_key,   # index 1
    session_token,       # index 2, optional/empty
    api_url,             # index 3
    region,              # index 4
    payload              # index 5
]
```


| Key | Meaning |
| --- | --- |
| `Authorization` | AWS SigV4 Authorization header, containing credential scope, signed-header list, and computed signature |
| `x_amz_date` | UTC request timestamp, e.g. `20261222T060000Z` (format illustration only) |
| `x_amz_content_sha256` | Lowercase hex SHA-256 digest of the exact JSON body |

The values above are placeholders, **not a usable signature**. When temporary credentials are used, the request must also include `x-amz-security-token`, even though it is not among the three specified return keys.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| `SignatureDoesNotMatch` | Confirm the signed payload bytes match the POST body exactly; verify URL, canonical URI, method, header values, Region, service, and timestamp. |
| `AccessDeniedException` | Verify IAM permissions, model access, and credentials. |
| Invalid or expired token | Refresh STS credentials and include `x-amz-security-token`. |
| Invalid JSON or model validation error | Check payload structure and escaping; ensure the chosen model supports the Converse operation. |
| Python function missing | Confirm `AWSBedrockSignature.py` defines `get_bedrock_signature`. |
| Incorrect signature response parsing | Confirm the Python return value is valid JSON with all three expected properties. |
| Incorrect arguments | Clear `$listParams$` before each run and verify all six values are added in order. |

## Security best practices

- Store AWS credentials in A360's secure credential storage, not directly in bot source or logs.
- Prefer temporary AWS STS credentials with least-privilege IAM permissions.
- Never print the secret key, session token, full parameter list, or Authorization header in production logs.
- Use HTTPS and protect signed request headers.
- Generate signatures immediately before invoking the endpoint, especially for time-sensitive requests.

## Summary

The bot bridges a signing gap in Automation 360's REST Web Services package: it builds the **exact Bedrock POST request body**, passes that body and AWS credentials to a **Python SigV4 helper**, extracts the returned **Authorization**, **x-amz-date**, and **x-amz-content-sha256** values, and supplies them to a **REST Web Services: POST** call. This supports dynamically signed Bedrock requests, including payloads that contain prompts, documents, or images.
