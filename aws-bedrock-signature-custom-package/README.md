<p style="background-color:#FFD700;color:#000000;padding:10px;font-weight:bold;">NOTE: We could not test this package because we do not have AWS credentials.</p>

# aws-bedrock-signature-custom-package

An Automation Anywhere (A360) custom package that generates AWS Signature Version 4 (SigV4) headers for POST requests to AWS Bedrock. A bot can use the returned headers to call Bedrock over plain REST without the AWS SDK.

## What it does

The package adds one action, **Generate Bedrock Signature**. It signs a POST request locally using only the JDK (SHA-256 and HMAC-SHA256). It makes no network calls and has no AWS SDK dependency.

The action returns a JSON string with three values:

```json
{
  "Authorization": "AWS4-HMAC-SHA256 Credential=<access key>/<date>/<region>/bedrock/aws4_request, SignedHeaders=..., Signature=...",
  "x_amz_date": "20260101T000000Z",
  "x_amz_content_sha256": "<sha256 hex of the payload>"
}
```

## Action inputs

| Field | Type | Required | Description |
|---|---|---|---|
| AWS Access Key ID | Credential | Yes | AWS access key |
| AWS Secret Access Key | Credential | Yes | AWS secret key |
| AWS Session Token | Credential | No | Only for temporary credentials (STS) |
| API URL | Text | Yes | Full Bedrock endpoint URL, including path and optional query string |
| AWS Region | Text | Yes | For example `us-east-1` |
| Exact JSON payload | Text | Yes | The request body, exactly as it will be sent |

The output is assigned to a string variable.

## How to use it in a bot

1. Upload `JAR file/BedrockSignature-1.0.0.jar` to the Control Room (Bot Administration > Packages, or the Bot Creator's package upload).
2. Add the **AWS Bedrock Signature** package to your bot and use the **Generate Bedrock Signature** action.
3. Fill in the inputs and store the result in a variable.
4. Parse the JSON, then send the REST request (for example with the REST Web Service action) with these headers:
   - `Authorization`: the returned `Authorization` value
   - `x-amz-date`: the returned `x_amz_date` value
   - `x-amz-content-sha256`: the returned `x_amz_content_sha256` value
   - `x-amz-security-token`: your session token, only if you used one
   - `Content-Type: application/json`
   - `Accept: application/json`
5. Send the body exactly as it was passed to the action.

## Signing details

- Method: always `POST`.
- Service name: `bedrock` (default in `BedrockSigV4Signer.DEFAULT_SERVICE`).
- Algorithm: `AWS4-HMAC-SHA256`.
- Signed headers: `accept`, `content-type`, `host`, `x-amz-content-sha256`, `x-amz-date`, and `x-amz-security-token` when a session token is given.
- The timestamp is the current UTC time and is returned as `x_amz_date`. Use that exact value in the request.
- Signatures expire quickly (AWS accepts about 5 minutes of clock skew), so generate the signature immediately before sending the request.

## Things to be aware of

- The payload must be byte-for-byte identical to what you send. Any change after signing, including whitespace, invalidates the signature.
- The signed headers include `content-type: application/json` and `accept: application/json`, so the request must send those same values.
- The `bedrock` service name is hard-coded in the action. If your endpoint needs a different signing name, change `DEFAULT_SERVICE` or call the overload in `BedrockSigV4Signer` that accepts a service name, then rebuild.
- Credentials are handled as secure strings in the bot, but the generated `Authorization` header is a plain string output.

## Project structure

```
aws-bedrock-signature-custom-package/
├── JAR file/
│   └── BedrockSignature-1.0.0.jar       Built package, ready to upload
└── Source code/
    ├── build.gradle                     Gradle build (Java 11, shadow jar, A360 command codegen)
    ├── libs/                            A360 package SDK jars
    └── src/main/
        ├── java/com/automationanywhere/aws/sigv4/
        │   ├── GenerateBedrockSignature.java   A360 action (inputs and output)
        │   └── BedrockSigV4Signer.java         SigV4 signing implementation
        └── resources/
            ├── locales/en_US.json       UI labels and descriptions
            ├── icons/                   Package icons
            └── package.template         Package metadata
```

## Building from source

Requirements: JDK 11 or later. The Gradle wrapper (7.2) is included.

```
cd "Source code"
gradlew.bat shadowJar      # Windows
./gradlew shadowJar        # macOS / Linux
```

The jar is written to `Source code/build/libs/BedrockSignature-1.0.0.jar`.

## Testing status

Not tested against AWS. To verify, sign a request with a real access key and compare the result with botocore's `SigV4Auth` for the same inputs and timestamp, then call a Bedrock endpoint and confirm it does not return a `403 SignatureDoesNotMatch` error.

---

AI-generated documentation: review it before using it in customer-facing or official materials.
