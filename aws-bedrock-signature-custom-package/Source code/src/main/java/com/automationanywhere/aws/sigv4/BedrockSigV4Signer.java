package com.automationanywhere.aws.sigv4;

import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

/**
 * Generates AWS Signature Version 4 headers for POST requests to AWS Bedrock.
 * Pure JDK implementation (no AWS SDK needed); output matches botocore's SigV4Auth.
 */
public final class BedrockSigV4Signer {

    public static final String DEFAULT_SERVICE = "bedrock";
    private static final String ALGORITHM = "AWS4-HMAC-SHA256";
    private static final DateTimeFormatter AMZ_DATE =
            DateTimeFormatter.ofPattern("yyyyMMdd'T'HHmmss'Z'").withZone(ZoneOffset.UTC);

    private BedrockSigV4Signer() {
    }

    /** Result of a signing operation. */
    public static final class SignatureResult {
        private final String authorization;
        private final String amzDate;
        private final String contentSha256;

        SignatureResult(String authorization, String amzDate, String contentSha256) {
            this.authorization = authorization;
            this.amzDate = amzDate;
            this.contentSha256 = contentSha256;
        }

        public String getAuthorization() { return authorization; }
        public String getAmzDate() { return amzDate; }
        public String getContentSha256() { return contentSha256; }

        /** JSON with keys Authorization, x_amz_date, x_amz_content_sha256. */
        public String toJson() {
            return "{\"Authorization\": \"" + jsonEscape(authorization)
                    + "\", \"x_amz_date\": \"" + jsonEscape(amzDate)
                    + "\", \"x_amz_content_sha256\": \"" + jsonEscape(contentSha256) + "\"}";
        }
    }

    /** Signs for the "bedrock" service using the current UTC time. */
    public static SignatureResult sign(String accessKey, String secretKey, String sessionToken,
                                       String url, String region, String payload) {
        return sign(accessKey, secretKey, sessionToken, url, region, payload,
                DEFAULT_SERVICE, ZonedDateTime.now(ZoneOffset.UTC));
    }

    /** Convenience wrapper returning the JSON string, equivalent to the Python function. */
    public static String signToJson(String accessKey, String secretKey, String sessionToken,
                                    String url, String region, String payload) {
        return sign(accessKey, secretKey, sessionToken, url, region, payload).toJson();
    }

    /** Full-control overload (service name and timestamp), mainly for testing. */
    public static SignatureResult sign(String accessKey, String secretKey, String sessionToken,
                                       String url, String region, String payload,
                                       String service, ZonedDateTime now) {
        require(accessKey, "accessKey");
        require(secretKey, "secretKey");
        require(url, "url");
        require(region, "region");
        String body = payload == null ? "" : payload;
        String token = (sessionToken == null || sessionToken.trim().isEmpty()) ? null : sessionToken;

        // 1. SHA-256 of the exact payload
        String contentSha256 = hex(sha256(body.getBytes(StandardCharsets.UTF_8)));

        // 2. UTC timestamp (same value is used for signing and returned)
        String amzDate = AMZ_DATE.format(now);
        String dateStamp = amzDate.substring(0, 8);

        // 3. Host / path / query
        String rest = url.replace("https://", "").replace("http://", "");
        int slash = indexOfAny(rest, "/?#");
        String host = slash < 0 ? rest : rest.substring(0, slash);
        String pathAndQuery = slash < 0 ? "" : rest.substring(slash);
        int hash = pathAndQuery.indexOf('#');
        if (hash >= 0) pathAndQuery = pathAndQuery.substring(0, hash);
        int q = pathAndQuery.indexOf('?');
        String rawPath = q < 0 ? pathAndQuery : pathAndQuery.substring(0, q);
        String rawQuery = q < 0 ? "" : pathAndQuery.substring(q + 1);

        // 4. Headers to sign
        TreeMap<String, String> headers = new TreeMap<>();
        headers.put("host", host);
        headers.put("content-type", "application/json");
        headers.put("accept", "application/json");
        headers.put("x-amz-date", amzDate);
        headers.put("x-amz-content-sha256", contentSha256);
        if (token != null) headers.put("x-amz-security-token", token);

        StringBuilder canonicalHeaders = new StringBuilder();
        StringBuilder signed = new StringBuilder();
        for (Map.Entry<String, String> e : headers.entrySet()) {
            canonicalHeaders.append(e.getKey()).append(':')
                    .append(e.getValue().trim().replaceAll("\\s+", " ")).append('\n');
            if (signed.length() > 0) signed.append(';');
            signed.append(e.getKey());
        }

        // 5. Canonical request
        String canonicalRequest = "POST\n"
                + canonicalPath(rawPath) + "\n"
                + canonicalQuery(rawQuery) + "\n"
                + canonicalHeaders + "\n"
                + signed + "\n"
                + contentSha256;

        String scope = dateStamp + "/" + region + "/" + service + "/aws4_request";
        String stringToSign = ALGORITHM + "\n" + amzDate + "\n" + scope + "\n"
                + hex(sha256(canonicalRequest.getBytes(StandardCharsets.UTF_8)));

        byte[] kDate = hmac(("AWS4" + secretKey).getBytes(StandardCharsets.UTF_8), dateStamp);
        byte[] kRegion = hmac(kDate, region);
        byte[] kService = hmac(kRegion, service);
        byte[] kSigning = hmac(kService, "aws4_request");
        String signature = hex(hmac(kSigning, stringToSign));

        String authorization = ALGORITHM + " Credential=" + accessKey + "/" + scope
                + ", SignedHeaders=" + signed + ", Signature=" + signature;
        return new SignatureResult(authorization, amzDate, contentSha256);
    }

    // ---- helpers -------------------------------------------------------------------------

    private static String canonicalPath(String rawPath) {
        List<String> out = new ArrayList<>();
        for (String part : rawPath.split("/")) {
            if (part.isEmpty() || part.equals(".")) continue;
            if (part.equals("..")) {
                if (!out.isEmpty()) out.remove(out.size() - 1);
            } else {
                out.add(part);
            }
        }
        String path = "/" + String.join("/", out);
        if (rawPath.endsWith("/") && !path.endsWith("/")) path += "/";
        return uriEncode(path, true);
    }

    private static String canonicalQuery(String rawQuery) {
        if (rawQuery.isEmpty()) return "";
        List<String[]> pairs = new ArrayList<>();
        for (String kv : rawQuery.split("&")) {
            if (kv.isEmpty()) continue;
            int eq = kv.indexOf('=');
            String k = eq < 0 ? kv : kv.substring(0, eq);
            String v = eq < 0 ? "" : kv.substring(eq + 1);
            pairs.add(new String[]{
                    uriEncode(URLDecoder.decode(k, StandardCharsets.UTF_8), false),
                    uriEncode(URLDecoder.decode(v, StandardCharsets.UTF_8), false)});
        }
        pairs.sort(Comparator.<String[], String>comparing(p -> p[0]).thenComparing(p -> p[1]));
        StringBuilder sb = new StringBuilder();
        for (String[] p : pairs) {
            if (sb.length() > 0) sb.append('&');
            sb.append(p[0]).append('=').append(p[1]);
        }
        return sb.toString();
    }

    private static String uriEncode(String s, boolean keepSlash) {
        StringBuilder sb = new StringBuilder();
        for (byte b : s.getBytes(StandardCharsets.UTF_8)) {
            char c = (char) (b & 0xff);
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
                    || c == '-' || c == '_' || c == '.' || c == '~' || (keepSlash && c == '/')) {
                sb.append(c);
            } else {
                sb.append('%').append(String.format("%02X", b & 0xff));
            }
        }
        return sb.toString();
    }

    private static int indexOfAny(String s, String chars) {
        for (int i = 0; i < s.length(); i++) {
            if (chars.indexOf(s.charAt(i)) >= 0) return i;
        }
        return -1;
    }

    private static void require(String v, String name) {
        if (v == null || v.isEmpty()) throw new IllegalArgumentException(name + " must not be empty");
    }

    private static byte[] sha256(byte[] data) {
        try {
            return MessageDigest.getInstance("SHA-256").digest(data);
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    private static byte[] hmac(byte[] key, String data) {
        try {
            Mac mac = Mac.getInstance("HmacSHA256");
            mac.init(new SecretKeySpec(key, "HmacSHA256"));
            return mac.doFinal(data.getBytes(StandardCharsets.UTF_8));
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    private static String hex(byte[] bytes) {
        StringBuilder sb = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) sb.append(String.format("%02x", b & 0xff));
        return sb.toString();
    }

    private static String jsonEscape(String s) {
        StringBuilder sb = new StringBuilder();
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) sb.append(String.format("\\u%04x", (int) c)); else sb.append(c);
            }
        }
        return sb.toString();
    }
}
