<#
.SYNOPSIS
    Uploads a package JAR to Control Room and sets the status of the new version.

.DESCRIPTION
    1. Authenticates with POST /v2/authentication using a JSON body read from a local file.
    2. Uploads the JAR with POST /v2/packages/package/version (multipart form field "upload").
    3. Reads metaInfo.id, name and status from the upload response.
    4. If the uploaded version is already DEFAULT or ENABLED, stops.
    5. Otherwise checks whether a DEFAULT version of the same package name exists.
         - none exists -> sets the uploaded version to DEFAULT
         - one exists  -> sets the uploaded version to ENABLED

    Uses Invoke-WebRequest only (no curl.exe). Works in Windows PowerShell 5.1 and PowerShell 7+.
    The multipart body is built by hand so that it does not depend on the -Form parameter,
    which exists only in PowerShell 7+.
    Exit code 0 on success (including "nothing to do"), 1 on any failure.

.PARAMETER ControlRoomUrl
    Base URL of the Control Room, for example https://my-control-room.example.com

.PARAMETER AuthBodyFile
    Local JSON file with the login payload, for example: {"username":"<username>","password":"<password>"}

.PARAMETER JarFile
    Path to the package JAR to upload.

.EXAMPLE
    .\upload-package.ps1 -ControlRoomUrl https://my-control-room.example.com -AuthBodyFile .\login.json -JarFile .\mypackage.jar
#>
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$ControlRoomUrl,
    [Parameter(Mandatory = $true, Position = 1)][string]$AuthBodyFile,
    [Parameter(Mandatory = $true, Position = 2)][string]$JarFile
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

# Windows PowerShell 5.1 does not enable TLS 1.2 by default; PowerShell 7 ignores this setting.
try { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 } catch { }

# The progress bar makes Invoke-WebRequest very slow for large uploads in Windows PowerShell 5.1.
$ProgressPreference = 'SilentlyContinue'

function Fail([string]$Message) {
    [Console]::Error.WriteLine($Message)
    exit 1
}

# Calls Invoke-WebRequest and returns an object with Status (HTTP code, string) and Body (string).
# HTTP error codes (4xx/5xx) are returned to the caller instead of throwing, in both PowerShell editions.
function Invoke-Api {
    param(
        [Parameter(Mandatory = $true)][string]$Method,
        [Parameter(Mandatory = $true)][string]$Url,
        [hashtable]$Headers = @{},
        $Body = $null,
        [string]$ContentType = $null
    )
    $params = @{
        Uri             = $Url
        Method          = $Method
        Headers         = $Headers
        UseBasicParsing = $true
    }
    if ($null -ne $Body) { $params['Body'] = $Body }
    if ($ContentType) { $params['ContentType'] = $ContentType }

    try {
        $response = Invoke-WebRequest @params
        $content = $response.Content
        if ($content -is [byte[]]) { $content = [System.Text.Encoding]::UTF8.GetString($content) }
        if ($null -eq $content) { $content = '' }
        return [pscustomobject]@{ Status = [string][int]$response.StatusCode; Body = [string]$content }
    }
    catch {
        $resp = $_.Exception.Response
        if ($null -eq $resp) { Fail "Request failed for $Method ${Url}: $($_.Exception.Message)" }

        $status = [string][int]$resp.StatusCode
        $text = ''
        if ($_.ErrorDetails -and $_.ErrorDetails.Message) {
            # PowerShell 7+
            $text = $_.ErrorDetails.Message
        }
        elseif ($resp -is [System.Net.WebResponse]) {
            # Windows PowerShell 5.1
            try {
                $reader = New-Object System.IO.StreamReader($resp.GetResponseStream())
                $text = $reader.ReadToEnd()
                $reader.Close()
            } catch { $text = '' }
        }
        return [pscustomobject]@{ Status = $status; Body = $text }
    }
}

# Builds a multipart/form-data request body containing one file field.
function New-MultipartFileBody {
    param(
        [Parameter(Mandatory = $true)][string]$FieldName,
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string]$FileContentType = 'application/octet-stream'
    )
    $boundary = [Guid]::NewGuid().ToString('N')
    $fileName = [System.IO.Path]::GetFileName($FilePath).Replace('"', '_')
    $utf8 = New-Object System.Text.UTF8Encoding($false)

    $head = "--$boundary`r`n" +
            "Content-Disposition: form-data; name=`"$FieldName`"; filename=`"$fileName`"`r`n" +
            "Content-Type: $FileContentType`r`n`r`n"
    $tail = "`r`n--$boundary--`r`n"

    $stream = New-Object System.IO.MemoryStream
    try {
        $headBytes = $utf8.GetBytes($head)
        $fileBytes = [System.IO.File]::ReadAllBytes($FilePath)
        $tailBytes = $utf8.GetBytes($tail)
        $stream.Write($headBytes, 0, $headBytes.Length)
        $stream.Write($fileBytes, 0, $fileBytes.Length)
        $stream.Write($tailBytes, 0, $tailBytes.Length)
        return [pscustomobject]@{
            ContentType = "multipart/form-data; boundary=$boundary"
            Body        = $stream.ToArray()
        }
    }
    finally {
        $stream.Dispose()
    }
}

function Test-Success([string]$Status) { return $Status -match '^2\d\d$' }

function ConvertFrom-JsonSafe([string]$Text) {
    try { return ($Text | ConvertFrom-Json) } catch { return $null }
}

if (-not (Test-Path -LiteralPath $AuthBodyFile -PathType Leaf)) { Fail "Auth body file not found: $AuthBodyFile" }
if (-not (Test-Path -LiteralPath $JarFile -PathType Leaf)) { Fail "Jar file not found: $JarFile" }

$crUrl = $ControlRoomUrl.TrimEnd('/')
$authBodyPath = (Resolve-Path -LiteralPath $AuthBodyFile).Path
$jarPath = (Resolve-Path -LiteralPath $JarFile).Path

# 1. Authenticate
$authBody = [System.IO.File]::ReadAllText($authBodyPath)
$auth = Invoke-Api -Method POST -Url "$crUrl/v2/authentication" -Body $authBody -ContentType 'application/json'
if ($auth.Status -ne '200') { Fail "Authentication failed (HTTP $($auth.Status)): $($auth.Body)" }

$authJson = ConvertFrom-JsonSafe $auth.Body
$token = if ($authJson -and $authJson.PSObject.Properties['token']) { [string]$authJson.token } else { '' }
if ([string]::IsNullOrEmpty($token)) { Fail "Could not find token in authentication response: $($auth.Body)" }
Write-Host 'Authenticated.'

$authHeaders = @{ 'X-Authorization' = $token }

# 2. Upload the package jar
$multipart = New-MultipartFileBody -FieldName 'upload' -FilePath $jarPath -FileContentType 'application/java-archive'
$upload = Invoke-Api -Method POST -Url "$crUrl/v2/packages/package/version" -Headers $authHeaders `
    -Body $multipart.Body -ContentType $multipart.ContentType
Write-Host "Upload HTTP status: $($upload.Status)"
Write-Host $upload.Body
if (-not (Test-Success $upload.Status)) { exit 1 }

# 3. Read id, name and status of the uploaded version from metaInfo
$uploadJson = ConvertFrom-JsonSafe $upload.Body
$metaInfo = if ($uploadJson -and $uploadJson.PSObject.Properties['metaInfo']) { $uploadJson.metaInfo } else { $null }
if (-not $metaInfo -or -not $metaInfo.PSObject.Properties['id']) { Fail 'Could not find metaInfo.id in upload response' }

$packageId = [string]$metaInfo.id
$packageName = if ($metaInfo.PSObject.Properties['name']) { [string]$metaInfo.name } else { '' }
$packageStatus = if ($metaInfo.PSObject.Properties['status']) { [string]$metaInfo.status } else { '' }
$statusLabel = if ($packageStatus) { $packageStatus } else { 'unknown' }
Write-Host "Uploaded package version id: $packageId, status: $statusLabel"

# If the uploaded version is already DEFAULT or ENABLED, nothing more to do.
if ($packageStatus -eq 'DEFAULT' -or $packageStatus -eq 'ENABLED') {
    Write-Host "Status is already $packageStatus; nothing more to do."
    exit 0
}

# 4. Check whether a DEFAULT version of a package with the same name exists
if ([string]::IsNullOrEmpty($packageName)) { Fail 'Could not find metaInfo.name in upload response' }

$filter = [ordered]@{
    filter = [ordered]@{
        operator = 'and'
        operands = @(
            [ordered]@{ operator = 'eq'; field = 'name'; value = $packageName },
            [ordered]@{ operator = 'eq'; field = 'status'; value = 'DEFAULT' }
        )
    }
    page = [ordered]@{ offset = 0; length = 1 }
}
$filterJson = $filter | ConvertTo-Json -Depth 6 -Compress

$lookup = Invoke-Api -Method POST -Url "$crUrl/v2/packages/package/version/list" -Headers $authHeaders `
    -Body $filterJson -ContentType 'application/json'
Write-Host "Default-version lookup HTTP status: $($lookup.Status)"
if (-not (Test-Success $lookup.Status)) { Fail $lookup.Body }

$lookupJson = ConvertFrom-JsonSafe $lookup.Body
if (-not $lookupJson -or -not $lookupJson.PSObject.Properties['page']) {
    Fail "Could not read page from response: $($lookup.Body)"
}
# protobuf JSON omits zero-valued fields, so a missing totalFilter means 0 matches
$page = $lookupJson.page
$defaultCount = if ($page.PSObject.Properties['totalFilter']) { [int64]$page.totalFilter } else { 0 }
Write-Host "DEFAULT versions of package '$packageName': $defaultCount"

# 5. No DEFAULT exists -> make the uploaded version DEFAULT; otherwise ENABLED
if ($defaultCount -eq 0) {
    $nameEnc = [System.Uri]::EscapeDataString($packageName)
    $result = Invoke-Api -Method PUT -Url "$crUrl/v2/packages/package/$nameEnc/default/version/$packageId" -Headers $authHeaders
    Write-Host "Set DEFAULT HTTP status: $($result.Status)"
}
else {
    $result = Invoke-Api -Method PUT -Url "$crUrl/v2/packages/package/version/$packageId/status/ENABLED" -Headers $authHeaders
    Write-Host "Set ENABLED HTTP status: $($result.Status)"
}
Write-Host $result.Body

if (Test-Success $result.Status) { exit 0 } else { exit 1 }