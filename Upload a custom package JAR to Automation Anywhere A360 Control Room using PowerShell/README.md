# Upload a Custom Package JAR to Automation Anywhere A360 Control Room using PowerShell

This PowerShell script automates the deployment of custom package JAR files to Automation Anywhere A360 Control Room. It handles authentication, upload, and intelligent status management of package versions.

## 📋 Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Configuration](#configuration)
- [How It Works](#how-it-works)
- [Security Best Practices](#security-best-practices)

## 🎯 Overview

This script provides automated deployment capabilities for Automation Anywhere package JARs with the following features:

- ✅ Automated authentication with A360 Control Room
- ✅ JAR file upload via multipart form-data
- ✅ Intelligent version status management (DEFAULT/ENABLED)
- ✅ Compatible with Windows PowerShell 5.1 and PowerShell 7+
- ✅ Exit codes for CI/CD integration (0 = success, 1 = failure)

## 📦 Prerequisites

Before running this script, ensure you have:

### Required Software
- **Windows PowerShell 5.1** or **PowerShell 7+**
- **Network access** to your A360 Control Room instance

### Required Files
1. **Package JAR file** - Your custom Automation Anywhere package (`.jar`)
2. **Authentication credentials** - Valid A360 Control Room username and password

### Required Information
- **Control Room URL** - Base URL of your A360 instance
  - Example: `https://your-instance.automationanywhere.digital`

## 🚀 Quick Start

### Step 1: Clone or Download This Repository

```bash
git clone https://github.com/your-username/aa-package-uploader.git
cd aa-package-uploader
```

### Step 2: Create Authentication File

Create a `login.json` file with your credentials:

```json
{
  "username": "your-username",
  "password": "your-password"
}
```

⚠️ **Important:** Add `login.json` to `.gitignore` to prevent credential exposure!

### Step 3: Run the Script

```powershell
.\test.ps1 -ControlRoomUrl "https://your-instance.automationanywhere.digital" -AuthBodyFile ".\login.json" -JarFile ".\path\to\your-package.jar"
```

## 📖 Usage

### Basic Command

```powershell
.\test.ps1 -ControlRoomUrl <URL> -AuthBodyFile <path> -JarFile <path>
```

### Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `ControlRoomUrl` | String | ✅ Yes | Base URL of your A360 Control Room |
| `AuthBodyFile` | String | ✅ Yes | Path to JSON file containing login credentials |
| `JarFile` | String | ✅ Yes | Path to the package JAR file to upload |

### Example

```powershell
.\test.ps1 `
  -ControlRoomUrl "https://your-instance.automationanywhere.digital" `
  -AuthBodyFile ".\login.json" `
  -JarFile "C:\packages\YourPackage-1.0.0.jar"
```

## ⚙️ Configuration

### Authentication File Format

Create a `login.json` file in the following format:

```json
{
  "username": "your-username-or-email",
  "password": "your-secure-password"
}
```

## 🔄 How It Works

The script follows this workflow:

### 1. **Authentication**
- Reads credentials from `login.json`
- Authenticates with `POST /v2/authentication`
- Retrieves authentication token

### 2. **Upload Package**
- Uploads JAR file using multipart form-data
- Posts to `POST /v2/packages/package/version`
- Receives package metadata (ID, name, status)

### 3. **Status Check**
- If uploaded version is already `DEFAULT` or `ENABLED` → Done
- Otherwise, proceeds to status management

### 4. **Version Management**
- Checks if a `DEFAULT` version exists for the package
- **If no DEFAULT exists** → Sets uploaded version to `DEFAULT`
- **If DEFAULT exists** → Sets uploaded version to `ENABLED`

### 5. **Exit**
- Exit code `0` = Success
- Exit code `1` = Failure

## 🔒 Security Best Practices

### 1. **Protect Credentials**

❌ **Never commit `login.json` to version control!**

```gitignore
# Add to .gitignore
login.json
credentials*.json
```

### 2. **Use Environment Variables (Advanced)**

For CI/CD pipelines, use environment variables instead of JSON files:

```powershell
$authBody = @{
    username = $env:AA_USERNAME
    password = $env:AA_PASSWORD
} | ConvertTo-Json
```

### 3. **Use Service Accounts**

- Create dedicated service accounts for automation
- Assign minimum required permissions
- Rotate passwords regularly

### 4. **Secure Storage**

- Store `login.json` in encrypted directories
- Use Windows Credential Manager for sensitive data
- Delete credentials after use in temporary environments

### 5. **Network Security**

- Always use HTTPS endpoints
- Verify Control Room SSL certificates
- Use VPN for external access

---

