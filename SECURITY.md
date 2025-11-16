# Security Policy

## Supported Versions

We provide security updates for the following versions:

| Version | Supported          |
| ------- | ------------------ |
| Latest  | :white_check_mark: |
| Older   | :x:                |

## Security Measures Implemented

### 1. Dependency Security

All dependencies have been updated to versions without known vulnerabilities:

- **TensorFlow**: Updated to ≥2.13.0 (includes fixes for CVE-2023-25659, CVE-2023-25660, and others)
- **Pillow**: Updated to ≥10.0.1 (includes fixes for CVE-2023-44271, CVE-2023-50447, and others)
- **NumPy**: Updated to ≥1.23.5 (compatible with Python 3.11+)
- **OpenCV**: Updated to ≥4.8.0 (includes security fixes)
- **yt-dlp**: Replaced deprecated youtube-dl with actively maintained yt-dlp

### 2. Input Validation

The codebase includes input validation for:

- **Time format validation**: YouTube VOD timestamps are validated using regex patterns (HH:MM:SS format)
- **File path validation**: Paths are sanitized and validated before use
- **File type validation**: MP4 files are checked for correct extensions
- **Directory validation**: Image folder paths are verified to be valid directories

### 3. Secure Subprocess Usage

All subprocess calls follow security best practices:

- **List arguments**: Commands are passed as lists (not shell strings) to prevent shell injection
- **Error handling**: Proper exception handling for subprocess failures
- **Return code checking**: Process exit codes are checked and handled appropriately
- **No shell=True**: Shell execution is never enabled, preventing command injection

Example of secure subprocess usage:
```python
try:
    result = subprocess.run(
        ['ffmpeg', '-i', input_file, '-ss', start_time, '-to', end_time, '-c', 'copy', output_file],
        check=True,
        capture_output=True,
        text=True
    )
except subprocess.CalledProcessError as e:
    print(f"Error: Process failed with exit code {e.returncode}")
    sys.exit(1)
```

### 4. Path Sanitization

All file paths are properly handled:

- **os.path.join()**: Used instead of string concatenation to prevent path traversal
- **os.path.abspath()**: Absolute paths are used to avoid ambiguity
- **Path existence checks**: Files and directories are verified to exist before access
- **Environment variables**: Data paths can be configured via environment variables with safe defaults

### 5. Safe File Operations

File operations follow best practices:

- **Context managers**: Files are opened using `with` statements for automatic cleanup
- **Exception handling**: File operations include proper error handling
- **Temporary files**: Temporary video files are cleaned up after processing
- **Output validation**: Output directories are created safely with os.makedirs(exist_ok=True)

## Known Security Considerations

### 1. YouTube Downloads

When downloading YouTube videos, users should:

- Only download videos they have permission to use
- Be aware that downloaded content is cached locally
- Ensure they have sufficient disk space
- Understand that external URLs could potentially be malicious

### 2. Model Weights

When downloading pre-trained model weights:

- Verify the source of the weights (use official S3 URLs provided in documentation)
- Check file integrity if possible (SHA256 checksums)
- Be aware that model weights could theoretically contain backdoors

### 3. Video Processing

When processing videos:

- Ensure videos come from trusted sources
- Be aware that video processing can consume significant system resources
- Large videos may cause memory exhaustion

### 4. External Dependencies

The project relies on external tools:

- **ffmpeg**: Must be installed separately and available in PATH
- **yt-dlp**: Used for YouTube downloads
- Ensure these tools are obtained from official sources

## Reporting a Vulnerability

If you discover a security vulnerability, please:

1. **DO NOT** open a public GitHub issue
2. Email the maintainers privately with details
3. Include steps to reproduce if possible
4. Allow reasonable time for a fix before public disclosure

We will:

- Acknowledge receipt of your vulnerability report
- Provide an estimated timeline for a fix
- Notify you when the vulnerability is fixed
- Credit you in the security advisory (if desired)

## Security Best Practices for Users

### Installation

```bash
# Use virtual environment to isolate dependencies
python -m venv deepleague_env
source deepleague_env/bin/activate

# Install dependencies from requirements.txt
pip install -r requirements.txt

# Verify installation
python verify_setup.py
```

### Running the Application

```bash
# Set custom data path via environment variable
export DEEPLEAGUE_DATA_PATH=/path/to/secure/location

# Run with proper permissions (avoid running as root)
python launcher.py
```

### Regular Updates

Keep dependencies updated:

```bash
# Update pip itself
pip install --upgrade pip

# Update all dependencies to latest secure versions
pip install --upgrade -r requirements.txt
```

### Monitoring

Check for security updates regularly:

```bash
# Use pip-audit to check for known vulnerabilities
pip install pip-audit
pip-audit

# Or use safety
pip install safety
safety check
```

## Security Checklist

- [x] All dependencies updated to secure versions
- [x] Input validation implemented
- [x] Subprocess calls secured (no shell injection)
- [x] Path traversal prevention
- [x] Proper error handling
- [x] File operations use safe practices
- [x] Environment variables supported for configuration
- [x] No hardcoded credentials or secrets
- [x] Secure defaults for all configurations
- [x] Documentation includes security best practices

## Additional Security Resources

- [OWASP Top 10](https://owasp.org/www-project-top-ten/)
- [Python Security Best Practices](https://python.readthedocs.io/en/stable/library/security_warnings.html)
- [TensorFlow Security](https://github.com/tensorflow/tensorflow/blob/master/SECURITY.md)
- [Bandit - Python Security Linter](https://bandit.readthedocs.io/)

## Automated Security Scanning

Consider using these tools for ongoing security:

```bash
# Install security scanning tools
pip install bandit safety pip-audit

# Run Bandit for code security issues
bandit -r YAD2K/ -ll

# Check for known vulnerabilities
pip-audit
safety check

# Keep dependencies updated
pip list --outdated
```

## Contact

For security-related questions or concerns, please open a GitHub issue (for non-sensitive matters) or contact the maintainers directly.

---

**Last Updated**: November 2024
**Version**: 1.0
