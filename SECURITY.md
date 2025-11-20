# Security Policy

## ⚠️ EXPERIMENTAL SOFTWARE WARNING

**DeepLeague 2025 is experimental software that has NOT been thoroughly tested or audited for security vulnerabilities.**

- This software is for EDUCATIONAL and RESEARCH use only
- Do NOT use in production environments
- Do NOT process sensitive or confidential data
- Do NOT expose the API server to the internet without proper security measures

## Supported Versions

| Version | Status | Support |
| ------- | ------ | ------- |
| 2.0.x   | Experimental | Security fixes only |
| < 2.0   | Legacy | No support |

## Reporting a Vulnerability

If you discover a security vulnerability, please:

### For Critical Security Issues

**DO NOT** open a public GitHub issue.

Instead, please email: [your-email@example.com]

Include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

We will respond within 48 hours.

### For Non-Critical Issues

Open a GitHub issue with:
- Label: `security`
- Detailed description
- Steps to reproduce

## Known Security Considerations

### API Server (FastAPI)

⚠️ **The default configuration is NOT production-ready:**

1. **CORS is set to allow all origins** (`allow_origins=["*"]`)
   - Change this in production
   - Configure specific allowed origins

2. **No authentication/authorization**
   - API endpoints are publicly accessible
   - Add auth middleware before exposing

3. **No rate limiting**
   - API can be spammed
   - Implement rate limiting for production

4. **Debug mode may be enabled**
   - Check `reload=False` in production
   - Set `log_level="INFO"` or higher

### Electron App

⚠️ **Security best practices:**

1. **Context isolation is enabled** ✅
   - IPC is properly sandboxed
   - Renderer cannot access Node.js directly

2. **Node integration is disabled** ✅
   - Good security practice

3. **Content Security Policy**
   - Not yet implemented ⚠️
   - Should add CSP headers

### Python Backend

⚠️ **Security considerations:**

1. **File operations**
   - User can select arbitrary files
   - Validate file paths and types
   - Prevent directory traversal attacks

2. **Model loading**
   - Loading untrusted .pt files can execute arbitrary code
   - Only load models from trusted sources
   - Pickle vulnerability in PyTorch

3. **Video processing**
   - Malicious video files could exploit OpenCV
   - Validate and sanitize inputs

4. **Subprocess execution**
   - Screen capture uses mss library
   - Ensure no command injection vectors

## Security Best Practices for Users

### DO ✅

- Run the app locally only
- Keep dependencies updated
- Use virtual environments
- Validate downloaded models
- Review code before running
- Keep API server on localhost
- Use firewall to block external access

### DON'T ❌

- Expose API server to the internet
- Load untrusted model files
- Process videos from untrusted sources
- Run with elevated/root privileges
- Store sensitive data in the app
- Use in production without security review
- Share API keys or credentials in code

## Dependency Security

### Python Dependencies

```bash
# Check for known vulnerabilities
pip install safety
safety check

# Update dependencies
pip install --upgrade -r requirements.txt
```

### Node.js Dependencies

```bash
# Check for vulnerabilities
npm audit

# Fix vulnerabilities
npm audit fix

# Update dependencies
npm update
```

## Security Roadmap

Future security improvements planned:

- [ ] Add Content Security Policy (CSP)
- [ ] Implement API authentication
- [ ] Add rate limiting
- [ ] Input validation middleware
- [ ] Secure file upload handling
- [ ] Model signature verification
- [ ] Encrypted configuration storage
- [ ] Security audit
- [ ] Penetration testing

## Responsible Disclosure

We appreciate responsible disclosure of security vulnerabilities.

**Timeline:**
1. Report received → Acknowledged within 48 hours
2. Issue confirmed → We'll work on a fix
3. Fix ready → Private notification to reporter
4. Fix released → Public disclosure (with credit)

## Security Hall of Fame

Thank you to security researchers who responsibly disclosed issues:

- (None yet - be the first!)

## Legal

By reporting security issues, you agree to:
- Allow us reasonable time to fix the issue
- Not publicly disclose until fix is released
- Not exploit the vulnerability maliciously

See [DISCLAIMER.md](DISCLAIMER.md) for full legal terms.

---

**Remember**: This is educational software. Use responsibly and ethically.

**Last Updated**: January 2025
