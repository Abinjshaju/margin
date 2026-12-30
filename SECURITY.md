# Security policy

## Supported status

Margin runs on your own computer or private network; there is no hosted service. The current codebase receives security fixes on the latest branch only.

## Reporting a vulnerability

Do not publish a working exploit, API credential, private document, or sensitive log in a public issue. Contact the repository owner privately through the security-reporting method configured on the GitHub repository. If no private contact method is configured yet, withhold exploit details until one is available.

Include:

- Affected commit or version.
- Reproduction steps using non-sensitive test data.
- Expected and observed behavior.
- Impact and realistic attack conditions.
- A proposed mitigation, if known.

## Explicit deployment warning

Do not expose Margin to the public internet or an untrusted network. Library keys separate projects, but there is no TLS, no user accounts, no malware scanning and no quota per key. See [the complete security model](docs/security.md).
