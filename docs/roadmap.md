# Roadmap

Each stage ends in something that works and has been measured. Nothing is added only to make the architecture look larger.

## Done

- **Search quality.** A repeatable benchmark, with faster search. Shorter passages were tried and rejected. [Report](evaluation/stage-1.md)
- **Better answers.** Search in steps and surrounding text. [Report](evaluation/stage-1b.md)
- **A growing library.** Postgres, Qdrant, a background worker, keys per project, search across documents and a library screen. [Report](evaluation/stage-2.md)
- **Easy to connect.** A Python client and an MCP server. [Guide](connect.md)
- **Safer under load and failure.** Stored responses, access groups, filters, time limits, a fallback model and an optional answer check. [Operations](operations.md#response-cache)

## Next

- **The full benchmark.** Import all 500,000 documents, account for every one, and publish quality, speed, memory and disk use.
- **More file types.** Word, PowerPoint, Excel, HTML, email and scanned PDFs, each with a labelled test set and a citation that opens at the right place.
- **Production use.** User accounts, an audit log, monitoring, usage limits, and tested backup and restore.
- **Scale.** Quality, speed, memory and cost at 100 thousand, 1 million and 10 million passages.

## Smaller improvements

- End-to-end tests in a real browser against a running stack.
- A smaller first download for the web app, by loading the PDF viewer only when it is needed.
- Measuring the answer check on the benchmark, and a prompt rule against planted instructions.
- Exact highlight positions saved at import, instead of matching text.
- Security scans of dependencies and images in CI.

## Needed before the public internet

User accounts, TLS, managed secrets, quotas per key, backups, malware scanning, and a privacy policy. [Security](security.md) has the details.

## What grows first

One Postgres, one Qdrant, one API and one worker share 2 GB. When measurements ask for more, the worker comes first, since several can share the queue, and then Qdrant's memory. After that come API replicas, object storage for original files and dedicated model servers.
