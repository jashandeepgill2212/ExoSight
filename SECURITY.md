# Security Policy

**ExoSight** is an independent research and portfolio platform for automated screening of NASA Kepler DR25 exoplanet transit light curves. Security reports from researchers, developers, and users are welcome and appreciated when submitted responsibly.

---

## Supported Versions

Security updates are considered only for the currently deployed public version and the latest state of the `main` branch in this repository:

| Version / Target | Status |
| :--- | :--- |
| Latest `main` branch (`https://github.com/jashandeepgill2212/ExoSight`) | Maintained on a best-effort basis |
| Live public deployment (Vercel frontend & Render CPU backend) | Maintained on a best-effort basis |
| Older commits, forks, or historical research snapshots | Not supported |

ExoSight is a portfolio and research project. No long-term support (LTS) commitment, maintenance schedule, or guaranteed fix window is provided.

---

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately using **GitHub Private Vulnerability Reporting** on the repository:

1. Open the repository Security tab: https://github.com/jashandeepgill2212/ExoSight/security
2. Select **Report a vulnerability** (under GitHub's private advisory reporting flow).

**Do not** open public GitHub issues, pull requests, or discussions for unpatched security vulnerabilities. No separate email address or alternative reporting channel is maintained for this project.

To help evaluate the report efficiently, please include:

- A concise description of the vulnerability.
- The affected component, file, route, or endpoint.
- Clear step-by-step reproduction instructions.
- Expected behavior versus observed behavior.
- A brief impact assessment.
- Relevant screenshots or sanitized logs, if available.

**Please do not include** passwords, API keys, tokens, credentials, personal data, or other secrets in public issues—and sanitize any sensitive details before attaching logs or screenshots.

---

## Responsible Testing & Disclosure Guidelines

When researching or reporting a potential issue, please:

- Do not publicly disclose an unpatched vulnerability before it has been reviewed and addressed.
- Do not access, alter, or delete data belonging to other users or systems.
- Do not perform destructive testing, state corruption, or data exfiltration.
- Do not conduct denial-of-service (DoS), stress, or high-volume automated testing against the live deployment.
- Do not exploit a vulnerability beyond the minimum needed to demonstrate the issue.

Reports are reviewed on a best-effort basis. Because ExoSight is an individual portfolio and research project, no specific response-time SLA or guaranteed remediation timeline is promised.

---

## Existing Security Controls

The repository and deployed services implement the following defense-in-depth protections. These controls reduce common web and API risks, **but do not guarantee that the application is completely free of vulnerabilities**:

- **HTTP Security Headers:** Defensive response headers (including `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy`) applied across frontend and backend responses, plus `Cache-Control: no-store` on dynamic/sensitive backend endpoints.
- **Conditional HSTS:** `Strict-Transport-Security` is emitted on the backend only when HTTPS is established directly or via a single validated `X-Forwarded-Proto: https` header under trusted proxy configuration.
- **Scoped Report Framing:** The print-ready HTML scientific report endpoint applies a scoped Content Security Policy (`frame-ancestors`) restricted strictly to the production frontend origin.
- **CORS Origin Allowlisting:** Explicit origin allowlisting without wildcard origins or credentialed cross-origin requests.
- **Trusted Proxy Handling:** Forwarding headers are ignored by default and only honored when `TRUST_PROXY_HEADERS` is explicitly enabled behind the reverse proxy (restricting client-IP extraction to a single validated `CF-Connecting-IP` header).
- **Request Body-Size Limits:** Pure-ASGI streaming limits returning HTTP `413` for oversized payloads on prediction and analysis endpoints (paired with client-side CSV size and type validation).
- **Rate Limiting:** Bounded per-IP in-memory rate limits separating general, prediction, and expensive analysis/report endpoints.
- **Concurrency Admission Control:** Per-process concurrency gating limiting simultaneous expensive analysis and report operations.
- **Frontend Transient `503` Retry Handling:** Bounded single automatic retry strictly for transient HTTP `503` responses (excluding intentionally disabled free-tier routes, `4xx`, `429`, `500`, timeouts, and user-aborted requests).
- **GitHub Actions CI:** Automated checks on pushes and pull requests to `main` covering locked backend dependencies, clean-checkout pytest verification, frontend lint/typecheck/unit tests/production build, and PostCSS override checks.
- **CodeQL Analysis:** Automated static code analysis enabled through GitHub default setup.
- **Dependency Auditing:** Locked production dependency manifests and automated `npm audit` checks in CI.

---

## Scope & Limitations

- **Research & educational scope:** ExoSight is an experimental transit-screening platform built for scientific exploration and portfolio demonstration.
- **Not scientific confirmation:** Model outputs are automated screening scores derived from limited subsets of NASA Kepler data and must not be treated as confirmation or disproof of an exoplanet.
- **Not safety-critical:** ExoSight is not designed, tested, or certified for safety-critical, operational aerospace, or production-critical decision systems.
- **No SLA or availability guarantee:** Hosting runs on free-tier infrastructure (Render Free backend may sleep after inactivity and has limited compute/memory resources). Uninterrupted uptime is not guaranteed.
- **No compliance claim:** No formal security audit certification or regulatory compliance standard is claimed.

---

## Third-Party Services & Dependencies

ExoSight relies on external platforms, public scientific archives, and open-source libraries that are operated independently of this repository:

- **GitHub** (source hosting, private vulnerability reporting, CI, and CodeQL)
- **Vercel** (frontend hosting)
- **Render** (backend CPU hosting)
- **NASA Exoplanet Archive & STScI/MAST** (public astronomical catalogues and Kepler light-curve data)
- **Third-party open-source dependencies** (Python and JavaScript ecosystems)

This repository does not control or take responsibility for third-party infrastructure. Suspected vulnerabilities in any external hosting platform, data service, or upstream open-source library should also be reported directly through that provider's official security reporting channel.
