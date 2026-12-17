# AiDotNet.Serving Configuration Guide

## Azure App Service Environment Variables

### Database Connection

| Variable | Required | Description |
|----------|----------|-------------|
| `ServingPersistenceOptions__Provider` | No | Database provider: `Sqlite` (default), `PostgreSql`, `SqlServer`, `MySql` |
| `ServingPersistenceOptions__ConnectionString` | No | EF Core connection string. Empty with SQLite uses `data/aidn-serving.db` beside the app |
| `ServingPersistenceOptions__MySqlServerVersion` | No | MySQL server version, e.g. `8.0.21` (default `8.0.0`) |
| `ServingPersistenceOptions__MigrateOnStartup` | No | Apply EF Core migrations before the server accepts requests (default `true`) |

Example (PostgreSQL):
```
ServingPersistenceOptions__Provider=PostgreSql
ServingPersistenceOptions__ConnectionString=Host=myserver;Database=aidotnet;Username=app;Password=secret
```

### Stripe Payment Integration

| Variable | Required | Description |
|----------|----------|-------------|
| `Stripe__SecretKey` | Yes | Stripe secret API key (`sk_live_...` or `sk_test_...`) |
| `Stripe__WebhookSigningSecret` | Yes | Stripe webhook endpoint signing secret (`whsec_...`) |
| `Stripe__ProPriceId` | Yes | Stripe Price ID for Pro tier monthly (`price_...`) |
| `Stripe__ProAnnualPriceId` | Yes | Stripe Price ID for Pro tier annual (`price_...`) |
| `Stripe__EnterprisePriceId` | Yes | Stripe Price ID for Enterprise tier (`price_...`) |
| `Stripe__SuccessUrl` | Yes | Redirect URL after successful checkout |
| `Stripe__CancelUrl` | Yes | Redirect URL after cancelled checkout |

### Authentication

Every endpoint except `/health`, Stripe checkout/webhook and license validation needs an API key or, when enabled, a
JWT. The `ServingSecurity` section is validated at startup: an invalid value stops the server with an error naming it.

**API keys.** A key has the form `aidn.<keyId>.<secret>` and is sent in the API key header or as
`Authorization: Bearer <key>`. Keys created through `POST /api/admin/api-keys` live in the database. Config-backed
(static) keys hold only a PBKDF2-SHA256 hash; mint one, with its configuration entry, with
`StaticApiKeys.Generate(...)`. A static entry decides its own key id: wrong secret, `Revoked` or a past `ExpiresAt` refuse it.

| Variable | Required | Description |
|----------|----------|-------------|
| `ServingSecurity__ApiKeys__HeaderName` | No | API key header (default `X-AiDotNet-ApiKey`). The legacy `ApiKeyAuthenticationOptions__HeaderName` still overrides it, with a startup warning |
| `ServingSecurity__ApiKeys__Pbkdf2Iterations` | No | PBKDF2 iterations for newly created keys (default 600,000; existing keys keep theirs) |
| `ServingSecurity__ApiKeys__HmacSecrets__0` | No | HMAC secrets, newest first. When set, every static key must carry `HmacIdBase64` = HMAC-SHA256(secret, keyId) under one of them |
| `ServingSecurity__ApiKeys__StaticApiKeys__0__Prefix` | No | Static key id, then `__HmacIdBase64`, `__Pbkdf2SaltBase64`, `__Pbkdf2HashBase64`, `__Pbkdf2Iterations`, `__Tier` (`Free`, `Premium` = Pro, `Enterprise`), `__Scopes` (optional, e.g. `All` or `Inference, Admin`; defaults to the tier's scopes, which never include `Admin`), `__ExpiresAt`, `__Revoked` |

**JWT.** With `Enabled`, a bearer token that is not an `aidn.` key is validated as a JWT, against an OpenID Connect
authority or a symmetric signing key. Claim names are kept as issued.

| Variable | Required | Description |
|----------|----------|-------------|
| `ServingSecurity__JwtAuthentication__Enabled` | No | Accept JWT bearer callers (default `false`) |
| `ServingSecurity__JwtAuthentication__Authority` | One of these two | OAuth2/OIDC authority URL (signing keys and issuer from its metadata) |
| `ServingSecurity__JwtAuthentication__SigningKey` | One of these two | Symmetric HMAC-SHA256 key, base64 or UTF-8, at least 32 bytes |
| `ServingSecurity__JwtAuthentication__Issuer` | With `SigningKey` | Expected issuer (overrides the authority's when both are set) |
| `ServingSecurity__JwtAuthentication__Audience` | Yes, when enabled | Expected audience |
| `ServingSecurity__JwtAuthentication__RequireHttpsMetadata` | No | Fetch authority metadata over HTTPS only (default `true`) |
| `ServingSecurity__Jwt__TierClaimType` | No | Claim holding the caller's tier, `Free`/`Pro`/`Enterprise` (default `tier`) |
| `ServingSecurity__Admin__ClaimType` / `__ClaimValue` | No | Claim that grants a JWT caller the admin endpoints (default `role` = `admin`). API keys need the `Admin` scope |

**Authorization.** Each endpoint needs one scope:

| Scope | Endpoints |
|-------|-----------|
| `Admin` | `/api/admin/*`, loading (`POST /api/models`) and unloading (`DELETE /api/models/{name}`) models |
| `Inference` | Inference, generation, embeddings, OpenAI/Anthropic-compatible routes, program synthesis, `GET /api/models` |
| `Federated` | `/api/federated/*` |
| `ArtifactDownload` | `GET /api/models/{name}/artifact`, `GET /api/federated/runs/{id}/artifact` (also needs `Federated`) |
| `ArtifactKeyRelease` | `POST .../artifact/key` on models and federated runs |

API keys hold the scopes they were created with; without explicit `Scopes`, a key gets its tier's defaults: Free =
`Inference, Federated`; Pro adds `ArtifactDownload, ArtifactKeyRelease`; Enterprise = every scope except `Admin`.
`Admin` is never a tier default, so an administrator key must be created with it (`"Scopes": "All"`, or
`__Scopes` on a static key). JWT callers get their tier's default scopes, unless the token's `scope`/`scp` claim names
scopes from the table, which then limits it to those (a token can never grant itself `Admin`). Callers with `Admin`
pass every scope check. Tier rules (artifact access, attestation) still apply on top of the scopes.

A federated run belongs to the caller that created it, and each client id to the caller that joined with it: only the
creator (or an administrator) aggregates rounds, only a client's own caller reads its parameters or submits its
updates, and run status and artifacts are limited to the creator, joined callers and administrators. Participants
receive the model weights, so only callers whose tier may download the model artifact (Pro and up) or administrators
can create runs.

### Secrets

Any setting can hold a secret reference instead of the secret: `secret://env/NAME` reads an environment variable, and
`secret://file/name` reads `<FileDirectory>/name` (the Docker / Kubernetes secrets layout, for example `/run/secrets`).
References are resolved once at startup. A reference that cannot be resolved stops the server with an error naming
the setting, never the secret. Other stores (Key Vault, Vault, Secrets Manager) plug in as `ISecretProvider`
implementations: start the host with `Program.Run(args, new ISecretProvider[] { vault })` instead of `Main`, and
reference the secrets as `secret://<Scheme>/<name>`. Standard ASP.NET Core configuration providers also work.

| Variable | Default | Description |
|----------|---------|-------------|
| `ServingSecurity__Secrets__FileDirectory` | unset | Directory for `secret://file/...`; the file provider is off when unset |
| `ServingSecurity__Secrets__MaxFileBytes` | `65536` | Largest secret file accepted |
| `ServingSecurity__Secrets__RequireSecretReferences` | `false` | Refuse literal values in the secret settings (JWT signing keys, API key HMAC secrets, Stripe keys). Turn it on in production |

**Key rotation.** Each verification secret has a list of previous values that are still accepted:
`ServingSecurity__JwtAuthentication__PreviousSigningKeys__0`, `ServingSecurity__ApiKeys__HmacSecrets__N` (newest first)
and `Stripe__PreviousWebhookSigningSecrets__0`. To rotate: make the new secret current, move the old one to the
previous list, restart, and remove it once nothing signed with it is in flight (JWTs expired, Stripe rolled over).

Static API keys need one more step. Each entry stores `HmacIdBase64` = HMAC-SHA256(secret, keyId), computed under
one HMAC secret, and a key is accepted only while that secret is still listed. Before removing the old HMAC secret,
recompute every static key's `HmacIdBase64` under the new one (`StaticApiKeys.ComputeHmacIdBase64(newSecret, keyId)`)
and deploy those values. Otherwise the keys stamped under the old secret stop authenticating.

### Rate Limiting

Sliding-window limits per client IP address. A rejected request gets `429 Too Many Requests` and a `Retry-After`
header. Every value is validated at startup.

| Variable | Default | Description |
|----------|---------|-------------|
| `ServingSecurity__RateLimiting__LicenseValidation__Enabled` | `true` | Limit `POST /api/licenses/validate`, the anonymous endpoint where the license key is the only credential |
| `ServingSecurity__RateLimiting__LicenseValidation__PermitLimit` | `30` | Requests per client per window |
| `ServingSecurity__RateLimiting__LicenseValidation__Window` | `00:01:00` | Window length (greater than zero, at most one day) |
| `ServingSecurity__RateLimiting__LicenseValidation__SegmentsPerWindow` | `6` | Segments the window slides by |
| `ServingSecurity__RateLimiting__LicenseValidation__QueueLimit` | `0` | Requests over the limit that wait instead of being rejected |
| `ServingSecurity__RateLimiting__Global__Enabled` | `false` | Limit every request (except `/health`) before authentication runs. The other `Global__*` settings mirror the ones above (default 600 per minute) |

The client is identified by `HttpContext.Connection.RemoteIpAddress`. Behind a reverse proxy, list the proxy before
turning on the global limit, or every client shares the proxy's bucket:

| Variable | Default | Description |
|----------|---------|-------------|
| `ServingSecurity__ForwardedHeaders__Enabled` | `false` | Take the client address from `X-Forwarded-For` on connections from a listed proxy |
| `ServingSecurity__ForwardedHeaders__KnownProxies__0` | none | Trusted proxy IP address. At least one proxy or network is required when enabled |
| `ServingSecurity__ForwardedHeaders__KnownNetworks__0` | none | Trusted proxy network in CIDR form, for example `10.0.0.0/24` |
| `ServingSecurity__ForwardedHeaders__ForwardLimit` | `1` | Proxy hops to unwind (1 to 10) |

`X-Forwarded-For` from any other peer is ignored, so callers cannot choose their own rate-limit bucket.

### Model Serving

| Variable | Required | Description |
|----------|----------|-------------|
| `ServingOptions__Port` | No | Server port (default: 52432; the `PORT` variable takes precedence) |
| `ServingOptions__ModelDirectory` | No | Root directory for model files (default: `models`) |
| `ServingOptions__MaxBatchSize` | No | Maximum inference batch size (default: 100) |

## GitHub Repository Secrets

All secrets required for CI/CD pipelines:

| Secret | Used By | Description |
|--------|---------|-------------|
| `AIDOTNET_BUILD_KEY` | `automated-release.yml` | 32-byte hex-encoded signing key for Layer 1 build signing and Layer 3 integrity hash |
| `NUGET_API_KEY` | `automated-release.yml` | NuGet.org API key for package publishing |
| `AUTOFIX_PAT` | `autofix.yml` | GitHub PAT for automated fix commits |
| `AUTOFIX_GPG_PRIVATE_KEY` | `autofix.yml` | GPG private key for signed autofix commits |
| `AUTOFIX_GPG_PASSPHRASE` | `autofix.yml` | Passphrase for the GPG private key |
| `AZURE_WEBAPP_PUBLISH_PROFILE` | `deploy.yml` | Azure App Service publish profile for the Serving API |
| `AZURE_FUNCTIONAPP_PUBLISH_PROFILE` | `deploy.yml` | Azure Functions publish profile |
| `CODACY_PROJECT_TOKEN` | `quality.yml` | Codacy project analysis token |
| `CODECOV_TOKEN` | `quality.yml` | Codecov upload token |
| `SONAR_TOKEN` | `quality.yml` | SonarCloud analysis token |
| `OPENAI_API_KEY` | Tests | OpenAI API key for integration tests |
| `WEBSITE_SSH_HOST` | Website deploy | VPS host name or IP that serves aidotnet.dev |
| `WEBSITE_SSH_USER` | Website deploy | Deploy account on the VPS (`aidotnet-deploy`) |
| `WEBSITE_SSH_KEY` | Website deploy | Private SSH key for the deploy account |
| `WEBSITE_SSH_KNOWN_HOSTS` | Website deploy | Pinned host key line(s) for the VPS |
| `CLOUDFLARE_API_TOKEN` | Website deploy | Token with Zone > Cache Purge for aidotnet.dev |
| `CLOUDFLARE_ZONE_ID` | Website deploy | Cloudflare zone ID of aidotnet.dev |
| `PREVIEW_BYPASS_SECRET` | Website preview | Shared secret that unlocks test.aidotnet.dev |

## Local Development Setup

### 1. Database (SQLite - no setup needed)

SQLite is the default provider. The database file is created automatically.

### 2. Stripe (test mode)

1. Create a [Stripe test account](https://dashboard.stripe.com/test/dashboard)
2. Copy the test secret key from Developers > API keys
3. Create test products and prices in the Stripe dashboard
4. Set up a webhook endpoint pointing to `https://localhost:{port}/api/webhooks/stripe`
5. Copy the webhook signing secret

### 3. User Secrets

```bash
cd src/AiDotNet.Serving

dotnet user-secrets set "Stripe:SecretKey" "sk_test_..."
dotnet user-secrets set "Stripe:WebhookSigningSecret" "whsec_..."
dotnet user-secrets set "Stripe:ProPriceId" "price_..."
dotnet user-secrets set "Stripe:ProAnnualPriceId" "price_..."
dotnet user-secrets set "Stripe:EnterprisePriceId" "price_..."
dotnet user-secrets set "Stripe:SuccessUrl" "https://localhost:5001/success"
dotnet user-secrets set "Stripe:CancelUrl" "https://localhost:5001/cancel"
```

### 4. Build Key (optional for development)

Development builds work without a build key (Layer 1 signing and Layer 3 integrity checks are skipped). To test with a build key:

```bash
mkdir -p src/BuildKey
openssl rand 32 > src/BuildKey/BuildKey.bin

# Generate integrity hash
openssl dgst -sha256 -mac HMAC -macopt hexkey:$(xxd -p -c 256 src/BuildKey/BuildKey.bin | tr -d '\n') -binary < src/BuildKey/BuildKey.bin > src/IntegrityHash/IntegrityHash.bin
```

### 5. Run

```bash
dotnet run --project src/AiDotNet.Serving
```

## Three-Layer Encryption Architecture

| Layer | Component | Key Source | CI Requirement |
|-------|-----------|-----------|----------------|
| Layer 1 | `BuildKeyProvider` | `AIDOTNET_BUILD_KEY` secret embedded as `BuildKey.bin` | Secret must be configured |
| Layer 2 | `LicenseService` escrow | Server-side `EscrowSecret` + client `LicenseKey` | Database tables must exist |
| Layer 3 | `AssemblyIntegrityChecker` | HMAC of build key embedded as `IntegrityHash.bin` | CI step must generate hash |
