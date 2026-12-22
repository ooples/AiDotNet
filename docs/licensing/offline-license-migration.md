# Offline licensing: migration and enterprise offline license files

This release changes how AiDotNet validates a license without network access. It contains a **breaking
change** for anyone who relied on legacy `aidn.{id}.{signature}` keys offline.

## Breaking changes

1. **Legacy HMAC keys no longer validate offline.** An `aidn.{id}.{signature}` key used to be accepted
   offline when its HMAC-SHA256 signature matched the build key embedded in the package. That key ships in
   every released package, so anyone could extract it and sign their own keys. Offline validation now
   accepts only `aidn2.{claims}.{signature}` tokens, which are verified with an embedded Ed25519 **public**
   key that cannot sign anything. An `aidn.` key is still sent to the license server like any other key;
   only the offline path is gone.
2. **A license result with no capabilities no longer unlocks saving and loading.** Persistence is unlocked
   only by the capability it needs (`model:save`, `model:load`, ...). The hosted license server and every
   `aidn2` token already carry capabilities. A self-hosted endpoint that omits the `capabilities` field must
   add it.
3. **An `aidn2` token is always verified locally and never sent to a license server**, even with a custom
   `ServerUrl`. A server can no longer override a local verdict (bad signature, wrong machine, revoked).
   A token whose signing key the build does not embed, or that is malformed or not in canonical base64url,
   is rejected. Surrounding whitespace is ignored. Revocation of `aidn2` tokens travels only through the
   signed revocation list.
4. **Saving and loading through `AiModelBuilder` follow the same capability rule as everything else.** An
   active license without `model:save` / `model:load` falls back to the trial allowance. While the license
   server is unreachable, a server key keeps working for up to 30 days only for the capabilities its last
   successful online validation granted (the receipt now records them; a receipt from an earlier version
   is not read, so it grants nothing until the next successful online validation writes a new one).

The build key itself is unchanged and still protects model files (AIMF), but it is no longer used for licensing.
Model files saved under an `aidn2` token by an earlier SDK version do **not** open with this one: they were keyed
by the whole token, and only the current key derivation is read. See [Renewal](#renewal) before upgrading.

## What to do

| You use | Action |
| --- | --- |
| `AIDN-*` key, online | Nothing. |
| `aidn.` key, online (default `ServerUrl`) | Nothing. |
| `aidn.` key offline (`ServerUrl = ""`, air-gapped) | Ask for an Enterprise offline license file (below) and replace the key with it. |
| Self-hosted validation endpoint | Return `capabilities` (for example `["model:save","model:load","tensors:save","tensors:load"]`) in the validate response. |

## Enterprise offline license files

An offline license file is a text file. It holds `#` comment lines and one `aidn2` token: an Ed25519
signature over JSON claims (license id, tier `enterprise`, capabilities including `offline`, expiry of at most
one year, and normally the machine it is bound to). The SDK verifies it entirely offline for its whole lifetime.

### Getting one

1. On the host that will use it, print its machine id hash:
   ```csharp
   Console.WriteLine(AiDotNet.Models.AiDotNetLicenseKey.GetMachineIdHash());
   ```
   Run it under the same account and .NET target the application uses.
2. Send the 64-character value to the administrator, who uses **Issue offline license** on the Enterprise
   license in `/admin/licenses`. The file downloads as `aidotnet-license-<license id>.lic`.

An unbound file (no machine id) works on any machine and is a bearer credential. Admins issue one only
for an air-gapped host whose id cannot be read, and must confirm it explicitly. The machine binding is a
deterrent, not hardware attestation: cloned VM images share a machine id.

### Installing it

Use either of these:

- save it as `~/.aidotnet/license.key`, or
- set `AIDOTNET_LICENSE_FILE` to its path (useful for services and containers).

`AIDOTNET_LICENSE_KEY` (the token itself) still takes precedence over both.

### Seats

Offline files and online activations share the license's seat count (`max_activations`). A machine takes one
seat whether it validates online, holds a bound offline file, or both; each unbound file takes a seat of its
own. Issuing a file when every seat is in use fails: revoke a file or deactivate a machine first.

### Renewal

Files expire after at most a year and never outlive the license. Ask for a new file before then. Every file for
a license carries the same random model-key secret, and model files are encrypted with a key derived from it,
not from the token, so models saved under the old file open with the renewed one. The model file format is
internal until v1, so this SDK reads only files keyed this way: files saved by earlier SDK versions, which were
keyed by the whole token, do not open with it. **Before upgrading, load each model with the SDK version that saved
it and keep its training inputs, so you can retrain and save it again with this version.** Files saved under a
legacy `aidn.` key are keyed by that key; it still validates online, so open them on a connected machine.

### Revocation

Revoking a license, cancelling or downgrading it off Enterprise, or deleting it revokes all of its offline
files. A single file can be revoked with **Revoke offline file**, using the `# Issuance:` id from its header.
Hosts learn about revocations from signed revocation lists:

- **Connected hosts** fetch the list in the background at most once a day. The request is an anonymous GET:
  no license key, token or machine id is sent. Set `AIDOTNET_LICENSE_OFFLINE=1` (or `ServerUrl = ""`) to make
  no network request at all. A fetched list lasts a day.
- **Air-gapped hosts** never fetch it. Export one with **Export revocation list** (valid up to 365 days), copy
  it to the host, and set `AIDOTNET_LICENSE_CRL_FILE` to its path. Re-export after every revocation and before
  the list expires.

When any valid list denies a token, the SDK records the denial on the machine (`~/.aidotnet`), by the token's
issuance id. The token stays refused after the list expires, in any spelling. Limitation: an air-gapped host that never receives a list cannot learn about a
revocation, so a leaked file there stays usable until it expires. Keep lifetimes short for exposed hosts, and
bind files to machines.
