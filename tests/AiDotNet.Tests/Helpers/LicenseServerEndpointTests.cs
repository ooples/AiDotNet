using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// Integration-style tests for the license server endpoint contract.
/// Tests validate the LicenseValidator against the expected Edge Function
/// request/response format without requiring a live server.
/// </summary>
[Collection("LicensingTests")]
public class LicenseServerEndpointTests
{
    // ─── Request format tests ───

    [Fact(Timeout = 60000)]
    public async Task ValidateRequest_ContainsRequiredFields()
    {
        // Exercise the ACTUAL production BuildRequestBody method
        var licenseKey = "aidn.test12345678.abcdefghijklmnop";
        var validator = new LicenseValidator(new AiDotNetLicenseKey(licenseKey)
        {
            ServerUrl = string.Empty,
            EnableTelemetry = false
        });

        var requestBody = validator.BuildRequestBody();

        var json = JsonSerializer.Serialize(requestBody);
        var parsed = JsonDocument.Parse(json);

        Assert.True(parsed.RootElement.TryGetProperty("license_key", out var keyProp));
        Assert.Equal(licenseKey, keyProp.GetString());
        Assert.True(parsed.RootElement.TryGetProperty("machine_id_hash", out var hashProp));
        // Verify the hash matches the production GetMachineIdHash output
        Assert.Equal(LicenseValidator.GetMachineIdHash(), hashProp.GetString());
        Assert.Matches("^[0-9a-f]{64}$", hashProp.GetString());
    }

    [Fact(Timeout = 60000)]
    public async Task MachineIdHash_IsDeterministic()
    {
        var hash1 = LicenseValidator.GetMachineIdHash();
        var hash2 = LicenseValidator.GetMachineIdHash();
        Assert.Equal(hash1, hash2);
    }

    [Fact(Timeout = 60000)]
    public async Task MachineIdHash_IsSha256Format()
    {
        var hash = LicenseValidator.GetMachineIdHash();
        // SHA-256 hex string is 64 characters
        Assert.Equal(64, hash.Length);
        Assert.Matches("^[0-9a-f]{64}$", hash);
    }

    // ─── Response parsing tests (using production ParseResponse) ───

    [Fact(Timeout = 60000)]
    public async Task ParseValidResponse_ActiveLicense()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = true,
            tier = "professional",
            message = "License is valid.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 200);

        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.Equal("professional", result.Tier);
    }

    [Fact(Timeout = 60000)]
    public async Task ParseValidResponse_CommunityLicense()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = true,
            tier = "community",
            message = "License is valid.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 200);

        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.Equal("community", result.Tier);
    }

    [Fact(Timeout = 60000)]
    public async Task ParseValidResponse_EnterpriseLicense()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = true,
            tier = "enterprise",
            message = "License is valid.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 200);

        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.Equal("enterprise", result.Tier);
    }

    [Fact(Timeout = 60000)]
    public async Task ParseErrorResponse_InvalidKey()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = false,
            error = "invalid_key",
            message = "License key not found.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 400);

        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task ParseErrorResponse_ExpiredLicense()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = false,
            error = "license_expired",
            message = "License has expired.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 403);

        Assert.Equal(LicenseKeyStatus.Expired, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task ParseErrorResponse_RevokedLicense()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = false,
            error = "license_revoked",
            message = "License has been revoked.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 403);

        Assert.Equal(LicenseKeyStatus.Revoked, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task ParseErrorResponse_SuspendedLicense()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = false,
            error = "license_suspended",
            message = "License is suspended.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 403);

        Assert.Equal(LicenseKeyStatus.Revoked, result.Status); // Suspended maps to Revoked
    }

    [Fact(Timeout = 60000)]
    public async Task ParseErrorResponse_ActivationLimit()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = false,
            error = "activation_limit",
            message = "Maximum machine activations reached.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 403);

        Assert.Equal(LicenseKeyStatus.SeatLimitReached, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task ParseErrorResponse_ServerError_MapsToValidationPending()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = false,
            error = "server_error",
            message = "Internal server error.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 500);

        Assert.Equal(LicenseKeyStatus.ValidationPending, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task ParseErrorResponse_MissingFields()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = false,
            error = "missing_fields",
            message = "Required fields are missing.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 400);

        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task ParseErrorResponse_UnknownError_With4xx()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = false,
            error = "some_new_error_type",
            message = "Something unexpected.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 422);

        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task ParseErrorResponse_UnknownError_With5xx()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = false,
            error = "some_unknown_error",
            message = "Server trouble.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 502);

        Assert.Equal(LicenseKeyStatus.ValidationPending, result.Status);
    }

    // ─── LicenseValidator integration with fake server ───

    [Fact(Timeout = 60000)]
    public async Task LicenseValidator_DefaultHosts_AreConfigured()
    {
        await Task.Yield();
        // The built-in hosts keep Supabase's Edge Function path shape on both the primary and legacy host.
        Assert.Equal("https://api.aidotnet.dev", LicensingEndpoints.PrimaryBaseUrl);
        Assert.Contains("supabase.co", LicensingEndpoints.LegacyBaseUrl);
        Assert.EndsWith("/functions/v1/validate-license",
            LicensingEndpoints.FunctionUrl(LicensingEndpoints.LegacyBaseUrl, "validate-license"));
    }

    [Fact(Timeout = 60000)]
    public async Task LicenseValidator_OfflineMode_ValidatesFormat()
    {
        // Offline mode (ServerUrl = "") should validate key format only
        var key = new AiDotNetLicenseKey("aidn.test12345678.abcdefghijklmnop")
        {
            ServerUrl = string.Empty,
        };

        var validator = new LicenseValidator(key);
        var result = validator.Validate();

        // Fail-closed: a format-valid key whose signature cannot be verified offline (this unsigned test
        // key, and/or no embedded build key) is REJECTED. A valid format alone is no longer accepted.
        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task LicenseValidator_OfflineMode_InvalidFormat_RejectsKey()
    {
        // A key with invalid format should fail offline validation
        var key = new AiDotNetLicenseKey("invalid-key-format-no-aidn-prefix")
        {
            ServerUrl = string.Empty,
        };

        var validator = new LicenseValidator(key);
        var result = validator.Validate();

        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task LicenseValidator_UnreachableServer_FallsBackGracefully()
    {
        // With a non-existent server, validation should fall back to offline mode
        var key = new AiDotNetLicenseKey("aidn.test12345678.abcdefghijklmnop")
        {
            ServerUrl = "https://localhost:1/nonexistent",
        };

        var validator = new LicenseValidator(key);
        var result = validator.Validate();

        // Should not crash — returns ValidationPending, Active, or Invalid depending on build type
        Assert.NotNull(result);
        Assert.True(
            result.Status == LicenseKeyStatus.ValidationPending ||
            result.Status == LicenseKeyStatus.Active ||
            result.Status == LicenseKeyStatus.Invalid,
            $"Expected ValidationPending, Active, or Invalid, got {result.Status}");
    }

    [Fact(Timeout = 60000)]
    public async Task LicenseValidator_CachesResults()
    {
        var key = new AiDotNetLicenseKey("aidn.test12345678.abcdefghijklmnop")
        {
            ServerUrl = string.Empty,
        };

        var validator = new LicenseValidator(key);
        var result1 = validator.Validate();
        var result2 = validator.Validate();

        // Both calls should return identical cached results
        Assert.Equal(result1.Status, result2.Status);
        Assert.Equal(result1.ExpiresAt, result2.ExpiresAt);
        Assert.Equal(result1.DecryptionToken, result2.DecryptionToken);

        // Verify caching by reference equality — second call returns same object
        Assert.Same(result1, result2);
    }

    // ─── Register community license Edge Function contract tests ───
    // NOTE: These tests validate the expected JSON contract from the Edge Function
    // (written in TypeScript). Since there is no C# production code producing these
    // responses, they test the contract schema that the C# client expects to consume.

    [Fact(Timeout = 60000)]
    public async Task CommunityLicenseResponse_NewKey_ParsedCorrectly()
    {
        // Simulate the JSON response the Edge Function returns and parse it
        // through the production ParseResponse to verify the mapping is correct
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = true,
            tier = "community",
            message = "Community license created successfully!",
        });

        // Verify production code can parse this response correctly
        var result = LicenseValidator.ParseResponse(responseJson, 200);
        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.Equal("community", result.Tier);
    }

    [Fact(Timeout = 60000)]
    public async Task CommunityLicenseResponse_ExistingKey_ParsedCorrectly()
    {
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = true,
            tier = "community",
            message = "You already have an active community license.",
        });

        var result = LicenseValidator.ParseResponse(responseJson, 200);
        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.Equal("community", result.Tier);
    }

    [Fact(Timeout = 60000)]
    public async Task CommunityLicenseResponse_Error_ParsedCorrectly()
    {
        // This tests the validate-license endpoint error response contract.
        // The register-community-license endpoint has a different response schema
        // consumed by the website (pricing.astro), not by LicenseValidator.
        var responseJson = JsonSerializer.Serialize(new
        {
            valid = false,
            error = "unauthorized",
            message = "Authentication required.",
        });

        // "unauthorized" is an unknown error type with 401 (4xx) → should map to Invalid
        var result = LicenseValidator.ParseResponse(responseJson, 401);
        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task RegisterCommunityLicense_ResponseContract_HasExpectedFields()
    {
        // The register-community-license Edge Function returns a different schema
        // than validate-license. The website (pricing.astro) reads: license_key, message, error
        // This test validates that contract separately from ParseResponse.
        var registrationResponse = JsonSerializer.Serialize(new
        {
            license_key = "aidn.abc123456789.abcdefghijklmnop",
            message = "Community license activated successfully."
        });

        using var doc = JsonDocument.Parse(registrationResponse);
        var root = doc.RootElement;

        Assert.True(root.TryGetProperty("license_key", out var keyProp));
        Assert.StartsWith("aidn.", keyProp.GetString());
        Assert.True(root.TryGetProperty("message", out _));
    }

    // ─── Stripe webhook contract tests ───

    [Fact(Timeout = 60000)]
    public async Task StripeWebhook_LicenseKeyFormat_IsValid()
    {
        // The webhook generates server-validated keys in format AIDN-PROD-{TIER}-{32hex}
        // (see website/supabase/functions/stripe-webhook/index.ts — WEBHOOK_PREFIX="AIDN-PROD",
        // licenseKey = `${WEBHOOK_PREFIX}-${keySegment}-${keyHex}`). The previous dotted
        // `aidn.{id}.{sig}` form is NOT what the webhook emits and is rejected by the client's
        // signed-key checker since #1807 (a signature segment must decode to a 32-byte HMAC tag),
        // so this test asserts the ACTUAL server-key format the webhook produces.
        var keyHex = Guid.NewGuid().ToString("N"); // 32 hex chars
        foreach (var tier in new[] { "PRO", "ENTERPRISE" })
        {
            var key = $"AIDN-PROD-{tier}-{keyHex}";

            // Validate through the production format checker, not hand-rolled checks.
            Assert.True(LicenseValidator.ValidateKeyFormat(key),
                $"Generated key '{key}' should pass production format validation");
            Assert.True(LicenseValidator.IsServerValidatedKeyFormat(key),
                $"Generated key '{key}' should be recognised as a server-validated (AIDN-*) key");

            // Structure: >=4 dash-delimited segments, first is AIDN, last is >=8 hex chars.
            var parts = key.Split('-');
            Assert.True(parts.Length >= 4);
            Assert.Equal("AIDN", parts[0]);
        }
    }

    // ─── BuildRequestBody tests ───

    [Fact(Timeout = 60000)]
    public async Task BuildRequestBody_WithTelemetryEnabled_IncludesHostname()
    {
        var validator = new LicenseValidator(new AiDotNetLicenseKey("aidn.test12345678.abcdefghijklmnop")
        {
            ServerUrl = string.Empty,
            EnableTelemetry = true
        });

        var body = validator.BuildRequestBody();

        Assert.True(body.ContainsKey("license_key"));
        Assert.True(body.ContainsKey("machine_id_hash"));
        // With telemetry enabled, hostname should be present
        Assert.True(body.ContainsKey("hostname"));
    }

    [Fact(Timeout = 60000)]
    public async Task BuildRequestBody_WithTelemetryDisabled_ExcludesHostname()
    {
        var validator = new LicenseValidator(new AiDotNetLicenseKey("aidn.test12345678.abcdefghijklmnop")
        {
            ServerUrl = string.Empty,
            EnableTelemetry = false
        });

        var body = validator.BuildRequestBody();

        Assert.True(body.ContainsKey("license_key"));
        Assert.True(body.ContainsKey("machine_id_hash"));
        // With telemetry disabled, hostname should NOT be present
        Assert.False(body.ContainsKey("hostname"));
    }
}