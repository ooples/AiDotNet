using System;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Data.Loaders;
using AiDotNet.Helpers;
using AiDotNet.Models;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// Renewal and revocation of enterprise offline license files: model files stay readable across a renewal,
/// a signed revocation list can be imported from a file on air-gapped hosts, and a revocation outlives the
/// list that announced it.
/// </summary>
[Collection("License")]
public class OfflineLicenseRenewalAndRevocationTests
{
    private const string Aad = "aidotnet-renewal-test";

    // The per-license model-key secret ("mk") the server signs into every file of a license.
    private static string ModelKeyFor(string licenseId)
    {
        using var sha = System.Security.Cryptography.SHA256.Create();
        return Base64UrlHelper.Encode(sha.ComputeHash(Encoding.UTF8.GetBytes("test-mk:" + licenseId)));
    }

    private static string FileFor(string licenseId, string issuance, int days) =>
        LicenseTestSupport.SignedKeyV2(
            sub: licenseId, tier: "enterprise", seats: 1,
            exp: DateTimeOffset.UtcNow.AddDays(days), jti: issuance,
            caps: LicenseTestSupport.AllCapabilities, mk: ModelKeyFor(licenseId));

    [Fact(Timeout = 60000)]
    public async Task ModelKey_IsDerivedFromTheLicenseModelKeySecret_NotTheWholeToken()
    {
        await Task.Yield();
        string first = FileFor("license-renew-1", "issuance-a", 30);
        string renewed = FileFor("license-renew-1", "issuance-b", 365);
        Assert.NotEqual(first, renewed);
        Assert.Equal(ModelPayloadEncryption.ModelKeyMaterial(first), ModelPayloadEncryption.ModelKeyMaterial(renewed));
        Assert.NotEqual(
            ModelPayloadEncryption.ModelKeyMaterial(first),
            ModelPayloadEncryption.ModelKeyMaterial(FileFor("another-license", "issuance-a", 30)));
    }

    [Fact(Timeout = 60000)]
    public async Task ModelKey_IsNotReachableFromTheLicenseIdAlone()
    {
        // Codex N1: the model key must not be derivable from public data. Neither the license id nor the
        // previous "aidn2-license:<id>" material yields the key a genuine file derives.
        await Task.Yield();
        string material = ModelPayloadEncryption.ModelKeyMaterial(FileFor("license-renew-1", "issuance-a", 30));
        Assert.DoesNotContain("aidn2-license:", material);
        Assert.NotEqual("license-renew-1", material);
        Assert.NotEqual(material, ModelPayloadEncryption.ModelKeyMaterial("aidn2-license:license-renew-1"));
        Assert.Contains(ModelKeyFor("license-renew-1"), material);
    }

    [Fact(Timeout = 60000)]
    public async Task ModelKey_TokenWithoutASecret_IsKeyedByTheWholeToken()
    {
        await Task.Yield();
        string noSecret = LicenseTestSupport.SignedKeyV2(sub: "license-renew-1", caps: LicenseTestSupport.AllCapabilities);
        Assert.Equal(noSecret, ModelPayloadEncryption.ModelKeyMaterial(noSecret));

        string badSecret = LicenseTestSupport.SignedKeyV2(sub: "license-renew-1", mk: "too-short");
        Assert.Equal(badSecret, ModelPayloadEncryption.ModelKeyMaterial(badSecret));
    }

    [Fact(Timeout = 60000)]
    public async Task ModelKey_TokenWithForgedSignature_IsNotMappedToTheSecret()
    {
        // A secret only counts inside a genuinely signed token.
        await Task.Yield();
        string forged = LicenseTestSupport.SignedKeyV2(
            sub: "license-renew-1", mk: ModelKeyFor("license-renew-1"),
            signingKey: LicenseTestSupport.CreateForeignSigningKey());
        Assert.Equal(forged, ModelPayloadEncryption.ModelKeyMaterial(forged));
    }

#if !NET471
    [Fact(Timeout = 60000)]
    public async Task ModelFile_SavedUnderOneFile_OpensWithTheRenewedFile()
    {
        await Task.Yield();
        byte[] payload = Encoding.UTF8.GetBytes("model weights");
        string first = FileFor("license-renew-2", "issuance-a", 30);
        string renewed = FileFor("license-renew-2", "issuance-b", 365);

        var plain = ModelPayloadEncryption.Encrypt(payload, first, Aad);
        Assert.Equal(payload, ModelPayloadEncryption.Decrypt(plain.Ciphertext, renewed, plain.Salt, plain.Nonce, plain.Tag, Aad));

        var signed = ModelPayloadEncryption.EncryptSigned(payload, first, Aad);
        Assert.Equal(payload, ModelPayloadEncryption.DecryptSigned(signed.Ciphertext, renewed, signed.Salt, signed.Nonce, signed.Tag, Aad));
    }

    [Fact(Timeout = 60000)]
    public async Task ModelFile_ForAnotherLicense_DoesNotOpen()
    {
        await Task.Yield();
        byte[] payload = Encoding.UTF8.GetBytes("model weights");
        var signed = ModelPayloadEncryption.EncryptSigned(payload, FileFor("license-renew-3", "a", 30), Aad);
        Assert.ThrowsAny<System.Security.Cryptography.CryptographicException>(() =>
            ModelPayloadEncryption.DecryptSigned(signed.Ciphertext, FileFor("license-other", "a", 30),
                signed.Salt, signed.Nonce, signed.Tag, Aad));
    }

    [Fact(Timeout = 60000)]
    public async Task ModelFile_KeyedByTheWholeToken_DoesNotOpen()
    {
        // The model file format is internal until v1, so a reader accepts only the current key derivation.
        // Reproduce a file keyed by the whole token string by encrypting while this build cannot verify the
        // token (so the token itself is the key material), then open it with the token trusted again: the
        // current derivation does not match and nothing else is tried.
        await Task.Yield();
        byte[] payload = Encoding.UTF8.GetBytes("model weights");
        string token = FileFor("license-legacy", "issuance-a", 30);

        EncryptedPayload plain;
        EncryptedPayload signed;
        using (LicenseTestSupport.WithLicensePublicKeys(null))
        {
            Assert.Equal(token, ModelPayloadEncryption.ModelKeyMaterial(token));
            plain = ModelPayloadEncryption.Encrypt(payload, token, Aad);
            signed = ModelPayloadEncryption.EncryptSigned(payload, token, Aad);
        }

        Assert.NotEqual(token, ModelPayloadEncryption.ModelKeyMaterial(token));
        Assert.ThrowsAny<System.Security.Cryptography.CryptographicException>(() =>
            ModelPayloadEncryption.Decrypt(plain.Ciphertext, token, plain.Salt, plain.Nonce, plain.Tag, Aad));
        Assert.ThrowsAny<System.Security.Cryptography.CryptographicException>(() =>
            ModelPayloadEncryption.DecryptSigned(signed.Ciphertext, token, signed.Salt, signed.Nonce, signed.Tag, Aad));
    }


    [Fact(Timeout = 120000)]
    public async Task Builder_ModelSavedUnderOneFile_LoadsWithTheRenewedFile()
    {
        await Task.Yield();
        string? previous = Environment.GetEnvironmentVariable(LicenseKeyResolver.EnvVarName);
        string path = Path.Combine(Path.GetTempPath(), "aimf-renewal-" + Guid.NewGuid().ToString("N") + ".aimf");
        try
        {
            Environment.SetEnvironmentVariable(LicenseKeyResolver.EnvVarName, FileFor("license-renew-builder", "issuance-a", 30));
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
            var x = new Matrix<double>(30, 2);
            var y = new Vector<double>(30);
            for (int i = 0; i < 30; i++)
            {
                x[i, 0] = rng.NextDouble();
                x[i, 1] = rng.NextDouble();
                y[i] = 2 * x[i, 0] - x[i, 1];
            }

            var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
                .ConfigureModel(new RidgeRegression<double>())
                .BuildAsync().GetAwaiter().GetResult();
            new AiModelBuilder<double, Matrix<double>, Vector<double>>().SaveModel(result, path);

            // Renewal: a new file for the same license (new issuance id, expiry and signature).
            Environment.SetEnvironmentVariable(LicenseKeyResolver.EnvVarName, FileFor("license-renew-builder", "issuance-b", 365));
            var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(path);
            Assert.Equal(result.Predict(x).ToArray(), loaded.Predict(x).ToArray());
        }
        finally
        {
            Environment.SetEnvironmentVariable(LicenseKeyResolver.EnvVarName, previous);
            if (File.Exists(path)) File.Delete(path);
        }
    }
#endif

    [Fact(Timeout = 60000)]
    public async Task CrlFile_FromEnvironment_RevokesTheListedFile()
    {
        await Task.Yield();
        using var cache = new TempCacheDir();
        string token = FileFor("license-crl-1", "issuance-crl-file", 365);
        string path = Path.Combine(Path.GetTempPath(), "aidotnet-crl-test-" + Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(path, LicenseTestSupport.SignedCrlV2(
            revokedJti: new[] { "issuance-crl-file" }, exp: DateTimeOffset.UtcNow.AddDays(365)));
        try
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
            using var env = new EnvScope(LicenseRevocationProvider.CrlFileEnvVarName, path);
            var result = new LicenseValidator(new AiDotNetLicenseKey(token)).Validate();
            Assert.Equal(LicenseKeyStatus.Revoked, result.Status);
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
            File.Delete(path);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task CrlFile_ReplacedOnDisk_TakesEffectWithoutRestart()
    {
        await Task.Yield();
        using var cache = new TempCacheDir();
        string token = FileFor("license-crl-4", "issuance-crl-replaced", 365);
        string path = Path.Combine(Path.GetTempPath(), "aidotnet-crl-test-" + Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(path, LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "someone-else" }, exp: DateTimeOffset.UtcNow.AddDays(90)));
        try
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
            using var env = new EnvScope(LicenseRevocationProvider.CrlFileEnvVarName, path);
            Assert.Equal(LicenseKeyStatus.Active, new LicenseValidator(new AiDotNetLicenseKey(token)).Validate().Status);

            File.WriteAllText(path, LicenseTestSupport.SignedCrlV2(
                revokedJti: new[] { "someone-else", "issuance-crl-replaced" }, exp: DateTimeOffset.UtcNow.AddDays(90)));
            File.SetLastWriteTimeUtc(path, DateTime.UtcNow.AddMinutes(1));
            Assert.Equal(LicenseKeyStatus.Revoked, new LicenseValidator(new AiDotNetLicenseKey(token)).Validate().Status);
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
            File.Delete(path);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task CrlFile_SignedByAnotherKey_IsIgnored()
    {
        await Task.Yield();
        using var cache = new TempCacheDir();
        string token = FileFor("license-crl-2", "issuance-crl-forged", 365);
        string path = Path.Combine(Path.GetTempPath(), "aidotnet-crl-test-" + Guid.NewGuid().ToString("N") + ".json");
        File.WriteAllText(path, LicenseTestSupport.SignedCrlV2(
            revokedJti: new[] { "issuance-crl-forged" }, signingKey: LicenseTestSupport.CreateForeignSigningKey()));
        try
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
            using var env = new EnvScope(LicenseRevocationProvider.CrlFileEnvVarName, path);
            var result = new LicenseValidator(new AiDotNetLicenseKey(token)).Validate();
            Assert.Equal(LicenseKeyStatus.Active, result.Status);
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
            File.Delete(path);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Revocation_OutlivesTheListThatAnnouncedIt()
    {
        await Task.Yield();
        using var cache = new TempCacheDir();
        string token = FileFor("license-crl-3", "issuance-persisted", 365);
        try
        {
            LicenseRevocationProvider.OverrideForTesting(
                LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "issuance-persisted" }), DateTimeOffset.UtcNow);
            Assert.Equal(LicenseKeyStatus.Revoked, new LicenseValidator(new AiDotNetLicenseKey(token)).Validate().Status);

            // The list is gone (expired, or never refreshed on an air-gapped host): the denial still holds.
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
            Assert.Equal(LicenseKeyStatus.Revoked, new LicenseValidator(new AiDotNetLicenseKey(token)).Validate().Status);

            // An unrelated file is unaffected.
            Assert.Equal(LicenseKeyStatus.Active,
                new LicenseValidator(new AiDotNetLicenseKey(FileFor("license-crl-3", "issuance-other", 365))).Validate().Status);
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
        }
    }

    private sealed class TempCacheDir : IDisposable
    {
        private readonly string _dir = Path.Combine(Path.GetTempPath(), "aidotnet-license-cache-" + Guid.NewGuid().ToString("N"));
        private readonly IDisposable _scope;

        public TempCacheDir() => _scope = OnlineLicenseServices.OverrideCacheDirForTesting(_dir);

        public void Dispose()
        {
            _scope.Dispose();
            if (Directory.Exists(_dir)) Directory.Delete(_dir, recursive: true);
        }
    }

    private sealed class EnvScope : IDisposable
    {
        private readonly string _name;
        private readonly string? _previous;

        public EnvScope(string name, string? value)
        {
            _name = name;
            _previous = Environment.GetEnvironmentVariable(name);
            Environment.SetEnvironmentVariable(name, value);
        }

        public void Dispose() => Environment.SetEnvironmentVariable(_name, _previous);
    }
}
