using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tests.Helpers;

namespace AiDotNet.Tests.IntegrationTests.Licensing;

/// <summary>
/// End-to-end tests covering the complete licensing lifecycle:
/// register community key → configure in library → train model → serialize/deserialize → predict.
/// </summary>
/// <remarks>
/// These tests validate the full chain without a live server by simulating the key registration
/// response format and then exercising the library's persistence pipeline.
/// </remarks>
[Collection("License")]
public class LicenseE2ETests : IDisposable
{
    private readonly string? _originalEnvVar;
    private readonly string _licenseFilePath;
    private readonly string? _originalLicenseFile;

    public LicenseE2ETests()
    {
        _originalEnvVar = Environment.GetEnvironmentVariable("AIDOTNET_LICENSE_KEY");

        string homeDir = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        _licenseFilePath = Path.Combine(homeDir, ".aidotnet", "license.key");
        _originalLicenseFile = File.Exists(_licenseFilePath) ? File.ReadAllText(_licenseFilePath) : null;
    }

    public void Dispose()
    {
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", _originalEnvVar);

        if (_originalLicenseFile != null)
        {
            File.WriteAllText(_licenseFilePath, _originalLicenseFile);
        }
        else if (File.Exists(_licenseFilePath))
        {
            File.Delete(_licenseFilePath);
        }
    }

    private void ClearAllLicenseSources()
    {
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", null);
        if (File.Exists(_licenseFilePath))
        {
            File.Delete(_licenseFilePath);
        }
    }

    // ─── E2E: Community License via Environment Variable ───

    [Fact(Timeout = 120000)]
    public async Task E2E_CommunityLicense_EnvVar_TrainSerializeDeserializePredict()
    {
        // Step 1: Simulate receiving a community license key from the register-community-license
        // Edge Function. The response shape is: { success: true, license_key: "aidn.xxx.yyy", tier: "community" }
        var communityKey = LicenseTestSupport.ValidOfflineKey("comm12345678");

        // Step 2: Set the key via environment variable (one of the three resolution methods)
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", communityKey);

        // Step 3: Verify the key resolves correctly
        var resolvedKey = LicenseKeyResolver.Resolve(null);
        Assert.Equal(communityKey, resolvedKey);

        // Step 4: Validate the key format offline
        var licenseKeyObj = new AiDotNetLicenseKey(communityKey) { ServerUrl = string.Empty };
        var validator = new LicenseValidator(licenseKeyObj);
        var validationResult = validator.Validate();
        AssertOfflineValidationStatus(validationResult);

        // Step 5: Train a model (training is always free, never requires license)
        var result = TrainSimpleModel();
        Assert.NotNull(result);

        // Step 6: Serialize the model (requires license or trial)
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        byte[] serialized = builder.SerializeModel(result);
        Assert.NotNull(serialized);
        Assert.True(serialized.Length > 0);

        // Step 7: Deserialize the model back
        var restored = builder.DeserializeModel(serialized);
        Assert.NotNull(restored);

        // Step 8: Verify the restored model can predict (inference is always free)
        var (testX, _) = CreateLinearDataset(samples: 5, features: 3, seed: 99);
        var predictions = restored.Predict(testX);
        Assert.NotNull(predictions);
        Assert.Equal(5, predictions.Length);
    }

    // ─── E2E: Community License via File ───

    [Fact(Timeout = 120000)]
    public async Task E2E_CommunityLicense_File_TrainSerializeDeserializePredict()
    {
        ClearAllLicenseSources();

        // Step 1: Simulate writing a community key to the license file (as the website would instruct)
        var communityKey = LicenseTestSupport.ValidOfflineKey("filekey12345");

        string dir = (Path.GetDirectoryName(_licenseFilePath) ?? throw new InvalidOperationException("Path.GetDirectoryName(_licenseFilePath) is null where it is required."));
        if (!Directory.Exists(dir))
        {
            Directory.CreateDirectory((dir ?? throw new InvalidOperationException("dir is null where it is required.")));
        }

        File.WriteAllText(_licenseFilePath, communityKey + Environment.NewLine);

        // Step 2: Verify the key resolves from file
        var resolvedKey = LicenseKeyResolver.Resolve(null);
        Assert.Equal(communityKey, resolvedKey);

        // Step 3: Train, serialize, deserialize, predict
        // Keep env var cleared so the file-based license path is exercised
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", null);
        Assert.Equal(communityKey, LicenseKeyResolver.Resolve(null));
        var result = TrainSimpleModel();
        byte[] serialized = new AiModelBuilder<double, Matrix<double>, Vector<double>>().SerializeModel(result);
        var restored = new AiModelBuilder<double, Matrix<double>, Vector<double>>().DeserializeModel(serialized);

        var (testX, _) = CreateLinearDataset(samples: 5, features: 3, seed: 99);
        var predictions = restored.Predict(testX);
        Assert.NotNull(predictions);
        Assert.Equal(5, predictions.Length);
    }

    // ─── E2E: Explicit License Key Object ───

    [Fact(Timeout = 120000)]
    public async Task E2E_ExplicitLicenseKey_TrainSerializeDeserializePredict()
    {
        ClearAllLicenseSources();

        // Step 1: Create an explicit license key object (as a paid customer would)
        var licenseKey = new AiDotNetLicenseKey(LicenseTestSupport.ValidOfflineKey("pro123456789"))
        {
            ServerUrl = string.Empty, // offline-only for test
        };

        // Step 2: Verify offline validation passes
        var validator = new LicenseValidator(licenseKey);
        var validationResult = validator.Validate();
        AssertOfflineValidationStatus(validationResult);

        // Step 3: Train a model
        // Set env var so the guard finds a valid key during training helper calls
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", licenseKey.Key);
        var result = TrainSimpleModel();

        // Step 4: Full serialize → deserialize → predict cycle
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        byte[] serialized = builder.SerializeModel(result);
        Assert.True(serialized.Length > 0);

        var restored = builder.DeserializeModel(serialized);
        Assert.NotNull(restored);

        var (testX, _) = CreateLinearDataset(samples: 10, features: 3, seed: 77);
        var predictions = restored.Predict(testX);
        Assert.Equal(10, predictions.Length);
    }

    // ─── E2E: Trial Lifecycle ───

    [Fact(Timeout = 120000)]
    public async Task E2E_TrialLifecycle_TrainFreeSerializeWithTrialExhaustThenLicense()
    {
        ClearAllLicenseSources();

        // Use a test-specific trial state file to avoid mutating global state
        string testTrialDir = Path.Combine(Path.GetTempPath(), "aidotnet-test-trial-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(testTrialDir);
        string testTrialFile = Path.Combine(testTrialDir, "trial.json");

        // Redirect the production guard's EnforceCore path to read/write
        // testTrialFile (the SAME file the local trialManager writes to).
        // Without this, builder.SerializeModel below reaches
        // ModelPersistenceGuard.EnforceBeforeSerialize, which uses the
        // REAL ~/.aidotnet/trial.json — divorced from testTrialFile.
        // That divergence made trialManager.GetStatus().OperationsUsed
        // read 0 even after a successful production serialize, tripping
        // the "Trial operation should be counted" assertion below.
        //
        // Cleanup of testTrialDir lives in the outer try/finally so the
        // override remains active for every step of the lifecycle (the
        // builder.SerializeModel calls inside the using block hit the
        // production guard, which still consults the override). The
        // earlier `using (override) try { } finally { cleanup }` shape
        // released the override BEFORE cleanup — semantically fine here
        // (cleanup just deletes the temp dir) but visually misleading.
        try
        {
            using (ModelPersistenceGuard.SetTestTrialFilePathOverride(testTrialFile))
            {
                var trialManager = new TrialStateManager(testTrialFile);

                // Step 1: Train a model (always free, no license needed — verify no license is set)
                Assert.Null(Environment.GetEnvironmentVariable("AIDOTNET_LICENSE_KEY"));
                var result = TrainSimpleModel();

                // Step 2: Serialize under trial (should count operations)
                var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
                byte[] serialized = builder.SerializeModel(result);
                Assert.True(serialized.Length > 0);

                var status = trialManager.GetStatus();
                Assert.True(status.OperationsUsed > 0, "Trial operation should be counted");
                Assert.False(status.IsExpired, "Trial should not be expired yet");

                // Step 3: Exhaust the trial
                trialManager.Reset();
                for (int i = 0; i < TrialStateManager.TrialOperationLimit; i++)
                {
                    trialManager.RecordOperationOrThrow();
                }

                // Step 4: Serialize should now throw
                Assert.Throws<AiDotNet.Exceptions.LicenseRequiredException>(() =>
                    builder.SerializeModel(result));

                // Step 5: Add a license key — should immediately unblock
                Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", LicenseTestSupport.ValidOfflineKey("rescue12345"));

                byte[] serialized2 = builder.SerializeModel(result);
                Assert.True(serialized2.Length > 0, "Licensed serialize should succeed after trial exhaustion");
            }
        }
        finally
        {
            // Clean up test-specific trial state
            try
            {
                if (Directory.Exists(testTrialDir))
                    Directory.Delete(testTrialDir, true);
            }
            catch
            {
                // Best effort cleanup
            }
        }
    }

    // ─── E2E: License Key Format Validation ───

    [Fact(Timeout = 120000)]
    public async Task E2E_InvalidKeyFormat_RejectedByOfflineValidator()
    {
        // Keys that don't match aidn.X.Y format should be rejected
        var invalidKeys = new[]
        {
            "not-a-valid-key",
            "aidn",
            "aidn.",
            "aidn.only-one-part",
            "wrong.prefix.here",
            "",
        };

        foreach (var key in invalidKeys)
        {
            if (string.IsNullOrWhiteSpace(key))
            {
                // Empty/whitespace keys should be rejected by the constructor
                Assert.ThrowsAny<ArgumentException>(() => new AiDotNetLicenseKey(key));
                continue;
            }

            var keyObj = new AiDotNetLicenseKey(key) { ServerUrl = string.Empty };
            var validator = new LicenseValidator(keyObj);
            var result = validator.Validate();

            Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task E2E_ValidKeyFormat_AcceptedByOfflineValidator()
    {
        // Post-fail-closed: a valid FORMAT alone is no longer accepted offline — the signature must
        // verify against the embedded public key. These are genuinely signed aidn2 tokens, so they're accepted.
        var validKeys = new[]
        {
            LicenseTestSupport.ValidOfflineKey("abc123def456"),
            LicenseTestSupport.ValidOfflineKey("community123"),
            LicenseTestSupport.ValidOfflineKey("anothervalidid"),
        };

        foreach (var key in validKeys)
        {
            var keyObj = new AiDotNetLicenseKey(key) { ServerUrl = string.Empty };
            var validator = new LicenseValidator(keyObj);
            var result = validator.Validate();

            AssertOfflineValidationStatus(result);
        }
    }

    // ─── E2E: License Key Resolver Chain ───

    [Fact(Timeout = 120000)]
    public async Task E2E_ResolverChain_ExplicitKeyTakesPriority()
    {
        // Set env var
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", "aidn.envvarkey123.abcdefghijklmnop");

        // Explicit key object should take priority
        var explicitKey = new AiDotNetLicenseKey("aidn.explicitkey1.zyxwvutsrqponmlk");
        var resolved = LicenseKeyResolver.Resolve(explicitKey);

        Assert.Equal("aidn.explicitkey1.zyxwvutsrqponmlk", resolved);
    }

    [Fact(Timeout = 120000)]
    public async Task E2E_ResolverChain_EnvVarFallsBackToFile()
    {
        ClearAllLicenseSources();

        // Write license file
        var fileKey = "aidn.fromfileke1.abcdefghijklmnop";
        string dir = (Path.GetDirectoryName(_licenseFilePath) ?? throw new InvalidOperationException("Path.GetDirectoryName(_licenseFilePath) is null where it is required."));
        if (!Directory.Exists(dir))
        {
            Directory.CreateDirectory((dir ?? throw new InvalidOperationException("dir is null where it is required.")));
        }

        File.WriteAllText(_licenseFilePath, fileKey + Environment.NewLine);

        // No env var, no explicit key — should resolve from file
        var resolved = LicenseKeyResolver.Resolve(null);
        Assert.Equal(fileKey, resolved);

        // Set env var — should now resolve from env var instead
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", "aidn.envvarkey123.abcdefghijklmnop");
        resolved = LicenseKeyResolver.Resolve(null);
        Assert.Equal("aidn.envvarkey123.abcdefghijklmnop", resolved);
    }

    [Fact(Timeout = 120000)]
    public async Task E2E_ResolverChain_NoSources_ReturnsNull()
    {
        ClearAllLicenseSources();

        var resolved = LicenseKeyResolver.Resolve(null);
        Assert.Null(resolved);
    }

    // ─── E2E: Unreachable Server Graceful Fallback ───

    [Fact(Timeout = 120000)]
    public async Task E2E_UnreachableServer_FallsBackToOffline()
    {
        // Simulate a key with a non-existent server — should not crash
        var key = new AiDotNetLicenseKey("aidn.servertest12.abcdefghijklmnop")
        {
            ServerUrl = "https://localhost:1/nonexistent",
        };

        var validator = new LicenseValidator(key);
        var result = validator.Validate();

        // Should return ValidationPending (server unreachable) or Active (cached)
        Assert.NotNull(result);
        Assert.True(
            result.Status == LicenseKeyStatus.ValidationPending ||
            result.Status == LicenseKeyStatus.Active,
            $"Expected ValidationPending or Active, got {result.Status}");
    }

    // ─── Helpers ───

    /// <summary>
    /// Asserts the correct offline validation status depending on whether this is
    /// an official build or a dev/CI build: both verify aidn2 signatures against the embedded public key.
    /// </summary>
    private static void AssertOfflineValidationStatus(LicenseValidationResult result)
    {
        // Tests pass genuinely signed aidn2 tokens (LicenseTestSupport.ValidOfflineKey) and the License
        // collection fixture injects the test public key, so offline validation verifies the signature and
        // returns Active. (Pre-fail-closed this branched on IsOfficialBuild because the keys were unsigned.)
        Assert.Equal(LicenseKeyStatus.Active, result.Status);
    }

    private static AiModelResult<double, Matrix<double>, Vector<double>> TrainSimpleModel()
    {
        var (x, y) = CreateLinearDataset(samples: 40, features: 3, seed: 42);
        var loader = DataLoaders.FromMatrixVector(x, y);

        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(new RidgeRegression<double>())
            .BuildAsync()
            .GetAwaiter()
            .GetResult();

        return result;
    }

    private static (Matrix<double> x, Vector<double> y) CreateLinearDataset(int samples, int features, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var x = new Matrix<double>(samples, features);
        var y = new Vector<double>(samples);

        var weights = new double[features];
        for (int j = 0; j < features; j++)
        {
            weights[j] = rng.NextDouble() * 2 - 1;
        }

        for (int i = 0; i < samples; i++)
        {
            double sum = 0;
            for (int j = 0; j < features; j++)
            {
                double val = rng.NextDouble() * 10;
                x[i, j] = val;
                sum += val * weights[j];
            }

            y[i] = sum + (rng.NextDouble() - 0.5) * 0.1;
        }

        return (x, y);
    }
}