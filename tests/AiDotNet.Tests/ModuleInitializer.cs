#if !NET462 && !NET471
using System.Runtime.CompilerServices;
#endif
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Tests;

/// <summary>
/// Module initializer that runs before any tests to configure the test environment.
/// </summary>
internal static class TestModuleInitializer
{
    private static bool _initialized;

#if !NET462 && !NET471
    /// <summary>
    /// Called automatically by the runtime before any code in this assembly runs.
    /// Configures CPU-only mode to prevent GPU-related test failures.
    /// </summary>
    [ModuleInitializer]
    internal static void Initialize()
    {
        InitializeCpuMode();
        RegisterCodeSyntaxProvider();
    }
#endif

    /// <summary>
    /// Ensures CPU-only mode is initialized. Can be called from test classes on older frameworks.
    /// </summary>
    public static void EnsureInitialized()
    {
        InitializeCpuMode();
        RegisterCodeSyntaxProvider();
    }

    // TreeSitter moved out of core into the opt-in AiDotNet.CodeAnalysis.TreeSitter package (#2393). The suite was
    // written against precise parsing, so register it the way an application would. Tests of the no-provider
    // fallback clear and restore it themselves.
    private static void RegisterCodeSyntaxProvider()
    {
        AiDotNet.ProgramSynthesis.Engines.CodeSyntaxProviders.Provider ??=
            new AiDotNet.ProgramSynthesis.Tokenization.TreeSitterCodeSyntaxProvider();
    }

    private static void InitializeCpuMode()
    {
        if (_initialized) return;
#if AIDOTNET_TEST_ATTRIBUTION
        // Bind the inputs before CPU/license setup replaces their values.
        AiDotNet.TestImpact.Xunit.RuntimeContractInitialization.RecordCpuStartup();
#endif
        _initialized = true;

        // Pin BLAS backends to a single thread per xUnit worker. Without this,
        // MKL / OpenBLAS / OMP default to spinning up ProcessorCount threads
        // PER xUnit worker thread — on a 32-core box with maxParallelThreads=0
        // that is 32×32 = 1024 contending threads, and matmul-heavy tests
        // (ResNet, layer-serialization roundtrips, diffusion forward passes)
        // starve each other out and hit their [Fact(Timeout=30000)] ceiling.
        // Pinning BLAS to 1 thread makes test-level xUnit parallelism the
        // *only* source of concurrency — measured to cut flaky layer-test
        // timeouts from 30 to 4 on a 16-core/32-thread Windows box and to
        // leave BLAS-heavy shards (NN-Classic) slightly faster. See #1166.
        //
        // Must be set BEFORE the native BLAS DLL first resolves, which
        // happens on the first matmul dispatch. [ModuleInitializer] runs
        // on first reference to this assembly — i.e. before any test
        // method body and so before any BLAS call. On net471 the
        // CpuOnlyFixture ctor also calls EnsureInitialized() which flows
        // here; that path is best-effort since the collection fixture may
        // run after MKL is already pinned from an earlier process event,
        // but MKL honours the env var on re-read via mkl_set_num_threads_local.
        System.Environment.SetEnvironmentVariable("OMP_NUM_THREADS",      "1");
        System.Environment.SetEnvironmentVariable("MKL_NUM_THREADS",      "1");
        System.Environment.SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "1");

        // The same pinning, for the MANAGED engine — which the three env vars above do not reach.
        // #1166 removed native BLAS oversubscription but CpuParallelSettings.MaxDegreeOfParallelism
        // still defaulted to ProcessorCount, so managed BlasManaged GEMMs re-created exactly the
        // pathology #1166 describes: 16 xUnit workers x 16 managed threads = 256 threads on 16
        // cores. That matters most for the ModelFamily shard, whose tests are almost entirely
        // managed-engine model forwards.
        //
        // Measured symptom: tests reporting a ~1 ms duration alongside a [Fact(Timeout)] failure —
        // starved while queued, never executing. In isolation the victims had four to eight times
        // of headroom (13 s/60 s, 14 s/60 s, 15 s/120 s, 18 s/120 s, 34 s/180 s). The victim SET
        // also shifted between runs, which is what marks it as contention rather than any
        // individual test being marginal: serializing one round's casualties simply starved a
        // different five the next round.
        //
        // Heavy classes that genuinely want the whole machine are unaffected:
        // FoundationScaleCpuFixture raises this back to ProcessorCount for the serialized
        // FoundationScaleSerial collection and restores it on dispose — its "defensive: restore the
        // all-cores default in case an earlier test capped it" branch is written for exactly this.
        //
        // AIDOTNET_TEST_CPU_MDOP exists so the COST of this cap can be A/B measured without a
        // rebuild between arms — a rebuild in the middle of a timing run changes what is warm and
        // makes the two arms incomparable. It is a measurement hook only: unset, malformed, or
        // non-positive all fall through to 1, so the shipped default is exactly as it was and no CI
        // configuration can weaken it by accident.
        int managedDop = 1;
        string? dopOverride = System.Environment.GetEnvironmentVariable("AIDOTNET_TEST_CPU_MDOP");
        if (!string.IsNullOrWhiteSpace(dopOverride)
            && int.TryParse(dopOverride, out int parsedDop)
            && parsedDop > 0)
        {
            managedDop = parsedDop;
        }
        AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism = managedDop;

        // Force CPU-only mode for all tests
        // This prevents GPU/OpenCL errors on systems without proper GPU support
        try
        {
#if AIDOTNET_TEST_ATTRIBUTION
            // Observe the reset inputs at the original reset site, after the
            // environment/parallelism setup. A CPU result alone cannot tell us
            // whether reset disposed a previous GPU engine or invoked logging.
            var resetEngine = AiDotNetEngine.Current;
            AiDotNet.TestImpact.Xunit.RuntimeContractInitialization.RecordCpuResetInput(new(
                resetEngine is null ? AiDotNet.TestImpact.RuntimeCpuEntryMode.Missing :
                resetEngine.GetType() == typeof(CpuEngine) ? AiDotNet.TestImpact.RuntimeCpuEntryMode.PlainCpu :
                resetEngine is CpuEngine ? AiDotNet.TestImpact.RuntimeCpuEntryMode.DerivedCpu : AiDotNet.TestImpact.RuntimeCpuEntryMode.Other,
                !string.IsNullOrEmpty(System.Environment.GetEnvironmentVariable("AIDOTNET_QUIET"))
                    ? AiDotNet.TestImpact.RuntimeCpuLogging.Suppressed : AiDotNet.TestImpact.RuntimeCpuLogging.MayInvokeCallbacks));
#endif
            AiDotNetEngine.ResetToCpu();
#if AIDOTNET_TEST_ATTRIBUTION
            AiDotNet.TestImpact.Xunit.RuntimeContractInitialization.RecordCpuResetCompletion();
#endif
        }
        catch
        {
            // Ignore errors during initialization - CPU mode may already be active
        }

        // Set a default license key for all tests so that serialize/deserialize/save/load
        // tests don't depend on trial state. Tests that explicitly test trial behavior
        // (e.g., ModelPersistenceGuardTests, AiModelBuilderLicensingTests) clear this
        // in their own setup via ClearAllLicenseSources().
        //
        // Injected UNLESS a real OFFLINE-verifiable key is already configured. A key that validates
        // offline — v2 `aidn2` (asymmetric) or legacy `aidn.` (HMAC) — lifts the persistence cap
        // deterministically without the network, so we keep it (this is the CI `aidn2` key path) and must
        // NOT clobber its build key. But a MISSING key, or a server-only `AIDN-*` key, would force the
        // entire save/load-heavy suite onto the online license server every operation AND — for a
        // community-tier key under capability-authoritative gating — fail to lift the save cap, draining
        // the free-trial op budget until persistence tests throw LicenseRequiredException. In those cases
        // install a synthetic offline license so the suite is deterministically licensed; the real
        // online/community-key path is exercised explicitly by LicenseE2ETests, not the whole suite.
        // Keep the configured env key ONLY when it actually VERIFIES offline as Active AND grants the
        // persistence capability the save/load-heavy suite needs — not merely when its SHAPE looks
        // offline-verifiable. A structural check (IsAsymmetricKeyFormat/IsSignedKeyFormat) would keep a
        // forged, expired, scope-mismatched, revoked, or capability-limited (e.g. community, no model:save)
        // token, skip the synthetic license, and let the shared trial budget drain until persistence tests
        // throw LicenseRequiredException. So run the real offline validator (ServerUrl="" = offline-only) and
        // require Active + the model:save capability — exactly what
        // ModelPersistenceGuard itself honours. The scope-bound CI aidn2 key still qualifies because CI sets
        // AIDOTNET_LICENSE_SCOPE, so it verifies Active here and is (correctly) kept.
        // The test host never fetches the real revocation list in the background, whatever license it runs
        // with (tests that exercise the refresh install their own HTTP client, which re-enables it for that flow).
        AiDotNet.Helpers.OnlineLicenseServices.RevocationListRefreshDisabledForTesting = true;
        string? _envLicenseKey = System.Environment.GetEnvironmentVariable("AIDOTNET_LICENSE_KEY");
        bool _envKeyOfflineUsable = false;
        if (!string.IsNullOrWhiteSpace(_envLicenseKey))
        {
            var _envResult = new AiDotNet.Helpers.LicenseValidator(
                new AiDotNet.Models.AiDotNetLicenseKey(_envLicenseKey) { ServerUrl = string.Empty }).Validate();
            _envKeyOfflineUsable = _envResult.Status == AiDotNet.Enums.LicenseKeyStatus.Active
                && _envResult.HasCapability(AiDotNet.Helpers.LicenseCapabilities.ModelSave);
        }
        if (!_envKeyOfflineUsable)
        {
            // Inject the test build key process-wide: model-file (AIMF) key derivation still mixes in the
            // build key, and tests needing a different one scope it via LicenseTestSupport.WithBuildKey.
            AiDotNet.Helpers.BuildKeyProvider.OverrideForTesting(Helpers.LicenseTestSupport.TestBuildKey);

            // Trust the ephemeral test signing key process-wide, alongside whatever keys the build embeds,
            // so the default license below verifies offline in EVERY collection (serialize/persistence-gated
            // tests would otherwise fail closed with LicenseRequiredException). Offline validation accepts
            // only signed aidn2 tokens, and only for the capabilities they carry.
            var _trustedKeys = AiDotNet.Helpers.LicensePublicKeyProvider.CurrentSnapshot() is { } _embedded
                ? new System.Collections.Generic.Dictionary<string, byte[]>(
                    System.Linq.Enumerable.ToDictionary(_embedded, kv => kv.Key, kv => kv.Value), System.StringComparer.Ordinal)
                : new System.Collections.Generic.Dictionary<string, byte[]>(System.StringComparer.Ordinal);
            _trustedKeys[Helpers.LicenseTestSupport.TestKid] = Helpers.LicenseTestSupport.TestPublicKey;
            AiDotNet.Helpers.LicensePublicKeyProvider.OverrideForTesting(_trustedKeys);

            // A REAL signed enterprise aidn2 token carrying every paid capability.
            System.Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY",
                Helpers.LicenseTestSupport.ValidOfflineKey("testdefault1"));
        }
#if AIDOTNET_TEST_ATTRIBUTION
        // DirectGpuTensorEngine also derives from CpuEngine. Only the exact CPU
        // implementation satisfies this opt-in runtime observation.
        AiDotNet.TestImpact.Xunit.RuntimeContractInitialization.RecordCpuCompletion(
            AiDotNetEngine.Current?.GetType() == typeof(CpuEngine), AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
#endif
    }
}
