using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Models;

namespace AiDotNet.Helpers;

/// <summary>
/// Centralized enforcement point for model persistence licensing.
/// All SaveModel/LoadModel and Serialize/Deserialize implementations must call through
/// this guard to ensure trial/license compliance.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> This class acts as a gatekeeper for all model save and load operations.
/// It checks whether you have a valid license or are within the free trial period before
/// allowing the operation to proceed. Training and inference are never restricted.</para>
/// <para>
/// Internal code paths (such as <c>ModelLoader.SaveEncrypted</c>) that need to call
/// <c>Serialize()</c> or <c>Deserialize()</c> as part of an already-guarded save/load
/// operation use <see cref="InternalOperation"/> to suppress double-counting.
/// </para>
/// </remarks>
internal static class ModelPersistenceGuard
{
    /// <summary>
    /// Ambient nesting counter for internal persistence operations.
    /// When greater than zero, <see cref="EnforceBeforeSerialize"/> and
    /// <see cref="EnforceBeforeDeserialize"/> are no-ops to avoid double-counting.
    /// Uses a counter instead of a boolean to support nested InternalOperation scopes.
    /// </summary>
    /// <remarks>
    /// Uses <see cref="AsyncLocal{T}"/> instead of <c>[ThreadStatic]</c>: an
    /// <c>await</c> inside an <see cref="InternalOperation"/> scope can resume
    /// on a different thread-pool thread, at which point a thread-static
    /// counter reads as <c>0</c> on the new thread and the guard fires on an
    /// operation that should have been suppressed. <see cref="AsyncLocal{T}"/>
    /// flows with the logical call context, so the counter survives the
    /// continuation.
    /// </remarks>
    private static readonly AsyncLocal<int> _internalOperationDepth = new();

    /// <summary>
    /// Marks the current logical call context as executing an internal persistence operation.
    /// While the returned scope is active, <see cref="EnforceBeforeSerialize"/> and
    /// <see cref="EnforceBeforeDeserialize"/> will not count operations.
    /// Supports nesting — only the outermost scope's disposal re-enables enforcement.
    /// </summary>
    /// <remarks>
    /// Issue #1195 §2c: also enters the tensor-layer's
    /// <c>PersistenceGuard.InternalOperation()</c> when the tensor licensing
    /// API is present, so an upstream save/load that internally invokes a
    /// tensor reader/writer (e.g., <c>.gguf</c> / <c>.safetensors</c>) ticks
    /// the trial counter exactly once at the upstream layer rather than
    /// double-counting through the tensor layer too.
    /// </remarks>
    /// <returns>An <see cref="IDisposable"/> that decrements the depth counter when disposed.</returns>
    /// <example>
    /// <code>
    /// using (ModelPersistenceGuard.InternalOperation())
    /// {
    ///     byte[] bytes = model.Serialize(); // Will not trigger guard
    /// }
    /// </code>
    /// </example>
    internal static IDisposable InternalOperation()
    {
        _internalOperationDepth.Value++;
        IDisposable tensorScope;
        try
        {
            tensorScope = TensorLicenseFlow.InternalOperation();
        }
        catch
        {
            // Roll back the depth increment if acquiring the tensor-side scope throws. Otherwise this
            // logical (AsyncLocal) context would be left permanently at depth > 0 — i.e. stuck in
            // save/load bypass mode — because no InternalOperationScope was returned to decrement it.
            _internalOperationDepth.Value--;
            throw;
        }
        return new InternalOperationScope(tensorScope);
    }

    /// <summary>
    /// Enforces trial/license requirements before a save operation.
    /// Must be called at the start of every SaveModel() implementation.
    /// </summary>
    /// <remarks>
    /// Save is normally a user-facing entry point and counts against the trial,
    /// but server-side infrastructure (the AiDotNet.Serving controllers, the
    /// federated coordinator's per-round global-model checkpoints, model
    /// registry writers) explicitly opens an <see cref="InternalOperation"/>
    /// scope around its internal Save calls to declare "this is not a
    /// user-driven save/load". When that scope is active, suppress trial
    /// counting — otherwise infrastructure that persists many artifacts per
    /// process (e.g. a federated run saving the aggregated model every round)
    /// would exhaust the trial against itself even though no user persistence
    /// happened. This mirrors <see cref="EnforceBeforeLoad"/> exactly.
    ///
    /// <see cref="InternalOperation"/> is an <c>internal</c> API — it is not
    /// reachable from user code, so honoring it here does not let a user bypass
    /// licensing. User-facing SaveModel/LoadModel calls run at depth 0 and
    /// still count. The nested byte-level <see cref="EnforceBeforeSerialize"/>
    /// an already-guarded Save invokes remains suppressed to avoid double-counting.
    /// </remarks>
    /// <exception cref="LicenseRequiredException">
    /// Thrown when the free trial has expired and no valid license is configured.
    /// </exception>
    internal static void EnforceBeforeSave()
    {
        if (_internalOperationDepth.Value > 0) return;
        EnforceCore(LicenseCapabilities.ModelSave);
    }

    /// <summary>
    /// Enforces trial/license requirements before a load operation.
    /// Must be called at the start of every LoadModel()/Deserialize() file-based implementation.
    /// </summary>
    /// <remarks>
    /// Load is normally a user-facing entry point and counts against the trial,
    /// but server-side infrastructure (the AiDotNet.Serving controllers, model
    /// registry loaders, federated coordinator round-trips) explicitly opens an
    /// <see cref="InternalOperation"/> scope around their internal Load calls
    /// to declare "this is not a user-driven save/load". When that scope is
    /// active, suppress trial counting — otherwise serving infrastructure that
    /// loads many models per process would exhaust the 10-op trial against
    /// itself even though no actual user persistence happened.
    ///
    /// User-facing SaveModel/LoadModel calls do NOT open an internal scope, so
    /// they still count against the trial via <see cref="EnforceBeforeSave"/>.
    /// </remarks>
    /// <exception cref="LicenseRequiredException">
    /// Thrown when the free trial has expired and no valid license is configured.
    /// </exception>
    internal static void EnforceBeforeLoad()
    {
        if (_internalOperationDepth.Value > 0) return;
        // Load is not a paid gate — any Active license (or the trial) permits it.
        EnforceCore(LicenseCapabilities.None);
    }

    /// <summary>
    /// Enforces trial/license requirements before a Serialize() call.
    /// This is a no-op when called from an internal pipeline (e.g., ModelLoader)
    /// that already performed its own enforcement via <see cref="EnforceBeforeSave"/>.
    /// </summary>
    /// <exception cref="LicenseRequiredException">
    /// Thrown when called directly by user code and the free trial has expired.
    /// </exception>
    internal static void EnforceBeforeSerialize()
    {
        if (_internalOperationDepth.Value > 0) return;
        EnforceCore(LicenseCapabilities.ModelSave);
    }

    /// <summary>
    /// Enforces trial/license requirements before a Deserialize() call.
    /// This is a no-op when called from an internal pipeline (e.g., ModelLoader)
    /// that already performed its own enforcement via <see cref="EnforceBeforeLoad"/>.
    /// </summary>
    /// <exception cref="LicenseRequiredException">
    /// Thrown when called directly by user code and the free trial has expired.
    /// </exception>
    internal static void EnforceBeforeDeserialize()
    {
        if (_internalOperationDepth.Value > 0) return;
        // Deserialize/load is not a paid gate — any Active license (or the trial) permits it.
        EnforceCore(LicenseCapabilities.None);
    }

    /// <summary>
    /// Cached LicenseValidator instance. Created once when a license key is first resolved,
    /// then reused for subsequent validations (the validator caches its server response internally).
    /// </summary>
    private static LicenseValidator? _validator;
    private static AiDotNetLicenseKey? _validatorConfig;
    private static bool _usesBuilderConfig;
    private static readonly object _validatorLock = new();

    /// <summary>
    /// License key set by AiModelBuilder during BuildAsync. Flows through
    /// async continuations via <see cref="AsyncLocal{T}"/> so a
    /// <c>BuildAsync</c> that <c>await</c>s and resumes on a different
    /// thread still sees the same key when the guard fires on the post-
    /// await thread.
    /// </summary>
    private static readonly AsyncLocal<AiDotNet.Models.AiDotNetLicenseKey?> _activeBuilderLicenseKey = new();

    /// <summary>
    /// Trial-file path override used by the test suite so regression tests
    /// can exercise <see cref="EnforceCore"/> against an isolated trial.json
    /// without mutating <c>~/.aidotnet/trial.json</c> on the developer's
    /// real machine. <see langword="null"/> (default) means the real
    /// default path is used.
    /// </summary>
    /// <remarks>
    /// <see cref="AsyncLocal{T}"/>, not <c>[ThreadStatic]</c>: tests may
    /// <c>await</c> inside the scope (e.g., <c>AiModelBuilder.BuildAsync</c>
    /// regressions) and continuations often resume on a different thread-pool
    /// thread; a thread-static override would be lost after the await.
    /// </remarks>
    private static readonly AsyncLocal<string?> _testTrialFilePathOverride = new();

    /// <summary>
    /// Sets an isolated trial-file path for the current logical call context.
    /// Returns an <see cref="IDisposable"/> that restores the previous override
    /// on dispose. Intended for test isolation only — not a public API.
    /// </summary>
    /// <param name="path">The trial-file path to use for the duration of
    /// the scope. Pass <see langword="null"/> to clear any existing
    /// override.</param>
    internal static IDisposable SetTestTrialFilePathOverride(string? path)
    {
        string? previous = _testTrialFilePathOverride.Value;
        _testTrialFilePathOverride.Value = path;
        return new TestTrialFilePathOverrideScope(previous);
    }

    /// <summary>
    /// The trial-file path override active for the current logical call context,
    /// or <see langword="null"/> when no override is set (production / default path).
    /// Test-only: lets a test that manipulates trial state directly target the same
    /// isolated file the guard reads. Not a public API.
    /// </summary>
    internal static string? CurrentTestTrialFilePath => _testTrialFilePathOverride.Value;

    private sealed class TestTrialFilePathOverrideScope : IDisposable
    {
        private readonly string? _previous;
        public TestTrialFilePathOverrideScope(string? previous) => _previous = previous;
        public void Dispose() => _testTrialFilePathOverride.Value = _previous;
    }

    /// <summary>
    /// Sets the active builder license key for the current logical call context.
    /// Called by AiModelBuilder at the start of BuildAsync.
    /// </summary>
    /// <remarks>
    /// Issue #1195 §2b: also flows the key into the tensor layer when the
    /// tensor licensing API is present. Both layers' <c>AsyncLocal</c>-backed
    /// scopes flow with the call context, so inner build code transparently
    /// sees both keys and the disposal at the end of <c>BuildAsync</c>
    /// releases both.
    /// </remarks>
    internal static IDisposable SetActiveLicenseKey(AiDotNet.Models.AiDotNetLicenseKey? key)
    {
        AiDotNet.Models.AiDotNetLicenseKey? previous = _activeBuilderLicenseKey.Value;
        _activeBuilderLicenseKey.Value = key;
        IDisposable tensorScope = TensorLicenseFlow.SetActiveLicenseKey(key);
        return new ActiveLicenseKeyScope(previous, tensorScope);
    }

    private sealed class ActiveLicenseKeyScope : IDisposable
    {
        private readonly AiDotNet.Models.AiDotNetLicenseKey? _previous;
        private readonly IDisposable _tensorScope;
        public ActiveLicenseKeyScope(AiDotNet.Models.AiDotNetLicenseKey? previous, IDisposable tensorScope)
        {
            _previous = previous;
            _tensorScope = tensorScope;
        }
        public void Dispose()
        {
            // LIFO: release the tensor-side scope before clearing the
            // upstream value so any tensor-side teardown that consults the
            // upstream key still finds it.
            try { _tensorScope.Dispose(); }
            finally { _activeBuilderLicenseKey.Value = _previous; }
        }
    }

    /// <summary>
    /// The single licensing rule for persistence, shared by the guard and <c>AiModelBuilder.SaveModel/LoadModel</c>:
    /// an <see cref="LicenseKeyStatus.Active"/> result licenses an operation only when it grants
    /// <paramref name="requiredCapability"/>; a <see cref="LicenseKeyStatus.ValidationPending"/> result (server
    /// unreachable) only when a recent signed online-validation receipt for this key granted it. A signed aidn2
    /// token is never pending (it is always verified locally), so only its own Active result counts.
    /// </summary>
    internal static bool IsLicensedFor(LicenseValidationResult result, string licenseKey, string requiredCapability)
    {
        switch (result.Status)
        {
            case LicenseKeyStatus.Active:
                return string.IsNullOrEmpty(requiredCapability) || result.HasCapability(requiredCapability);
            case LicenseKeyStatus.ValidationPending:
                return !AsymmetricLicenseVerifier.LooksLikeToken(licenseKey)
                    && OnlineValidationAttestation.HasCapabilityWithin(
                        licenseKey, OnlineValidationAttestation.AttestationValidity, requiredCapability);
            default:
                return false;
        }
    }

    /// <summary>
    /// Shared enforcement logic: checks for a license key first (with server validation),
    /// then falls back to trial operation counting. Emits anonymous telemetry events if enabled.
    /// </summary>
    private static void EnforceCore(string requiredCapability)
    {
        // Check if a license key is available:
        // 1. Builder's configured key (thread-static, set during BuildAsync)
        // 2. Environment variable (AIDOTNET_LICENSE_KEY)
        // 3. File (AIDOTNET_LICENSE_FILE, else ~/.aidotnet/license.key)
        var builderKey = _activeBuilderLicenseKey.Value;
        string? resolvedKey = LicenseKeyResolver.Resolve(builderKey);
        if (resolvedKey is not null && resolvedKey.Trim().Length > 0)
        {
            string licenseKey = resolvedKey.Trim();
            var result = ValidateLicenseKey(licenseKey, builderKey);

            switch (result.Status)
            {
                case LicenseKeyStatus.Active:
                    // Capability-authoritative gating: an Active license lifts the cap for THIS operation
                    // only when it actually grants the required capability. A result that carries NO
                    // capabilities grants nothing (it used to grant everything, which let a forged legacy
                    // HMAC key unlock every operation). An Active license that lacks the capability falls
                    // THROUGH to trial counting (community behaviour) rather than throwing: e.g. a community
                    // key still gets its free-trial saves, but only a save-capable (pro/enterprise) license
                    // gets unlimited saves.
                    if (IsLicensedFor(result, licenseKey, requiredCapability))
                    {
                        LicensingTelemetryCollector.Instance.RecordLicensedOperation("persistence");
                        return;
                    }
                    break; // Active but capability not granted → fall through to the trial path below.

                case LicenseKeyStatus.ValidationPending:
                    // Server unreachable and not validated in-process. Honour it ONLY when this key has a
                    // machine-bound attestation of a recent SUCCESSFUL online validation that granted the
                    // capability this operation needs — otherwise blocking the license server would grant
                    // unlicensed persistence, or let a community key's receipt unlock saving.
                    if (IsLicensedFor(result, licenseKey, requiredCapability))
                    {
                        LicensingTelemetryCollector.Instance.RecordLicensedOperation("persistence");
                        return;
                    }

                    LicensingTelemetryCollector.Instance.RecordLicensingError("validation_pending_no_attestation");
                    throw new LicenseRequiredException(TrialExpirationReason.LicenseInvalid);

                case LicenseKeyStatus.Expired:
                    LicensingTelemetryCollector.Instance.RecordLicensingError("license_expired");
                    throw new LicenseRequiredException(
                        TrialExpirationReason.LicenseExpired);

                case LicenseKeyStatus.Revoked:
                    LicensingTelemetryCollector.Instance.RecordLicensingError("license_revoked");
                    throw new LicenseRequiredException(
                        TrialExpirationReason.LicenseInvalid);

                case LicenseKeyStatus.SeatLimitReached:
                    LicensingTelemetryCollector.Instance.RecordLicensingError("seat_limit_reached");
                    throw new LicenseRequiredException(
                        TrialExpirationReason.SeatLimitReached);

                case LicenseKeyStatus.Invalid:
                default:
                    LicensingTelemetryCollector.Instance.RecordLicensingError("license_invalid");
                    throw new LicenseRequiredException(
                        TrialExpirationReason.LicenseInvalid);
            }
        }

        // No license key — enforce trial limits
        string? overridePath = _testTrialFilePathOverride.Value;
        var trialManager = overridePath is not null
            ? new TrialStateManager(overridePath)
            : new TrialStateManager();
        try
        {
            trialManager.RecordOperationOrThrow();

            // Record successful trial operation telemetry
            var status = trialManager.GetStatus();
            LicensingTelemetryCollector.Instance.RecordTrialOperation(
                status.OperationsUsed, status.OperationsRemaining, status.DaysElapsed);
        }
        catch (LicenseRequiredException ex)
        {
            // Record trial expiration telemetry
            LicensingTelemetryCollector.Instance.RecordTrialExpired(
                ex.ExpirationReason.ToString(),
                ex.OperationsPerformed ?? 0,
                ex.TrialDaysElapsed ?? 0);
            throw;
        }
    }

    /// <summary>
    /// Validates a license key using the cached <see cref="LicenseValidator"/> instance.
    /// Keys resolved from env vars or files are validated in offline-only mode (format/signature check only).
    /// Keys provided as explicit <see cref="AiDotNetLicenseKey"/> objects with a <c>ServerUrl</c>
    /// are validated against the server.
    /// </summary>
    /// <param name="licenseKey">The license key string to validate.</param>
    /// <param name="keyObject">The explicit license key object, or null if resolved from env/file.</param>
    private static LicenseValidationResult ValidateLicenseKey(string licenseKey, AiDotNetLicenseKey? keyObject)
    {
        LicenseValidator validator;

        lock (_validatorLock)
        {
            // A cached answer belongs to the configured validation endpoint and policy as well as the key.
            if (_validator is null || _validatorConfig?.Key != licenseKey || _usesBuilderConfig != (keyObject is not null)
                || (keyObject is not null && (_validatorConfig.ServerUrl != keyObject.ServerUrl
                    || _validatorConfig.OfflineGracePeriod != keyObject.OfflineGracePeriod
                    || _validatorConfig.EnableTelemetry != keyObject.EnableTelemetry
                    || _validatorConfig.Environment != keyObject.Environment)))
            {
                AiDotNetLicenseKey keyConfig;
                if (keyObject is not null)
                {
                    keyConfig = new AiDotNetLicenseKey(licenseKey)
                    {
                        ServerUrl = keyObject.ServerUrl,
                        OfflineGracePeriod = keyObject.OfflineGracePeriod,
                        EnableTelemetry = keyObject.EnableTelemetry,
                        Environment = keyObject.Environment
                    };
                }
                else
                {
                    // Env var or file — route by key format. The validator does
                    // NOT auto-detect: ServerUrl=null always means "use the
                    // default server URL" regardless of key format. We have to
                    // choose explicitly here:
                    //   - Signed `aidn2.{claims}.{sig}` tokens → ServerUrl="" so
                    //     the validator's offline-only branch verifies the token
                    //     locally against the embedded public key (no network).
                    //     Legacy `aidn.{id}.{sig}` HMAC keys are no longer
                    //     offline-verifiable and go to the server like any key.
                    //   - Server-validated `AIDN-PROD-*`/`AIDN-DEV-*` keys →
                    //     ServerUrl=null so the validator hits the default
                    //     license-server endpoint. These carry no signature
                    //     the SDK can verify locally; the server is the only
                    //     source of truth for valid-vs-revoked status.
                    // Picking the wrong branch here is a behavioral regression:
                    // a signed key would suddenly require network reachability,
                    // and an AIDN-* key would be rejected outright by the
                    // offline-only signed-key gate.
                    //
                    // Construct first so AiDotNetLicenseKey's Guard.NotNullOrWhiteSpace
                    // runs on the raw string before anything else inspects it.
                    // A signed aidn2 token keeps the default ServerUrl: the validator still verifies it locally
                    // (never online) and only refreshes the anonymous revocation list in the background.
                    // AIDOTNET_LICENSE_OFFLINE=1 makes that silent too.
                    keyConfig = new AiDotNetLicenseKey(licenseKey);
                }

                _validator = new LicenseValidator(keyConfig);
                _validatorConfig = keyConfig;
                _usesBuilderConfig = keyObject is not null;
            }

            validator = _validator;
        }

        return validator.Validate();
    }

    /// <summary>
    /// Disposable scope that decrements the internal operation depth on dispose
    /// AND releases the tensor-layer InternalOperation scope acquired in
    /// <see cref="InternalOperation"/>. The two are paired so a single user-
    /// facing save/load yields exactly one trial-counter tick (issue #1195).
    /// </summary>
    private sealed class InternalOperationScope : IDisposable
    {
        private readonly IDisposable _tensorScope;
        public InternalOperationScope(IDisposable tensorScope) => _tensorScope = tensorScope;

        public void Dispose()
        {
            // Release tensor side first so any tensor-side teardown that
            // peeks at the upstream depth counter still sees the active
            // value. Then decrement the upstream counter.
            try
            {
                _tensorScope.Dispose();
            }
            finally
            {
                int current = _internalOperationDepth.Value;
                if (current > 0)
                {
                    _internalOperationDepth.Value = current - 1;
                }
            }
        }
    }
}
