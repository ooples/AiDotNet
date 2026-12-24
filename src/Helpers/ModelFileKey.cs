using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Helpers;

/// <summary>
/// Decides, for one save or load of an encrypted model file, whether the licence allows it and which key it uses.
/// </summary>
internal sealed class ModelFileKey
{
    private ModelFileKey(string key, byte[]? decryptionToken, bool isTrial)
    {
        Key = key;
        DecryptionToken = decryptionToken;
        IsTrial = isTrial;
    }

    internal string Key { get; }
    internal byte[]? DecryptionToken { get; }

    /// <summary>Whether the operation counts towards the trial allowance once it has succeeded.</summary>
    internal bool IsTrial { get; }

    internal static ModelFileKey ForSaving(AiDotNetLicenseKey? configured) => Resolve(configured, LicenseCapabilities.ModelSave);

    // LicenseCapabilities.None, as ModelPersistenceGuard.EnforceBeforeLoad: any valid license may load.
    internal static ModelFileKey ForLoading(AiDotNetLicenseKey? configured) => Resolve(configured, LicenseCapabilities.None);

    private static ModelFileKey Resolve(AiDotNetLicenseKey? configured, string capability)
    {
        // Resolve encryption key: license key > build key > trial key
        string? resolved = LicenseKeyResolver.Resolve(configured);
        if (configured is not null && resolved is null)
        {
            // A license key was configured but could not be resolved — fail closed
            throw new InvalidOperationException(
                "A license key was configured but could not be resolved. Verify the license key is valid.");
        }

        if (resolved is not null)
        {
            // Licensed user — always validate through LicenseValidator
            // This ensures env/file keys are also validated, not just keys with a ServerUrl
            var validation = new LicenseValidator(configured ?? new AiDotNetLicenseKey(resolved)).Validate();
            if (IsLicensedPersistence(validation, resolved, capability))
                return new ModelFileKey(resolved, validation.DecryptionToken, isTrial: false);
        }

        // No license, or an active one that does not grant the operation: the trial allowance applies, exactly as in
        // ModelPersistenceGuard.
        return new ModelFileKey(TrialKey(), null, isTrial: true);
    }

    /// <summary>
    /// Refuses a spent trial before anything is written: the operation is only counted after it succeeded, so checking
    /// afterwards would leave the file on disk even though the call throws.
    /// </summary>
    internal void ThrowIfTrialIsSpent()
    {
        if (IsTrial && new TrialStateManager().GetStatus().IsExpired) new TrialStateManager().RecordOperationOrThrow();
    }

    /// <summary>
    /// Opens a file with this key, and with the trial key when this one doesn't fit: the file may have been saved during
    /// the trial, before the user got a licence.
    /// </summary>
    internal TRead Open<TRead>(Func<string, byte[]?, TRead> read)
    {
        using (ModelPersistenceGuard.InternalOperation())
        {
            try
            {
                return read(Key, DecryptionToken);
            }
            catch (System.Security.Cryptography.CryptographicException) when (Key != TrialKey())
            {
                return read(TrialKey(), null);
            }
        }
    }

    /// <summary>Counts a trial operation that succeeded.</summary>
    internal void RecordSuccess()
    {
        if (IsTrial) new TrialStateManager().RecordOperationOrThrow();
    }

    /// <summary>
    /// Applies the persistence licensing rule (<see cref="ModelPersistenceGuard.IsLicensedFor"/>): true when the license
    /// grants <paramref name="capability"/> (or, while the server is unreachable, a recent signed online-validation
    /// receipt for this key granted it); false when the license is Active but does not grant it, so the caller falls back
    /// to the trial allowance; and a <see cref="Exceptions.LicenseRequiredException"/> for every other outcome.
    /// </summary>
    private static bool IsLicensedPersistence(LicenseValidationResult validationResult, string licenseKey, string capability)
    {
        if (ModelPersistenceGuard.IsLicensedFor(validationResult, licenseKey, capability))
        {
            LicensingTelemetryCollector.Instance.RecordLicensedOperation("persistence");
            return true;
        }

        if (validationResult.Status == LicenseKeyStatus.Active)
        {
            return false;
        }

        throw new Exceptions.LicenseRequiredException(
            validationResult.Status switch
            {
                LicenseKeyStatus.Expired => Exceptions.TrialExpirationReason.LicenseExpired,
                LicenseKeyStatus.SeatLimitReached => Exceptions.TrialExpirationReason.SeatLimitReached,
                _ => Exceptions.TrialExpirationReason.LicenseInvalid
            });
    }

    /// <summary>
    /// The deterministic key of trial-mode saves, derived from the machine fingerprint so that trial models can be loaded
    /// on the same machine during the trial period.
    /// </summary>
    internal static string TrialKey()
    {
        string machineId = MachineFingerprint.GetMachineId();
        byte[] keyMaterial = System.Text.Encoding.UTF8.GetBytes("AiDotNet.Trial.EncKey.v1:" + machineId);

        using var sha = System.Security.Cryptography.SHA256.Create();
        return Convert.ToBase64String(sha.ComputeHash(keyMaterial));
    }
}
