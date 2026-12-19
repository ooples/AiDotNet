using AiDotNet.Exceptions;
using AiDotNet.Helpers;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.Helpers;

public partial class ModelPersistenceGuardTests
{
    [Fact(Timeout = 60000)]
    public async Task EnforceBeforeSave_ActiveLicenseWithNoCapabilities_DoesNotUnlockSaving()
    {
        // A result with no capabilities used to be treated as "grants everything", which let a forged legacy
        // HMAC key unlock every operation. It now grants nothing: with the trial spent, saving is refused.
        await Task.Yield();
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", LicenseTestSupport.SignedKeyV2(sub: "no-caps", caps: null));

        WithIsolatedTrial(() =>
        {
            var manager = new TrialStateManager(_trialFilePath);
            for (int i = 0; i < TrialStateManager.TrialOperationLimit; i++)
            {
                manager.RecordOperationOrThrow();
            }

            Assert.Throws<LicenseRequiredException>(() => ModelPersistenceGuard.EnforceBeforeSave());
        });
    }

    [Fact(Timeout = 60000)]
    public async Task EnforceBeforeSave_ActiveLicenseWithModelSave_SavesWithTrialSpent()
    {
        await Task.Yield();
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", LicenseTestSupport.ValidOfflineKey("with-caps"));

        WithIsolatedTrial(() =>
        {
            var manager = new TrialStateManager(_trialFilePath);
            for (int i = 0; i < TrialStateManager.TrialOperationLimit; i++)
            {
                manager.RecordOperationOrThrow();
            }

            ModelPersistenceGuard.EnforceBeforeSave();
        });
    }
}
