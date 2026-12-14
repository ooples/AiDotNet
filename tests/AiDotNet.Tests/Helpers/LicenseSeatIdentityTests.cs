using AiDotNet.Enums;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Models;
using Xunit;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// Seat mode sent to the license server. Regression for CI containers each taking a 7-day
/// developer seat: a container without /etc/machine-id fell back to its random hostname, so every container was a
/// new machine and a day of CI filled a 10-seat key.
/// </summary>
public class LicenseSeatIdentityTests
{
    private static System.Func<string, string?> Env(Dictionary<string, string> vars) =>
        name => vars.TryGetValue(name, out var v) ? v : null;

    private static readonly System.Func<string, bool> NoFiles = _ => false;
    private static readonly System.Func<string?> PersistentMachineId = () => "4c4c4544004d3610804bc4c04f4e3732";

    [Fact]
    public void Mode_Workstation_IsPersistent()
    {
        Assert.Equal(LicenseSeatMode.Persistent,
            LicenseSeatIdentity.GetSeatMode(Env(new Dictionary<string, string>()), NoFiles, PersistentMachineId));
    }

    [Theory]
    [InlineData("CI", "true")]
    [InlineData("CI", "1")]
    [InlineData("GITHUB_ACTIONS", "true")]
    [InlineData("TF_BUILD", "True")]
    [InlineData("GITLAB_CI", "true")]
    [InlineData("BUILDKITE", "true")]
    [InlineData("JENKINS_URL", "https://jenkins.example/")]
    [InlineData("TEAMCITY_VERSION", "2024.1")]
    public void Mode_CiSystem_IsEphemeral(string name, string value)
    {
        var env = Env(new Dictionary<string, string> { [name] = value });
        Assert.Equal(LicenseSeatMode.Ephemeral, LicenseSeatIdentity.GetSeatMode(env, NoFiles, PersistentMachineId));
    }

    [Theory]
    [InlineData("false")]
    [InlineData("0")]
    [InlineData("")]
    public void Mode_CiFlagNotTruthy_IsPersistent(string value)
    {
        var env = Env(new Dictionary<string, string> { ["CI"] = value });
        Assert.Equal(LicenseSeatMode.Persistent, LicenseSeatIdentity.GetSeatMode(env, NoFiles, PersistentMachineId));
    }

    [Theory]
    [InlineData("/.dockerenv")]
    [InlineData("/run/.containerenv")]
    public void Mode_ContainerWithoutMachineId_IsEphemeral(string marker)
    {
        var mode = LicenseSeatIdentity.GetSeatMode(
            Env(new Dictionary<string, string>()), path => path == marker, () => null);
        Assert.Equal(LicenseSeatMode.Ephemeral, mode);

        mode = LicenseSeatIdentity.GetSeatMode(
            Env(new Dictionary<string, string>()), path => path == marker, () => "  \n");
        Assert.Equal(LicenseSeatMode.Ephemeral, mode);
    }

    [Fact]
    public void Mode_ContainerWithPersistentMachineId_IsPersistent()
    {
        // A long-lived container that mounts /etc/machine-id is a stable machine, not a throwaway one.
        var mode = LicenseSeatIdentity.GetSeatMode(
            Env(new Dictionary<string, string>()), path => path == "/.dockerenv", PersistentMachineId);
        Assert.Equal(LicenseSeatMode.Persistent, mode);
    }

    [Fact]
    public void Mode_CiAndContainer_IsEphemeral()
    {
        var env = Env(new Dictionary<string, string> { ["GITHUB_ACTIONS"] = "true" });
        Assert.Equal(LicenseSeatMode.Ephemeral,
            LicenseSeatIdentity.GetSeatMode(env, path => path == "/.dockerenv", () => null));
    }

    [Fact]
    public void Mode_HasNoOverrideVariable()
    {
        // The mode is detected only: no AiDotNet-specific variable can turn a CI job into a 7-day seat.
        var env = Env(new Dictionary<string, string>
        {
            ["CI"] = "true",
            ["AIDOTNET_SEAT_MODE"] = "persistent"
        });
        Assert.Equal(LicenseSeatMode.Ephemeral, LicenseSeatIdentity.GetSeatMode(env, NoFiles, PersistentMachineId));
    }

    [Fact]
    public void MachineIdHash_IsTheMachineFingerprintHash()
    {
        // Every process on one machine is one seat; the seat identity is the machine fingerprint only.
        byte[] expected;
        using (var sha = System.Security.Cryptography.SHA256.Create())
        {
            expected = sha.ComputeHash(System.Text.Encoding.UTF8.GetBytes(
                "license-validation:" + MachineFingerprint.GetMachineId()));
        }

        Assert.Equal(System.BitConverter.ToString(expected).Replace("-", string.Empty).ToLowerInvariant(),
            LicenseValidator.GetMachineIdHash());
    }

    [Fact]
    public void WireValue_MatchesTheServerContract()
    {
        // validate-license / issue-license (website/supabase/functions/_shared/seat-mode.ts) accept exactly these.
        Assert.Equal("ephemeral", LicenseSeatIdentity.ToWireValue(LicenseSeatMode.Ephemeral));
        Assert.Equal("persistent", LicenseSeatIdentity.ToWireValue(LicenseSeatMode.Persistent));
    }

    [Fact]
    public void ValidationRequest_CarriesThisProcessSeatMode()
    {
        var validator = new LicenseValidator(new AiDotNetLicenseKey("aidn.test12345678.abcdefghijklmnop")
        {
            ServerUrl = string.Empty,
            EnableTelemetry = false
        });

        var body = validator.BuildRequestBody();

        Assert.True(body.TryGetValue("seat_mode", out var mode));
        Assert.Equal(LicenseSeatIdentity.ToWireValue(LicenseSeatIdentity.GetSeatMode()), mode);
    }

    // Ephemeral seat renewal: a CI process must keep its short lease while it computes between saves.

    private static string RenewalId() => "test-" + System.Guid.NewGuid().ToString("N");

    [Fact]
    public void Renewal_TracksOncePerKey_AndRenewsUntilADefinitiveDenial()
    {
        string id = RenewalId();
        var statuses = new Queue<LicenseKeyStatus>(new[]
        {
            LicenseKeyStatus.Active, LicenseKeyStatus.ValidationPending, LicenseKeyStatus.SeatLimitReached
        });
        int calls = 0;
        try
        {
            Assert.True(EphemeralSeatRenewal.Track(id, () => { calls++; return statuses.Dequeue(); }, System.TimeSpan.FromHours(1)));
            Assert.False(EphemeralSeatRenewal.Track(id, () => LicenseKeyStatus.Active, System.TimeSpan.FromHours(1)));

            Assert.True(EphemeralSeatRenewal.RenewNow(id));
            Assert.True(EphemeralSeatRenewal.IsTracked(id));
            Assert.True(EphemeralSeatRenewal.RenewNow(id)); // server unreachable: keep trying
            Assert.True(EphemeralSeatRenewal.IsTracked(id));
            Assert.True(EphemeralSeatRenewal.RenewNow(id)); // seat lost: stop
            Assert.False(EphemeralSeatRenewal.IsTracked(id));
            Assert.False(EphemeralSeatRenewal.RenewNow(id));
            Assert.Equal(3, calls);
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
            EphemeralSeatRenewal.ClearDenial(id);
        }
    }

    [Theory]
    [InlineData(LicenseKeyStatus.Revoked)]
    [InlineData(LicenseKeyStatus.Expired)]
    [InlineData(LicenseKeyStatus.Invalid)]
    [InlineData(LicenseKeyStatus.SeatLimitReached)]
    public void Renewal_StopsOnEveryDefinitiveDenial(LicenseKeyStatus denial)
    {
        string id = RenewalId();
        try
        {
            EphemeralSeatRenewal.Track(id, () => denial, System.TimeSpan.FromHours(1));
            EphemeralSeatRenewal.RenewNow(id);
            Assert.False(EphemeralSeatRenewal.IsTracked(id));
            Assert.True(EphemeralSeatRenewal.IsDenied(id)); // recorded for every validator of the key
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
            EphemeralSeatRenewal.ClearDenial(id);
        }
    }

    [Fact]
    public void Renewal_AFailingRenewalKeepsTheSeatTracked()
    {
        string id = RenewalId();
        try
        {
            EphemeralSeatRenewal.Track(id, () => throw new System.InvalidOperationException("offline"), System.TimeSpan.FromHours(1));
            Assert.True(EphemeralSeatRenewal.RenewNow(id));
            Assert.True(EphemeralSeatRenewal.IsTracked(id));
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
        }
    }

    [Fact]
    public void Renewal_CallbacksNeverOverlap()
    {
        string id = RenewalId();
        using var entered = new System.Threading.ManualResetEventSlim();
        using var release = new System.Threading.ManualResetEventSlim();
        try
        {
            EphemeralSeatRenewal.Track(id, () =>
            {
                entered.Set();
                release.Wait(System.TimeSpan.FromSeconds(30));
                return LicenseKeyStatus.Active;
            }, System.TimeSpan.FromHours(1));

            var first = System.Threading.Tasks.Task.Run(() => EphemeralSeatRenewal.RenewNow(id));
            Assert.True(entered.Wait(System.TimeSpan.FromSeconds(30)));
            Assert.False(EphemeralSeatRenewal.RenewNow(id)); // the first renewal is still running
            release.Set();
            Assert.True(first.Wait(System.TimeSpan.FromSeconds(30)) && first.Result);
        }
        finally
        {
            release.Set();
            EphemeralSeatRenewal.Stop(id);
        }
    }

    [Fact]
    public void Renewal_RunsOnItsTimerWithoutAnyCaller()
    {
        string id = RenewalId();
        int calls = 0;
        using var renewedTwice = new System.Threading.ManualResetEventSlim();
        try
        {
            EphemeralSeatRenewal.Track(id, () =>
            {
                if (System.Threading.Interlocked.Increment(ref calls) >= 2) renewedTwice.Set();
                return LicenseKeyStatus.Active;
            }, System.TimeSpan.FromMilliseconds(20));

            Assert.True(renewedTwice.Wait(System.TimeSpan.FromSeconds(30)), "the timer did not renew the seat");
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
        }

        int afterStop = System.Threading.Volatile.Read(ref calls);
        System.Threading.Thread.Sleep(200);
        Assert.True(System.Threading.Volatile.Read(ref calls) <= afterStop + 1, "renewal continued after Stop");
    }

    [Fact]
    public void Renewal_IntervalIsWellInsideTheMinimumLease()
    {
        // The server enforces ephemeral_activation_lease >= 1 hour; two renewals must fit in it.
        Assert.True(EphemeralSeatRenewal.RenewalInterval <= System.TimeSpan.FromMinutes(30));
    }

    [Fact]
    public void Renewal_FatalRuntimeErrorsPropagate()
    {
        // Only non-fatal failures count as "server unreachable"; an out-of-memory condition is not swallowed.
        string id = RenewalId();
        try
        {
            EphemeralSeatRenewal.Track(id, () => throw new System.OutOfMemoryException(), System.TimeSpan.FromHours(1));
            Assert.Throws<System.OutOfMemoryException>(() => EphemeralSeatRenewal.RenewNow(id));
            Assert.True(EphemeralSeatRenewal.IsTracked(id));
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
        }
    }

    [Theory]
    [InlineData(typeof(System.OutOfMemoryException), true)]
    [InlineData(typeof(System.AccessViolationException), true)]
    [InlineData(typeof(System.Net.WebException), false)]
    [InlineData(typeof(System.Net.Http.HttpRequestException), false)]
    [InlineData(typeof(System.TimeoutException), false)]
    [InlineData(typeof(System.IO.IOException), false)]
    [InlineData(typeof(Newtonsoft.Json.JsonReaderException), false)]
    public void Outage_ClassificationSharedByValidationAndRenewalLetsOnlyFatalErrorsThrough(System.Type type, bool fatal)
    {
        // LicenseValidator.Validate/ValidateAsync and the seat renewal both treat a non-fatal failure as an
        // unreachable server and let a fatal runtime error propagate; both filter on this one classification.
        var ex = Assert.IsAssignableFrom<System.Exception>(System.Activator.CreateInstance(type));
        Assert.Equal(fatal, EphemeralSeatRenewal.IsFatal(ex));
    }

    [Fact]
    public void Renewal_StoppedRenewalNeverTicks()
    {
        // Stop releases the timer, and a tick that was already queued when it stopped (a disposed timer can still
        // deliver one) never calls the server. The test fires the timer by hand: no wall clock, no race.
        string id = RenewalId();
        int calls = 0;
        var timer = new ManualTimer();
        Assert.True(EphemeralSeatRenewal.Track(id, () =>
        {
            System.Threading.Interlocked.Increment(ref calls);
            return LicenseKeyStatus.Active;
        }, System.TimeSpan.FromMinutes(30), timer.Create));
        Assert.Equal(System.TimeSpan.FromMinutes(30), timer.Interval);
        EphemeralSeatRenewal.Stop(id);

        Assert.True(timer.Disposed);
        timer.Fire();
        Assert.Equal(0, System.Threading.Volatile.Read(ref calls));
        Assert.False(EphemeralSeatRenewal.IsTracked(id));
        Assert.True(EphemeralSeatRenewal.Track(id, () => LicenseKeyStatus.Active, System.TimeSpan.FromHours(1), new ManualTimer().Create));
        EphemeralSeatRenewal.Stop(id);
    }

    [Fact]
    public void Renewal_TicksOnItsTimer()
    {
        string id = RenewalId();
        int calls = 0;
        var timer = new ManualTimer();
        try
        {
            EphemeralSeatRenewal.Track(id, () => { calls++; return LicenseKeyStatus.Active; }, System.TimeSpan.FromMinutes(30), timer.Create);
            timer.Fire();
            timer.Fire();
            Assert.Equal(2, calls);
            Assert.True(EphemeralSeatRenewal.IsTracked(id));
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
        }
    }

    [Fact]
    public void Renewal_DenialReceivedBeforeALaterAcceptance_IsDropped()
    {
        // A renewal is denied (seat limit), but before it commits that verdict a foreground validation succeeds (a seat
        // was freed) and records the acceptance. The older denial must not be stored or stop the renewal.
        string id = RenewalId();
        try
        {
            EphemeralSeatRenewal.Track(id, () =>
            {
                EphemeralSeatRenewal.ClearDenial(id); // the later acceptance, landing while this renewal is in flight
                return LicenseKeyStatus.SeatLimitReached;
            }, System.TimeSpan.FromHours(1), new ManualTimer().Create);

            Assert.True(EphemeralSeatRenewal.RenewNow(id));
            Assert.False(EphemeralSeatRenewal.IsDenied(id));
            Assert.True(EphemeralSeatRenewal.IsTracked(id));
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
            EphemeralSeatRenewal.ClearDenial(id);
        }
    }

    [Fact]
    public void Renewal_DenialWithNoLaterAcceptance_IsStoredAndStopsTheRenewal()
    {
        string id = RenewalId();
        try
        {
            EphemeralSeatRenewal.ClearDenial(id); // an acceptance before the renewal began does not cancel its denial
            EphemeralSeatRenewal.Track(id, () => LicenseKeyStatus.SeatLimitReached, System.TimeSpan.FromHours(1), new ManualTimer().Create);

            Assert.True(EphemeralSeatRenewal.RenewNow(id));
            Assert.True(EphemeralSeatRenewal.IsDenied(id));
            Assert.False(EphemeralSeatRenewal.IsTracked(id));
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
            EphemeralSeatRenewal.ClearDenial(id);
        }
    }

    // A renewal timer the test fires by hand. Like a real timer, Fire still delivers the callback after Dispose: a
    // tick can be queued when the timer is disposed.
    private sealed class ManualTimer : System.IDisposable
    {
        private System.Action? _callback;

        public bool Disposed { get; private set; }

        public System.TimeSpan Interval { get; private set; }

        public System.IDisposable Create(System.Action callback, System.TimeSpan interval)
        {
            _callback = callback;
            Interval = interval;
            return this;
        }

        public void Fire() => _callback?.Invoke();

        public void Dispose() => Disposed = true;
    }
}
