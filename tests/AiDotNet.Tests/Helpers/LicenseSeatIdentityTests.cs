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
}
