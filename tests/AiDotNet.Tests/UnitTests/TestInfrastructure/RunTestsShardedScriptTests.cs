using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TestInfrastructure;

/// <summary>
/// scripts/run-tests-sharded.ps1 is the local sharded runner. Its -IncludeIntegration shard selects the whole
/// IntegrationTests namespace, which also holds required-GPU contracts (Category=GPU) that fail on a CPU-only host,
/// so that shard must leave Category=GPU to the GPU shard.
/// </summary>
public class RunTestsShardedScriptTests
{
    [SkippableFact]
    public void IntegrationShard_ExcludesGpuCategory_WithOrWithoutTheGpuShard()
    {
        string? shell = FindPowerShell();
        Skip.If(shell is null, "PowerShell is not available on this host.");

        foreach (var extra in new[] { "", " -IncludeGpu" })
        {
            var lines = RunListShards(shell!, "-IncludeIntegration" + extra);
            var integration = lines.Single(l => l.StartsWith("AiDotNet.Tests - Integration\t", StringComparison.Ordinal));
            var parts = integration.Split('\t')[1].Split('&');
            Assert.Contains("Category!=GPU", parts);
            Assert.Contains("FullyQualifiedName~AiDotNet.Tests.IntegrationTests", parts);
            Assert.Equal(parts.Length, parts.Distinct(StringComparer.Ordinal).Count());
        }
    }

    private static string[] RunListShards(string shell, string arguments)
    {
        string script = Path.Combine(FindRepositoryRoot(), "scripts", "run-tests-sharded.ps1");
        var info = new ProcessStartInfo(shell, $"-NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{script}\" {arguments} -ListShards")
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        using var process = Process.Start(info)!;
        var stderrTask = process.StandardError.ReadToEndAsync();
        string stdout = process.StandardOutput.ReadToEnd();
        Assert.True(process.WaitForExit(60000), "run-tests-sharded.ps1 -ListShards did not exit within 60 s.");
        string stderr = stderrTask.Result;
        Assert.True(process.ExitCode == 0, $"run-tests-sharded.ps1 exited with {process.ExitCode}: {stderr}");
        return stdout.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
    }

    private static string? FindPowerShell()
    {
        string[] candidates = Environment.OSVersion.Platform == PlatformID.Win32NT
            ? new[] { "pwsh.exe", "powershell.exe" }
            : new[] { "pwsh" };
        var paths = (Environment.GetEnvironmentVariable("PATH") ?? string.Empty).Split(Path.PathSeparator);
        foreach (var candidate in candidates)
        {
            foreach (var dir in paths.Where(d => d.Length > 0))
            {
                string full = Path.Combine(dir.Trim(), candidate);
                if (File.Exists(full))
                {
                    return full;
                }
            }
        }

        return null;
    }

    private static string FindRepositoryRoot()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "AiDotNet.sln")))
            {
                return dir.FullName;
            }
        }

        throw new InvalidOperationException("Could not find the repository root (AiDotNet.sln) above the test output directory.");
    }
}
