using System.Text.Json;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace AiDotNet.Serving.Tests;

/// <summary>
/// The serving host's content root must come from the test output, not from a source path recorded on the build
/// machine.
/// </summary>
/// <remarks>
/// CI builds this project once and runs it from the uploaded build output on another runner, whose workspace path
/// can differ (a self-hosted runner's /opt/runner/_work against the hosted build's /home/runner/work). With the
/// package's default manifest every test that started the host threw DirectoryNotFoundException for the build
/// machine's src/AiDotNet.Serving/. The project file rewrites the manifest to "~" (AppContext.BaseDirectory).
/// </remarks>
public class ServingContentRootTests
{
    [Fact]
    public void TheTestManifest_NamesNoBuildMachinePath()
    {
        var manifestPath = Path.Combine(AppContext.BaseDirectory, "MvcTestingAppManifest.json");
        Assert.True(File.Exists(manifestPath), $"{manifestPath} was not copied to the test output.");

        var manifest = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(manifestPath))
            ?? throw new InvalidOperationException($"{manifestPath} is empty.");
        var servingKey = typeof(Program).Assembly.GetName().FullName;

        Assert.True(manifest.ContainsKey(servingKey), $"{manifestPath} has no entry for {servingKey}.");
        Assert.All(manifest, entry => Assert.Equal("~", entry.Value));
    }

    [Fact(Timeout = 60000)]
    public async Task TheServingHost_StartsFromTheTestOutput_WithTheServingAppSettings()
    {
        await Task.Yield();
        using var factory = new ServingTestWebApplicationFactory();
        var environment = factory.Services.GetRequiredService<IWebHostEnvironment>();

        Assert.Equal(
            Path.TrimEndingDirectorySeparator(Path.GetFullPath(AppContext.BaseDirectory)),
            Path.TrimEndingDirectorySeparator(Path.GetFullPath(environment.ContentRootPath)));
        Assert.True(File.Exists(Path.Combine(environment.ContentRootPath, "appsettings.json")),
            "the serving app's appsettings.json is not in the content root, so the host would start without it.");
    }
}
