using System.Net;
using System.Text;
using AiDotNet.Serving.Configuration;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Xunit;

namespace AiDotNet.Serving.Tests.Security;

/// <summary>
/// #425 Phase 2: rate limiting and abuse prevention on the serving host (<c>ServingSecurity:RateLimiting</c>).
/// Each test runs the real host with the production authentication schemes.
/// </summary>
[Collection("ServingIntegrationTests")]
public sealed class ServingRateLimitingTests
{
    private const string ValidateEndpoint = "/api/licenses/validate";
    private const string Section = "ServingSecurity:RateLimiting";

    [Fact(Timeout = 120000)]
    public async Task LicenseValidation_OverTheLimit_Returns429_WithRetryAfter()
    {
        using var factory = CreateFactory(new Dictionary<string, string?>
        {
            [$"{Section}:LicenseValidation:PermitLimit"] = "2",
            [$"{Section}:LicenseValidation:Window"] = "00:10:00",
            [$"{Section}:LicenseValidation:SegmentsPerWindow"] = "1"
        });
        using var client = factory.CreateClient();

        Assert.NotEqual(HttpStatusCode.TooManyRequests, await PostValidateAsync(client));
        Assert.NotEqual(HttpStatusCode.TooManyRequests, await PostValidateAsync(client));

        using var rejected = await client.PostAsync(ValidateEndpoint, ValidateBody());
        Assert.Equal(HttpStatusCode.TooManyRequests, rejected.StatusCode);
        Assert.True(rejected.Headers.RetryAfter?.Delta is { } delta && delta > TimeSpan.Zero,
            "A rejected request must say when to retry.");
    }

    [Fact(Timeout = 120000)]
    public async Task RetryAfter_IsTheWholeWindow_SoARetryAtThatTimeIsNotStillInsideIt()
    {
        // With six segments, an exhausted segment frees its permits only after the whole minute; advising one
        // segment (10 s) would send the client back while the window still refuses it.
        using var factory = CreateFactory(new Dictionary<string, string?>
        {
            [$"{Section}:LicenseValidation:PermitLimit"] = "1",
            [$"{Section}:LicenseValidation:Window"] = "00:01:00",
            [$"{Section}:LicenseValidation:SegmentsPerWindow"] = "6"
        });
        using var client = factory.CreateClient();

        Assert.NotEqual(HttpStatusCode.TooManyRequests, await PostValidateAsync(client));
        using var rejected = await client.PostAsync(ValidateEndpoint, ValidateBody());

        Assert.Equal(HttpStatusCode.TooManyRequests, rejected.StatusCode);
        Assert.Equal(TimeSpan.FromMinutes(1), rejected.Headers.RetryAfter?.Delta);
    }

    [Fact(Timeout = 120000)]
    public async Task GlobalRejection_OnTheLicenseEndpoint_AdvisesTheGlobalWindow()
    {
        using var factory = CreateFactory(new Dictionary<string, string?>
        {
            [$"{Section}:LicenseValidation:PermitLimit"] = "100",
            [$"{Section}:LicenseValidation:Window"] = "00:01:00",
            [$"{Section}:Global:Enabled"] = "true",
            [$"{Section}:Global:PermitLimit"] = "1",
            [$"{Section}:Global:Window"] = "00:10:00",
            [$"{Section}:Global:SegmentsPerWindow"] = "1"
        });
        using var client = factory.CreateClient();

        Assert.NotEqual(HttpStatusCode.TooManyRequests, await PostValidateAsync(client));
        using var rejected = await client.PostAsync(ValidateEndpoint, ValidateBody());

        Assert.Equal(HttpStatusCode.TooManyRequests, rejected.StatusCode);
        Assert.Equal(TimeSpan.FromMinutes(10), rejected.Headers.RetryAfter?.Delta);
    }

    [Fact(Timeout = 120000)]
    public async Task LicenseValidation_Disabled_NeverRejects()
    {
        using var factory = CreateFactory(new Dictionary<string, string?>
        {
            [$"{Section}:LicenseValidation:Enabled"] = "false",
            [$"{Section}:LicenseValidation:PermitLimit"] = "1"
        });
        using var client = factory.CreateClient();

        for (int i = 0; i < 4; i++)
        {
            Assert.NotEqual(HttpStatusCode.TooManyRequests, await PostValidateAsync(client));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task GlobalLimit_WhenEnabled_ThrottlesEveryEndpoint_ButNotTheHealthProbe()
    {
        using var factory = CreateFactory(new Dictionary<string, string?>
        {
            [$"{Section}:Global:Enabled"] = "true",
            [$"{Section}:Global:PermitLimit"] = "1",
            [$"{Section}:Global:Window"] = "00:10:00",
            [$"{Section}:Global:SegmentsPerWindow"] = "1"
        });
        using var client = factory.CreateClient();

        for (int i = 0; i < 3; i++)
        {
            using var health = await client.GetAsync("/health");
            Assert.Equal(HttpStatusCode.OK, health.StatusCode);
        }

        using var first = await client.GetAsync("/api/models");
        Assert.NotEqual(HttpStatusCode.TooManyRequests, first.StatusCode);
        using var second = await client.GetAsync("/api/models");
        Assert.Equal(HttpStatusCode.TooManyRequests, second.StatusCode);
    }

    [Fact]
    public void Defaults_LimitLicenseValidation_AndLeaveTheGlobalLimitOff()
    {
        var options = new ServingSecurityOptions();

        options.Validate();

        Assert.True(options.RateLimiting.LicenseValidation.Enabled);
        Assert.Equal(30, options.RateLimiting.LicenseValidation.PermitLimit);
        Assert.False(options.RateLimiting.Global.Enabled);
    }

    [Theory]
    [InlineData(0, 60, 1, 0, "PermitLimit")]
    [InlineData(5, 0, 1, 0, "Window")]
    [InlineData(5, 60, 0, 0, "SegmentsPerWindow")]
    [InlineData(5, 60, 1, -1, "QueueLimit")]
    public void Validate_RejectsOutOfRangeSettings_NamingTheSetting(int permits, int windowSeconds, int segments, int queue, string setting)
    {
        var options = new ServingSecurityOptions();
        options.RateLimiting.LicenseValidation = new ServingRateLimitPolicyOptions
        {
            PermitLimit = permits,
            Window = TimeSpan.FromSeconds(windowSeconds),
            SegmentsPerWindow = segments,
            QueueLimit = queue
        };

        var ex = Assert.Throws<InvalidOperationException>(() => options.Validate());
        Assert.Contains($"ServingSecurity:RateLimiting:LicenseValidation:{setting}", ex.Message);
    }

    private static async Task<HttpStatusCode> PostValidateAsync(HttpClient client)
    {
        using var response = await client.PostAsync(ValidateEndpoint, ValidateBody());
        return response.StatusCode;
    }

    private static StringContent ValidateBody() =>
        new("{\"key\":\"not-a-real-license-key\",\"machineId\":\"rate-limit-test\"}", Encoding.UTF8, "application/json");

    private static WebApplicationFactory<Program> CreateFactory(IReadOnlyDictionary<string, string?> settings) =>
        new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
        {
            foreach (var setting in settings)
            {
                builder.UseSetting(setting.Key, setting.Value);
            }
        });
}
