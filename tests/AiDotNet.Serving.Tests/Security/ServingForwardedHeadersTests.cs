using System.Net;
using AiDotNet.Serving.Configuration;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace AiDotNet.Serving.Tests.Security;

/// <summary>
/// #425: behind a trusted proxy the global rate limit partitions by the client in <c>X-Forwarded-For</c>, and the
/// header is ignored from any other peer, so a caller cannot choose its own bucket.
/// </summary>
[Collection("ServingIntegrationTests")]
public sealed class ServingForwardedHeadersTests
{
    private const string Proxy = "10.0.0.4";
    private const string PeerHeader = "X-Test-Peer";

    [Fact(Timeout = 120000)]
    public async Task TrustedProxy_GlobalLimitPartitionsByTheForwardedClient()
    {
        using var factory = CreateFactory();
        using var client = factory.CreateClient();

        Assert.NotEqual(HttpStatusCode.TooManyRequests, await GetAsync(client, Proxy, "203.0.113.1"));
        Assert.Equal(HttpStatusCode.TooManyRequests, await GetAsync(client, Proxy, "203.0.113.1"));
        // Another client behind the same proxy has its own bucket.
        Assert.NotEqual(HttpStatusCode.TooManyRequests, await GetAsync(client, Proxy, "203.0.113.2"));
    }

    [Fact(Timeout = 120000)]
    public async Task UntrustedPeer_CannotPickItsBucketWithXForwardedFor()
    {
        using var factory = CreateFactory();
        using var client = factory.CreateClient();

        Assert.NotEqual(HttpStatusCode.TooManyRequests, await GetAsync(client, "198.51.100.9", "203.0.113.50"));
        Assert.Equal(HttpStatusCode.TooManyRequests, await GetAsync(client, "198.51.100.9", "203.0.113.51"));
    }

    [Fact]
    public void Defaults_AreOff_AndValid()
    {
        var options = new ServingForwardedHeadersOptions();

        options.Validate("ServingSecurity:ForwardedHeaders");

        Assert.False(options.Enabled);
    }

    [Fact]
    public void Validate_RefusesTrustingEveryone_AndMalformedEntries()
    {
        Assert.Throws<InvalidOperationException>(() =>
            new ServingForwardedHeadersOptions { Enabled = true }.Validate("ServingSecurity:ForwardedHeaders"));

        var badProxy = Assert.Throws<InvalidOperationException>(() =>
            new ServingForwardedHeadersOptions { Enabled = true, KnownProxies = new List<string> { "not-an-ip" } }
                .Validate("ServingSecurity:ForwardedHeaders"));
        Assert.Contains("KnownProxies:0", badProxy.Message, StringComparison.Ordinal);

        var badNetwork = Assert.Throws<InvalidOperationException>(() =>
            new ServingForwardedHeadersOptions { Enabled = true, KnownNetworks = new List<string> { "10.0.0.0/99" } }
                .Validate("ServingSecurity:ForwardedHeaders"));
        Assert.Contains("KnownNetworks:0", badNetwork.Message, StringComparison.Ordinal);

        Assert.Throws<InvalidOperationException>(() =>
            new ServingForwardedHeadersOptions { KnownNetworks = new List<string> { "10.0.0.0/8" }, ForwardLimit = 0 }
                .Validate("ServingSecurity:ForwardedHeaders"));
    }

    [Theory]
    [InlineData("0.0.0.0/0")]
    [InlineData("::/0")]
    public void Validate_RefusesNetworksThatCoverEveryAddress(string network)
    {
        var error = Assert.Throws<InvalidOperationException>(() =>
            new ServingForwardedHeadersOptions { Enabled = true, KnownNetworks = new List<string> { "10.0.0.0/8", network } }
                .Validate("ServingSecurity:ForwardedHeaders"));
        Assert.Contains("KnownNetworks:1", error.Message, StringComparison.Ordinal);
    }

    private static async Task<HttpStatusCode> GetAsync(HttpClient client, string peer, string forwardedFor)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, "/api/models");
        request.Headers.TryAddWithoutValidation(PeerHeader, peer);
        request.Headers.TryAddWithoutValidation("X-Forwarded-For", forwardedFor);
        using var response = await client.SendAsync(request);
        return response.StatusCode;
    }

    private static WebApplicationFactory<Program> CreateFactory() =>
        new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
        {
            builder.UseSetting("ServingSecurity:RateLimiting:Global:Enabled", "true");
            builder.UseSetting("ServingSecurity:RateLimiting:Global:PermitLimit", "1");
            builder.UseSetting("ServingSecurity:RateLimiting:Global:Window", "00:10:00");
            builder.UseSetting("ServingSecurity:RateLimiting:Global:SegmentsPerWindow", "1");
            builder.UseSetting("ServingSecurity:ForwardedHeaders:Enabled", "true");
            builder.UseSetting("ServingSecurity:ForwardedHeaders:KnownProxies:0", Proxy);
            // The test server has no socket: this filter gives each request the connection address it names.
            builder.ConfigureServices(services => services.AddSingleton<IStartupFilter, PeerAddressStartupFilter>());
        });

    private sealed class PeerAddressStartupFilter : IStartupFilter
    {
        public Action<IApplicationBuilder> Configure(Action<IApplicationBuilder> next) => app =>
        {
            app.Use(async (context, nextMiddleware) =>
            {
                if (context.Request.Headers.TryGetValue(PeerHeader, out var peer) && IPAddress.TryParse(peer.ToString(), out var address))
                {
                    context.Connection.RemoteIpAddress = address;
                }

                await nextMiddleware(context);
            });
            next(app);
        };
    }
}
