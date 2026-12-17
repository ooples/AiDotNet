using System.Net;
using System.Security.Claims;
using System.Security.Cryptography;
using System.Text;
using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Security.Licensing;
using AiDotNet.Serving.Security.Secrets;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.Configuration;
using Microsoft.IdentityModel.JsonWebTokens;
using Microsoft.IdentityModel.Tokens;
using Xunit;

namespace AiDotNet.Serving.Tests.Security;

/// <summary>
/// #425 Phase 2 (US 2.3): serving secrets come from pluggable providers through <c>secret://</c> references, and
/// verification secrets rotate through lists of previous keys. Missing secrets fail closed.
/// </summary>
[Collection("ServingIntegrationTests")]
public sealed class ServingSecretsTests : IDisposable
{
    private const string Issuer = "https://issuer.test";
    private const string Audience = "aidotnet-serving";
    // A private root per test: the secrets directory and, beside it, the files a traversal would reach.
    private readonly string _root = Path.Combine(Path.GetTempPath(), "serving-secrets-" + Guid.NewGuid().ToString("N"));
    private readonly string _directory;

    public ServingSecretsTests()
    {
        _directory = Path.Combine(_root, "secrets");
        Directory.CreateDirectory(_directory);
    }

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    [Fact]
    public void FileProvider_ReadsOneFilePerSecret_AndTrimsOneTrailingNewline()
    {
        File.WriteAllText(Path.Combine(_directory, "stripe-key"), "sk_test_value\n");
        var provider = new FileSecretProvider(_directory, 1024);

        Assert.True(provider.TryGetSecret("stripe-key", out string value));
        Assert.Equal("sk_test_value", value);
        Assert.False(provider.TryGetSecret("missing", out _));
    }

    [Theory]
    [InlineData("../outside")]
    [InlineData("..")]
    [InlineData(".hidden")]
    [InlineData("sub/dir")]
    [InlineData("C:\\windows")]
    public void FileProvider_RefusesNamesThatLeaveTheDirectory(string name)
    {
        File.WriteAllText(Path.Combine(_root, "outside"), "leak");
        var provider = new FileSecretProvider(_directory, 1024);

        Assert.False(provider.TryGetSecret(name, out _));
    }

    [Fact]
    public void FileProvider_RefusesFilesOverTheSizeLimit()
    {
        File.WriteAllText(Path.Combine(_directory, "big"), new string('x', 100));
        var provider = new FileSecretProvider(_directory, 10);

        Assert.Throws<InvalidOperationException>(() => provider.TryGetSecret("big", out _));
    }

    [Fact]
    public void Resolver_ReplacesReferences_FromEnvironmentFilesAndPluggedProviders()
    {
        string variable = "AIDOTNET_SERVING_TEST_" + Guid.NewGuid().ToString("N");
        Environment.SetEnvironmentVariable(variable, "from-env");
        try
        {
            File.WriteAllText(Path.Combine(_directory, "webhook"), "from-file");
            var configuration = new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
            {
                ["Stripe:SecretKey"] = $"secret://env/{variable}",
                ["Stripe:WebhookSigningSecret"] = "secret://file/webhook",
                ["Custom:Key"] = "secret://vault/db-password",
                ["Plain:Setting"] = "not a reference"
            }).Build();
            var resolver = new ServingSecretResolver(
                new ServingSecretsOptions { FileDirectory = _directory },
                new ISecretProvider[] { new FakeVault() });

            var resolved = resolver.Resolve(configuration);

            Assert.Equal("from-env", resolved["Stripe:SecretKey"]);
            Assert.Equal("from-file", resolved["Stripe:WebhookSigningSecret"]);
            Assert.Equal("vault:db-password", resolved["Custom:Key"]);
            Assert.False(resolved.ContainsKey("Plain:Setting"));
        }
        finally
        {
            Environment.SetEnvironmentVariable(variable, null);
        }
    }

    [Theory]
    [InlineData("secret://env/AIDOTNET_SERVING_TEST_SURELY_UNSET_VARIABLE", "was not found")]
    [InlineData("secret://file/anything", "not configured")]
    [InlineData("secret://nope/x", "not configured")]
    [InlineData("secret://env", "malformed")]
    public void Resolver_FailsClosed_NamingTheSetting(string reference, string expected)
    {
        var configuration = new ConfigurationBuilder()
            .AddInMemoryCollection(new Dictionary<string, string?> { ["Stripe:SecretKey"] = reference }).Build();

        var ex = Assert.Throws<InvalidOperationException>(() =>
            new ServingSecretResolver(new ServingSecretsOptions()).Resolve(configuration));

        Assert.Contains("Stripe:SecretKey", ex.Message, StringComparison.Ordinal);
        Assert.Contains(expected, ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Resolver_NamesTheSetting_WhenAProviderThrows()
    {
        File.WriteAllText(Path.Combine(_directory, "big"), new string('x', 100));
        var configuration = new ConfigurationBuilder()
            .AddInMemoryCollection(new Dictionary<string, string?> { ["Stripe:SecretKey"] = "secret://file/big" }).Build();
        var resolver = new ServingSecretResolver(new ServingSecretsOptions { FileDirectory = _directory, MaxFileBytes = 10 });

        var ex = Assert.Throws<InvalidOperationException>(() => resolver.Resolve(configuration));

        Assert.Contains("Stripe:SecretKey", ex.Message, StringComparison.Ordinal);
        Assert.NotNull(ex.InnerException);
    }

    [Fact]
    public void RequireSecretReferences_RefusesLiteralSecrets_ButNotOtherSettings()
    {
        var literal = new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
        {
            ["ServingSecurity:ApiKeys:HmacSecrets:0"] = "pasted-secret"
        }).Build();
        var harmless = new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
        {
            ["Stripe:SuccessUrl"] = "https://example.test/ok"
        }).Build();
        var resolver = new ServingSecretResolver(new ServingSecretsOptions { RequireSecretReferences = true });

        var ex = Assert.Throws<InvalidOperationException>(() => resolver.Resolve(literal));
        Assert.Contains("ServingSecurity:ApiKeys:HmacSecrets:0", ex.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("pasted-secret", ex.Message, StringComparison.Ordinal);
        Assert.Empty(resolver.Resolve(harmless));
    }

    [Fact(Timeout = 120000)]
    public async Task Host_ReadsTheJwtKeyFromAFile_AndAcceptsPreviousKeysDuringRotation()
    {
        string current = Convert.ToBase64String(RandomNumberGenerator.GetBytes(32));
        string previous = Convert.ToBase64String(RandomNumberGenerator.GetBytes(32));
        string retired = Convert.ToBase64String(RandomNumberGenerator.GetBytes(32));
        File.WriteAllText(Path.Combine(_directory, "jwt-current"), current + "\n");
        File.WriteAllText(Path.Combine(_directory, "jwt-previous"), previous);

        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
        {
            builder.UseSetting("ServingSecurity:Secrets:FileDirectory", _directory);
            builder.UseSetting("ServingSecurity:JwtAuthentication:Enabled", "true");
            builder.UseSetting("ServingSecurity:JwtAuthentication:Issuer", Issuer);
            builder.UseSetting("ServingSecurity:JwtAuthentication:Audience", Audience);
            builder.UseSetting("ServingSecurity:JwtAuthentication:SigningKey", "secret://file/jwt-current");
            builder.UseSetting("ServingSecurity:JwtAuthentication:PreviousSigningKeys:0", "secret://file/jwt-previous");
        });
        using var client = factory.CreateClient();

        Assert.Equal(HttpStatusCode.OK, await GetModelsAsync(client, CreateToken(current)));
        Assert.Equal(HttpStatusCode.OK, await GetModelsAsync(client, CreateToken(previous)));
        Assert.Equal(HttpStatusCode.Unauthorized, await GetModelsAsync(client, CreateToken(retired)));
    }

    [Fact]
    public void Host_StopsWhenAReferencedSecretIsMissing()
    {
        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
        {
            builder.UseSetting("ServingSecurity:Secrets:FileDirectory", _directory);
            builder.UseSetting("Stripe:WebhookSigningSecret", "secret://file/not-there");
        });

        var ex = Assert.Throws<InvalidOperationException>(() => factory.CreateClient());
        Assert.Contains("Stripe:WebhookSigningSecret", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void JwtValidation_RefusesPreviousKeysWithoutACurrentKey_OrShorterThanTheMinimum()
    {
        var noCurrent = new ServingJwtAuthenticationOptions
        {
            Enabled = true,
            Authority = "https://login.example.test",
            Audience = Audience,
            PreviousSigningKeys = new List<string> { Convert.ToBase64String(new byte[32]) }
        };
        Assert.Throws<InvalidOperationException>(() => noCurrent.Validate("ServingSecurity:JwtAuthentication"));

        var shortPrevious = new ServingJwtAuthenticationOptions
        {
            Enabled = true,
            Issuer = Issuer,
            Audience = Audience,
            SigningKey = Convert.ToBase64String(new byte[32]),
            PreviousSigningKeys = new List<string> { "short" }
        };
        var ex = Assert.Throws<InvalidOperationException>(() => shortPrevious.Validate("ServingSecurity:JwtAuthentication"));
        Assert.Contains("PreviousSigningKeys:0", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void StripeWebhookSecrets_AreTriedCurrentFirst_SkippingBlanks()
    {
        var options = new StripeOptions
        {
            WebhookSigningSecret = "whsec_new",
            PreviousWebhookSigningSecrets = new List<string> { " ", "whsec_old" }
        };

        Assert.Equal(new[] { "whsec_new", "whsec_old" }, options.WebhookSecrets());
    }

    [Theory]
    [InlineData("whsec_new")]
    [InlineData("whsec_old")]
    public void StripeWebhook_SignedWithTheCurrentOrAPreviousSecret_IsAccepted(string signingSecret)
    {
        var options = new StripeOptions
        {
            WebhookSigningSecret = "whsec_new",
            PreviousWebhookSigningSecrets = new List<string> { "whsec_old" }
        };
        string json = WebhookJson();

        var stripeEvent = StripeService.ConstructVerifiedEvent(options, json, SignWebhook(json, signingSecret));

        Assert.Equal("evt_rotation_test", stripeEvent.Id);
    }

    [Fact]
    public void StripeWebhook_SignedWithAnUnlistedSecret_IsRejected()
    {
        var options = new StripeOptions
        {
            WebhookSigningSecret = "whsec_new",
            PreviousWebhookSigningSecrets = new List<string> { "whsec_old" }
        };
        string json = WebhookJson();

        Assert.Throws<Stripe.StripeException>(() =>
            StripeService.ConstructVerifiedEvent(options, json, SignWebhook(json, "whsec_other")));
    }

    private static string WebhookJson() =>
        "{\"id\":\"evt_rotation_test\",\"object\":\"event\",\"api_version\":\"" + Stripe.StripeConfiguration.ApiVersion +
        "\",\"created\":1700000000,\"type\":\"customer.subscription.updated\",\"livemode\":false," +
        "\"data\":{\"object\":{\"id\":\"cus_rotation\",\"object\":\"customer\"}}}";

    // Stripe's scheme: t=<unix seconds>,v1=hex(HMAC-SHA256(secret, "<t>.<payload>")).
    private static string SignWebhook(string json, string secret)
    {
        long timestamp = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        using var hmac = new HMACSHA256(Encoding.UTF8.GetBytes(secret));
        byte[] mac = hmac.ComputeHash(Encoding.UTF8.GetBytes($"{timestamp}.{json}"));
        return $"t={timestamp},v1={Convert.ToHexString(mac).ToLowerInvariant()}";
    }

    private static async Task<HttpStatusCode> GetModelsAsync(HttpClient client, string token)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, "/api/models");
        request.Headers.TryAddWithoutValidation("Authorization", "Bearer " + token);
        using var response = await client.SendAsync(request);
        return response.StatusCode;
    }

    private static string CreateToken(string base64Key) =>
        new JsonWebTokenHandler().CreateToken(new SecurityTokenDescriptor
        {
            Issuer = Issuer,
            Audience = Audience,
            Subject = new ClaimsIdentity(new[] { new Claim("sub", "secrets-test-user") }),
            Expires = DateTime.UtcNow.AddMinutes(5),
            SigningCredentials = new SigningCredentials(
                new SymmetricSecurityKey(Convert.FromBase64String(base64Key)), SecurityAlgorithms.HmacSha256)
        });

    private sealed class FakeVault : ISecretProvider
    {
        public string Scheme => "vault";

        public bool TryGetSecret(string name, out string value)
        {
            value = "vault:" + name;
            return true;
        }
    }
}
