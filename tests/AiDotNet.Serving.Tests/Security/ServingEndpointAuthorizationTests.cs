using System.Net;
using System.Security.Claims;
using System.Text;
using AiDotNet.Models.Options;
using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Models;
using AiDotNet.Serving.Models.Federated;
using AiDotNet.Serving.Security;
using AiDotNet.Serving.Security.ApiKeys;
using AiDotNet.Serving.Security.Attestation;
using AiDotNet.Serving.Services.Federated;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.IdentityModel.JsonWebTokens;
using Microsoft.IdentityModel.Tokens;
using Xunit;

namespace AiDotNet.Serving.Tests.Security;

/// <summary>
/// Endpoint authorization through the production authentication schemes (not the test handler): model management
/// needs an administrator, every other endpoint needs its API scope, tier defaults never grant Admin, and federated
/// runs are bound to the callers that created and joined them.
/// </summary>
[Collection("ServingIntegrationTests")]
public sealed class ServingEndpointAuthorizationTests
{
    private const int FastIterations = 1_000;
    private const string Issuer = "https://issuer.test";
    private const string Audience = "aidotnet-serving";
    private const string AdminEndpoint = "/api/admin/api-keys/no-such-key/revoke";
    private static readonly string SigningKey = Convert.ToBase64String(Encoding.UTF8.GetBytes("serving-tests-signing-key-0123456789-abcdef"));

    [Fact(Timeout = 120000)]
    public async Task FreeKey_CannotUnloadOrLoadModels()
    {
        using var factory = CreateFactory(new Dictionary<string, string?>());
        using var client = factory.CreateClient();
        string freeKey = await CreateKeyAsync(factory, SubscriptionTier.Free);

        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Delete, "/api/models/prod-model", ApiKeyHeader(freeKey)));
        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Post, "/api/models", ApiKeyHeader(freeKey),
            "{\"name\":\"prod-model\",\"path\":\"other.model\"}"));
    }

    [Theory(Timeout = 120000)]
    [InlineData(SubscriptionTier.Pro)]
    [InlineData(SubscriptionTier.Enterprise)]
    public async Task CustomerTierKeys_AreNotAdministrators(SubscriptionTier tier)
    {
        using var factory = CreateFactory(new Dictionary<string, string?>());
        using var client = factory.CreateClient();
        string key = await CreateKeyAsync(factory, tier);

        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Delete, "/api/models/prod-model", ApiKeyHeader(key)));
        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Post, AdminEndpoint, ApiKeyHeader(key)));
    }

    [Fact(Timeout = 120000)]
    public async Task KeyWithExplicitAdminScope_PassesModelManagementAuthorization()
    {
        using var factory = CreateFactory(new Dictionary<string, string?>());
        using var client = factory.CreateClient();
        string adminKey = await CreateKeyAsync(factory, SubscriptionTier.Enterprise, ApiKeyScopes.All);

        // Authorization passes; the model is not loaded, so the controller answers 404.
        Assert.Equal(HttpStatusCode.NotFound, await SendAsync(client, HttpMethod.Delete, "/api/models/no-such-model", ApiKeyHeader(adminKey)));
        Assert.Equal(HttpStatusCode.NotFound, await SendAsync(client, HttpMethod.Post, AdminEndpoint, ApiKeyHeader(adminKey)));
    }

    [Fact(Timeout = 120000)]
    public async Task ApiKeyScopes_AreEnforced()
    {
        using var factory = CreateFactory(new Dictionary<string, string?>());
        using var client = factory.CreateClient();
        string federatedOnly = await CreateKeyAsync(factory, SubscriptionTier.Pro, ApiKeyScopes.Federated);
        string inferenceOnly = await CreateKeyAsync(factory, SubscriptionTier.Pro, ApiKeyScopes.Inference);
        string proDefault = await CreateKeyAsync(factory, SubscriptionTier.Pro);

        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Get, "/api/models", ApiKeyHeader(federatedOnly)));
        Assert.Equal(HttpStatusCode.OK, await SendAsync(client, HttpMethod.Get, "/api/models", ApiKeyHeader(inferenceOnly)));

        // The Pro tier allows artifact downloads, so only the missing scope refuses the inference-only key.
        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Get, "/api/models/no-such-model/artifact", ApiKeyHeader(inferenceOnly)));
        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Get, "/api/federated/runs/no-such-run", ApiKeyHeader(inferenceOnly)));
        AssertAuthorized(await SendAsync(client, HttpMethod.Get, "/api/models/no-such-model/artifact", ApiKeyHeader(proDefault)));
    }

    [Fact(Timeout = 120000)]
    public async Task StaticKeys_GetAdminOnlyFromExplicitScopes()
    {
        var (enterpriseKey, enterprise) = StaticApiKeys.Generate(ServingTier.Enterprise, FastIterations);
        var (adminKey, admin) = StaticApiKeys.Generate(ServingTier.Enterprise, FastIterations);
        admin.Scopes = ApiKeyScopes.All;
        using var factory = CreateFactory(StaticKeySettings(enterprise, admin));
        using var client = factory.CreateClient();

        Assert.Equal(HttpStatusCode.OK, await SendAsync(client, HttpMethod.Get, "/api/models", ApiKeyHeader(enterpriseKey)));
        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Delete, "/api/models/prod-model", ApiKeyHeader(enterpriseKey)));
        Assert.Equal(HttpStatusCode.NotFound, await SendAsync(client, HttpMethod.Delete, "/api/models/no-such-model", ApiKeyHeader(adminKey)));
    }

    [Fact]
    public void StaticKey_WithNoScopes_IsRejectedAtStartup()
    {
        var entry = StaticApiKeys.Generate(ServingTier.Free, FastIterations).Entry;
        entry.Scopes = ApiKeyScopes.None;

        var error = Assert.Throws<InvalidOperationException>(() => entry.Validate("ServingSecurity:ApiKeys:StaticApiKeys:0", requireHmacId: false));
        Assert.Contains("Scopes", error.Message, StringComparison.Ordinal);
    }

    [Fact(Timeout = 120000)]
    public async Task JwtCallers_GetTheScopesOfTheirTier()
    {
        using var factory = CreateFactory(JwtSettings());
        using var client = factory.CreateClient();

        var free = Bearer(CreateToken(new Claim("tier", "Free")));
        Assert.Equal(HttpStatusCode.OK, await SendAsync(client, HttpMethod.Get, "/api/models", free));
        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Delete, "/api/models/prod-model", free));
        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Post, "/api/models", free,
            "{\"name\":\"prod-model\",\"path\":\"other.model\"}"));

        var enterprise = Bearer(CreateToken(new Claim("tier", "Enterprise")));
        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Delete, "/api/models/prod-model", enterprise));
        AssertAuthorized(await SendAsync(client, HttpMethod.Get, "/api/models/no-such-model/artifact", enterprise));

        var admin = Bearer(CreateToken(new Claim("role", "admin")));
        Assert.Equal(HttpStatusCode.NotFound, await SendAsync(client, HttpMethod.Delete, "/api/models/no-such-model", admin));
    }

    [Fact(Timeout = 120000)]
    public async Task JwtScopeClaim_LimitsTheTokenOnlyWhenItNamesOurScopes()
    {
        using var factory = CreateFactory(JwtSettings());
        using var client = factory.CreateClient();

        var federatedOnly = Bearer(CreateToken(new Claim("tier", "Enterprise"), new Claim("scope", "openid Federated")));
        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Get, "/api/models", federatedOnly));

        var foreignScopes = Bearer(CreateToken(new Claim("tier", "Free"), new Claim("scope", "openid profile")));
        Assert.Equal(HttpStatusCode.OK, await SendAsync(client, HttpMethod.Get, "/api/models", foreignScopes));

        // A token cannot name its way to Admin.
        var claimsAdmin = Bearer(CreateToken(new Claim("tier", "Free"), new Claim("scope", "Admin Inference")));
        Assert.Equal(HttpStatusCode.Forbidden, await SendAsync(client, HttpMethod.Delete, "/api/models/prod-model", claimsAdmin));
    }

    [Fact(Timeout = 120000)]
    public async Task FederatedClientIds_AreBoundToTheCallerThatJoined()
    {
        using var factory = CreateFactory(new Dictionary<string, string?>());
        var coordinator = factory.Services.GetRequiredService<IFederatedCoordinatorService>();
        var accessor = factory.Services.GetRequiredService<IHttpContextAccessor>();
        var store = factory.Services.GetRequiredService<IFederatedRunStore>();

        var creator = ApiKeyCaller("creator", SubscriptionTier.Enterprise);
        var alice = ApiKeyCaller("alice", SubscriptionTier.Enterprise);
        var mallory = ApiKeyCaller("mallory", SubscriptionTier.Free);
        var admin = ApiKeyCaller("operator", SubscriptionTier.Enterprise, ApiKeyScopes.Admin);

        var runId = Guid.NewGuid().ToString("N");
        store.Create(new FederatedRunState(
            runId,
            modelName: "fed-auth",
            modelArtifactPath: "unused",
            runArtifactPath: "unused",
            numericType: NumericType.Double,
            options: new FederatedLearningOptions(),
            minClientUpdatesPerRound: 1,
            parameterCount: 2,
            globalParameters: new[] { 1.0, 2.0 })
        {
            CreatorId = ServingCallerClaims.GetCallerId(creator)
        });

        accessor.HttpContext = new DefaultHttpContext { User = alice };
        var joined = await coordinator.JoinRunAsync(runId, new JoinFederatedRunRequest { Attestation = DevelopmentEvidence() });
        int aliceId = joined.ClientId;
        Assert.Equal(new[] { 1.0, 2.0 }, coordinator.GetParameters(runId, aliceId).Parameters);
        Assert.NotNull(coordinator.GetStatus(runId));

        // Another caller cannot read alice's parameters, overwrite her update, read the run or aggregate it.
        accessor.HttpContext = new DefaultHttpContext { User = mallory };
        Assert.Throws<UnauthorizedAccessException>(() => coordinator.GetParameters(runId, aliceId));
        Assert.Throws<UnauthorizedAccessException>(() => coordinator.SubmitUpdate(runId, Update(aliceId)));
        Assert.Throws<UnauthorizedAccessException>(() => coordinator.GetStatus(runId));
        Assert.Throws<UnauthorizedAccessException>(() => coordinator.AggregateRound(runId));

        // A participant is not the creator either.
        accessor.HttpContext = new DefaultHttpContext { User = alice };
        Assert.Throws<UnauthorizedAccessException>(() => coordinator.AggregateRound(runId));

        // The creator and an administrator pass authorization; there are no updates yet, so aggregation refuses.
        accessor.HttpContext = new DefaultHttpContext { User = creator };
        Assert.Throws<InvalidOperationException>(() => coordinator.AggregateRound(runId));
        accessor.HttpContext = new DefaultHttpContext { User = admin };
        Assert.Throws<InvalidOperationException>(() => coordinator.AggregateRound(runId));
        Assert.Equal(new[] { 1.0, 2.0 }, coordinator.GetParameters(runId, aliceId).Parameters);

        // A tier that may not download the model cannot create a run (participants receive the weights).
        accessor.HttpContext = new DefaultHttpContext { User = mallory };
        Assert.Throws<UnauthorizedAccessException>(() => coordinator.CreateRun(new CreateFederatedRunRequest { ModelName = "fed-auth" }));

        // A tier that may download passes authorization; the model is not loaded, so creation reports it missing.
        accessor.HttpContext = new DefaultHttpContext { User = alice };
        Assert.Throws<FileNotFoundException>(() => coordinator.CreateRun(new CreateFederatedRunRequest { ModelName = "no-such-model" }));

        // Callers without an identity cannot create runs.
        accessor.HttpContext = new DefaultHttpContext();
        Assert.Throws<UnauthorizedAccessException>(() => coordinator.CreateRun(new CreateFederatedRunRequest { ModelName = "fed-auth" }));
        accessor.HttpContext = null;
    }

    // The request got past authorization; what the action then answers for a missing model is not under test.
    private static void AssertAuthorized(HttpStatusCode status)
    {
        Assert.NotEqual(HttpStatusCode.Unauthorized, status);
        Assert.NotEqual(HttpStatusCode.Forbidden, status);
    }

    private static SubmitFederatedUpdateRequest Update(int clientId) => new()
    {
        ClientId = clientId,
        RoundNumber = 0,
        ClientWeight = 1.0,
        Parameters = new[] { 9.0, 9.0 }
    };

    private static AttestationEvidence DevelopmentEvidence() => new()
    {
        Platform = "Windows",
        TeeType = "Development",
        Nonce = Guid.NewGuid().ToString("N"),
        AttestationToken = "dev"
    };

    private static ClaimsPrincipal ApiKeyCaller(string keyId, SubscriptionTier tier, ApiKeyScopes? scopes = null)
    {
        var claims = new List<Claim>
        {
            new(ApiKeyClaimTypes.KeyId, keyId),
            new(ApiKeyClaimTypes.Tier, tier.ToString()),
            new(ClaimTypes.NameIdentifier, keyId)
        };
        var granted = scopes ?? ApiKeyService.DefaultScopesForTier(tier);
        foreach (ApiKeyScopes value in Enum.GetValues(typeof(ApiKeyScopes)))
        {
            if (value != ApiKeyScopes.None && value != ApiKeyScopes.All && granted.HasFlag(value))
            {
                claims.Add(new Claim(ApiKeyClaimTypes.Scope, value.ToString()));
            }
        }

        return new ClaimsPrincipal(new ClaimsIdentity(claims, ApiKeyAuthenticationDefaults.Scheme));
    }

    private static async Task<string> CreateKeyAsync(WebApplicationFactory<Program> factory, SubscriptionTier tier, ApiKeyScopes? scopes = null)
    {
        using var scope = factory.Services.CreateScope();
        var apiKeys = scope.ServiceProvider.GetRequiredService<IApiKeyService>();
        var created = await apiKeys.CreateAsync(new ApiKeyCreateRequest
        {
            Name = $"authz-{tier}-{Guid.NewGuid():N}",
            Tier = tier,
            Scopes = scopes
        });
        return created.ApiKey;
    }

    private static WebApplicationFactory<Program> CreateFactory(IReadOnlyDictionary<string, string?> settings) =>
        new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
        {
            builder.UseSetting("ServingSecurity:ApiKeys:Pbkdf2Iterations", FastIterations.ToString(System.Globalization.CultureInfo.InvariantCulture));
            foreach (var setting in settings)
            {
                builder.UseSetting(setting.Key, setting.Value);
            }
        });

    private static Dictionary<string, string?> StaticKeySettings(params StaticApiKeyOptions[] entries)
    {
        var settings = new Dictionary<string, string?>();
        for (int i = 0; i < entries.Length; i++)
        {
            string path = $"ServingSecurity:ApiKeys:StaticApiKeys:{i}:";
            settings[path + nameof(StaticApiKeyOptions.Prefix)] = entries[i].Prefix;
            settings[path + nameof(StaticApiKeyOptions.Pbkdf2SaltBase64)] = entries[i].Pbkdf2SaltBase64;
            settings[path + nameof(StaticApiKeyOptions.Pbkdf2HashBase64)] = entries[i].Pbkdf2HashBase64;
            settings[path + nameof(StaticApiKeyOptions.Pbkdf2Iterations)] = entries[i].Pbkdf2Iterations.ToString(System.Globalization.CultureInfo.InvariantCulture);
            settings[path + nameof(StaticApiKeyOptions.Tier)] = entries[i].Tier.ToString();
            if (entries[i].Scopes is ApiKeyScopes scopes)
            {
                settings[path + nameof(StaticApiKeyOptions.Scopes)] = scopes.ToString();
            }
        }

        return settings;
    }

    private static Dictionary<string, string?> JwtSettings() => new()
    {
        ["ServingSecurity:JwtAuthentication:Enabled"] = "true",
        ["ServingSecurity:JwtAuthentication:Issuer"] = Issuer,
        ["ServingSecurity:JwtAuthentication:Audience"] = Audience,
        ["ServingSecurity:JwtAuthentication:SigningKey"] = SigningKey
    };

    private static string CreateToken(params Claim[] claims)
    {
        var allClaims = new List<Claim> { new("sub", "serving-test-user") };
        allClaims.AddRange(claims);
        return new JsonWebTokenHandler().CreateToken(new SecurityTokenDescriptor
        {
            Issuer = Issuer,
            Audience = Audience,
            Subject = new ClaimsIdentity(allClaims),
            Expires = DateTime.UtcNow.AddMinutes(5),
            SigningCredentials = new SigningCredentials(
                new SymmetricSecurityKey(Convert.FromBase64String(SigningKey)), SecurityAlgorithms.HmacSha256)
        });
    }

    private static (string Name, string Value) ApiKeyHeader(string apiKey) => (ServingApiKeyOptions.DefaultHeaderName, apiKey);

    private static (string Name, string Value) Bearer(string token) => ("Authorization", "Bearer " + token);

    private static async Task<HttpStatusCode> SendAsync(HttpClient client, HttpMethod method, string path, (string Name, string Value) header, string? json = null)
    {
        using var request = new HttpRequestMessage(method, path);
        request.Headers.TryAddWithoutValidation(header.Name, header.Value);
        if (json is not null)
        {
            request.Content = new StringContent(json, Encoding.UTF8, "application/json");
        }

        using var response = await client.SendAsync(request);
        return response.StatusCode;
    }
}
