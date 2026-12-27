using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Controllers;
using AiDotNet.Serving.Persistence;
using AiDotNet.Serving.ProgramSynthesis;
using AiDotNet.Serving.Sandboxing.Docker;
using AiDotNet.Serving.Sandboxing.Execution;
using AiDotNet.Serving.Sandboxing.Sql;
using AiDotNet.Serving.Security;
using AiDotNet.Serving.Security.ApiKeys;
using AiDotNet.Serving.Security.Attestation;
using AiDotNet.Serving.Security.Licensing;
using AiDotNet.Serving.Security.Secrets;
using AiDotNet.Serving.Services;
using AiDotNet.Serving.Services.Federated;
using Microsoft.AspNetCore.Authentication.JwtBearer;
using Microsoft.AspNetCore.DataProtection;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.IdentityModel.Tokens;
using Newtonsoft.Json.Converters;
using Newtonsoft.Json.Serialization;
using Pomelo.EntityFrameworkCore.MySql.Infrastructure;

namespace AiDotNet.Serving;

/// <summary>
/// Composable ASP.NET Core hosting extensions for <c>AiDotNet.Serving</c>.
/// </summary>
/// <remarks>
/// <para>
/// External hosts can compose the full <c>AiDotNet.Serving</c> API surface (OpenAI-compatible
/// <c>/v1/*</c>, Anthropic-compatible <c>/v1/messages</c>, native inference, model management,
/// authentication, rate limiting, and health endpoints) alongside their own custom models,
/// tokenizers, and services by calling <see cref="AddAiDotNetServing"/> on a
/// <see cref="WebApplicationBuilder"/> and <see cref="MapAiDotNetServing"/> on the built
/// <see cref="WebApplication"/>.
/// </para>
/// </remarks>
public static class AiDotNetServingExtensions
{
    /// <summary>
    /// Registers all <c>AiDotNet.Serving</c> options, security policies, persistence, controllers,
    /// and inference services on <paramref name="builder"/>.
    /// </summary>
    /// <param name="builder">The ASP.NET Core web application builder.</param>
    /// <param name="secretProviders">
    /// Optional custom secret providers for <c>secret://&lt;Scheme&gt;/&lt;name&gt;</c> configuration
    /// values (<c>env</c> and <c>file</c> providers are built in).
    /// </param>
    /// <returns>The same <paramref name="builder"/> for fluent chaining.</returns>
    public static WebApplicationBuilder AddAiDotNetServing(
        this WebApplicationBuilder builder,
        IReadOnlyList<ISecretProvider>? secretProviders = null)
    {
        if (builder is null)
        {
            throw new ArgumentNullException(nameof(builder));
        }

        var providers = secretProviders ?? Array.Empty<ISecretProvider>();

        // Secret references (secret://env/NAME, secret://file/name) are resolved before any setting is read, and
        // the resolved values are layered over the configuration, so every consumer sees the secret itself.
        var secretsOptions = new ServingSecretsOptions();
        builder.Configuration.GetSection($"{ServingSecurityOptions.SectionName}:Secrets").Bind(secretsOptions);
        var resolvedSecrets = new ServingSecretResolver(secretsOptions, providers)
            .Resolve(builder.Configuration);
        if (resolvedSecrets.Count > 0)
        {
            builder.Configuration.AddInMemoryCollection(resolvedSecrets);
        }

        // The program-synthesis endpoints validate code and build syntax trees with TreeSitter, which left the core
        // package for the opt-in AiDotNet.CodeAnalysis.TreeSitter package (#2393). Register it as an application would.
        AiDotNet.ProgramSynthesis.Engines.CodeSyntaxProviders.Provider ??=
            new AiDotNet.ProgramSynthesis.Tokenization.TreeSitterCodeSyntaxProvider();

        // Configure options
        builder.Services.Configure<ServingOptions>(
            builder.Configuration.GetSection("ServingOptions"));
        // A value the request batcher would reject stops the host at startup, naming the setting; the batcher itself is
        // only built on the first inference request.
        builder.Services.AddSingleton<Microsoft.Extensions.Options.IValidateOptions<ServingOptions>, ServingOptionsValidator>();
        builder.Services.AddOptions<ServingOptions>().ValidateOnStart();
        builder.Services.Configure<TierEnforcementOptions>(
            builder.Configuration.GetSection("TierEnforcementOptions"));
        builder.Services.Configure<ServingPersistenceOptions>(
            builder.Configuration.GetSection("ServingPersistenceOptions"));
        builder.Services.Configure<AttestationOptions>(
            builder.Configuration.GetSection("AttestationOptions"));
        builder.Services.Configure<ServingSandboxOptions>(
            builder.Configuration.GetSection("ServingSandbox"));
        builder.Services.Configure<ServingSqlSandboxOptions>(
            builder.Configuration.GetSection("ServingSqlSandbox"));
        builder.Services.Configure<ServingProgramSynthesisOptions>(
            builder.Configuration.GetSection("ServingProgramSynthesis"));
        builder.Services.Configure<StripeOptions>(
            builder.Configuration.GetSection("Stripe"));
        builder.Services.Configure<ServingSecurityOptions>(
            builder.Configuration.GetSection(ServingSecurityOptions.SectionName));

        // Security settings shape the authentication registration below, so they are read and validated now: an
        // invalid value stops the host here, naming the setting, instead of failing a request later.
        var securityOptions = new ServingSecurityOptions();
        builder.Configuration.GetSection(ServingSecurityOptions.SectionName).Bind(securityOptions);
        securityOptions.Validate();
        builder.Services.AddServingRateLimiting(securityOptions.RateLimiting);
        // Get serving options early so reverse-tunnel forwarded headers and Kestrel port are configured cleanly.
        var servingOptions = new ServingOptions();
        builder.Configuration.GetSection("ServingOptions").Bind(servingOptions);
        var reverseTunnel = servingOptions.ReverseTunnel ?? new ServingReverseTunnelOptions();
        bool enableTunnelForwardedHeaders = reverseTunnel.Enabled && reverseTunnel.TrustForwardedHeaders;

        var forwardedHeaders = securityOptions.ForwardedHeaders;
        bool useForwardedHeaders = forwardedHeaders.Enabled || enableTunnelForwardedHeaders;
        if (useForwardedHeaders)
        {
            builder.Services.Configure<Microsoft.AspNetCore.Builder.ForwardedHeadersOptions>(options =>
            {
                options.ForwardedHeaders = enableTunnelForwardedHeaders
                    ? Microsoft.AspNetCore.HttpOverrides.ForwardedHeaders.XForwardedFor
                      | Microsoft.AspNetCore.HttpOverrides.ForwardedHeaders.XForwardedProto
                      | Microsoft.AspNetCore.HttpOverrides.ForwardedHeaders.XForwardedHost
                    : Microsoft.AspNetCore.HttpOverrides.ForwardedHeaders.XForwardedFor;
                options.ForwardLimit = forwardedHeaders.Enabled ? forwardedHeaders.ForwardLimit : 1;
                // Drop the framework's implicit defaults and add only explicitly trusted peers.
                options.KnownProxies.Clear();
                options.KnownIPNetworks.Clear();
                if (forwardedHeaders.Enabled)
                {
                    foreach (var proxy in forwardedHeaders.ParsedProxies())
                    {
                        options.KnownProxies.Add(proxy);
                    }

                    foreach (var network in forwardedHeaders.ParsedNetworks())
                    {
                        options.KnownIPNetworks.Add(network);
                    }
                }
                if (enableTunnelForwardedHeaders)
                {
                    options.KnownProxies.Add(System.Net.IPAddress.Loopback);
                    options.KnownProxies.Add(System.Net.IPAddress.IPv6Loopback);
                }
            });
        }

        // ServingSecurity:ApiKeys:HeaderName is the API key header setting. The legacy
        // ApiKeyAuthenticationOptions section still overrides it so existing deployments keep working.
        var legacyApiKeySection = builder.Configuration.GetSection("ApiKeyAuthenticationOptions");
        string? legacyApiKeyHeaderName = legacyApiKeySection[nameof(ApiKeyAuthenticationOptions.HeaderName)];
        string apiKeyHeaderName = string.IsNullOrWhiteSpace(legacyApiKeyHeaderName)
            ? securityOptions.ApiKeys.HeaderName
            : legacyApiKeyHeaderName;

        // Get persistence options to configure EF Core / Data Protection
        var persistenceOptions = new ServingPersistenceOptions();
        builder.Configuration.GetSection("ServingPersistenceOptions").Bind(persistenceOptions);

        // Configure Kestrel to use the specified port (or PORT env var for Azure/container hosting)
        var port = Environment.GetEnvironmentVariable("PORT") is string envPort && int.TryParse(envPort, out var parsedPort)
            ? parsedPort
            : servingOptions.Port;

        if (port < 1 || port > 65535)
        {
            throw new InvalidOperationException($"Port {port} is out of valid range (1-65535).");
        }

        builder.WebHost.ConfigureKestrel(serverOptions =>
        {
            serverOptions.ListenAnyIP(port);
        });

        builder.Services.AddDbContext<ServingDbContext>(
            options => ConfigureServingDb(options, persistenceOptions),
            contextLifetime: ServiceLifetime.Scoped,
            optionsLifetime: ServiceLifetime.Singleton);

        builder.Services.AddDataProtection()
            .SetApplicationName("AiDotNet.Serving")
            .PersistKeysToDbContext<ServingDbContext>();

        // API key authentication (tier enforcement)
        builder.Services.AddScoped<IApiKeyService, ApiKeyService>();

        // License key management. The clock is registered so the seat lease (LicenseService.ActivationLease)
        // reads one injectable time source.
        builder.Services.TryAddSingleton(TimeProvider.System);
        builder.Services.AddScoped<ILicenseService, LicenseService>();

        // Stripe payment integration
        builder.Services.AddScoped<IStripeService, StripeService>();
        var jwtOptions = securityOptions.JwtAuthentication;
        var authentication = builder.Services.AddAuthentication(ServingAuthenticationSchemes.Default)
            .AddPolicyScheme(ServingAuthenticationSchemes.Default, "API key or JWT bearer", options =>
                options.ForwardDefaultSelector = context =>
                    ServingAuthenticationSchemes.Select(context.Request, apiKeyHeaderName, jwtOptions.Enabled))
            .AddScheme<ApiKeyAuthenticationOptions, ApiKeyAuthenticationHandler>(
                ApiKeyAuthenticationDefaults.Scheme,
                options =>
                {
                    legacyApiKeySection.Bind(options);
                    options.HeaderName = apiKeyHeaderName;
                });

        if (jwtOptions.Enabled)
        {
            authentication.AddJwtBearer(JwtBearerDefaults.AuthenticationScheme, options =>
            {
                if (!string.IsNullOrWhiteSpace(jwtOptions.Authority))
                {
                    options.Authority = jwtOptions.Authority;
                }

                options.Audience = jwtOptions.Audience;
                options.RequireHttpsMetadata = jwtOptions.RequireHttpsMetadata;
                // Keep claim types as issued, so ServingSecurity:Admin:ClaimType "role" and
                // ServingSecurity:Jwt:TierClaimType "tier" match the token's own claim names.
                options.MapInboundClaims = false;

                // The current key and the previous keys still accepted during a rotation.
                var signingKeys = jwtOptions.GetAllSigningKeyBytes();
                options.TokenValidationParameters = new TokenValidationParameters
                {
                    ValidateIssuer = true,
                    ValidIssuer = string.IsNullOrWhiteSpace(jwtOptions.Issuer) ? null : jwtOptions.Issuer,
                    ValidateAudience = true,
                    ValidAudience = jwtOptions.Audience,
                    ValidateLifetime = true,
                    ValidateIssuerSigningKey = true,
                    IssuerSigningKeys = signingKeys.Count == 0
                        ? null
                        : signingKeys.Select(key => (SecurityKey)new SymmetricSecurityKey(key)).ToList()
                };
            });
        }

        var adminOptions = securityOptions.Admin;
        builder.Services.AddAuthorization(options =>
        {
            // API keys reach the admin endpoints through the Admin scope; other callers (JWT) through the
            // configured admin claim.
            options.AddPolicy(ServingAuthorizationPolicies.Admin, policy =>
                policy.RequireAuthenticatedUser().RequireAssertion(context =>
                    context.User.HasClaim(ApiKeyClaimTypes.Scope, ApiKeyScopes.Admin.ToString()) ||
                    context.User.HasClaim(adminOptions.ClaimType, adminOptions.ClaimValue)));

            // Every non-admin endpoint names the scope it needs. API keys carry scopes; JWT callers get the scopes
            // of their tier (ServingScopeAuthorizationHandler). Administrators pass every scope policy.
            options.AddPolicy(ServingAuthorizationPolicies.Inference, policy =>
                policy.RequireAuthenticatedUser().AddRequirements(new ServingScopeRequirement(ApiKeyScopes.Inference)));
            options.AddPolicy(ServingAuthorizationPolicies.Federated, policy =>
                policy.RequireAuthenticatedUser().AddRequirements(new ServingScopeRequirement(ApiKeyScopes.Federated)));
            options.AddPolicy(ServingAuthorizationPolicies.ArtifactDownload, policy =>
                policy.RequireAuthenticatedUser().AddRequirements(new ServingScopeRequirement(ApiKeyScopes.ArtifactDownload)));
            options.AddPolicy(ServingAuthorizationPolicies.ArtifactKeyRelease, policy =>
                policy.RequireAuthenticatedUser().AddRequirements(new ServingScopeRequirement(ApiKeyScopes.ArtifactKeyRelease)));

            // Default authorization is REQUIRED for every endpoint that
            // doesn't explicitly opt out with [AllowAnonymous].
            options.FallbackPolicy = new Microsoft.AspNetCore.Authorization.AuthorizationPolicyBuilder()
                .RequireAuthenticatedUser()
                .Build();
        });

        // Register core serving singletons via TryAddSingleton so external hosts can pre-register custom
        // repositories, tokenizers, or generation services before calling AddAiDotNetServing().
        builder.Services.TryAddSingleton<IModelRepository, ModelRepository>();
        AddConfiguredRequestBatcher(builder.Services);
        builder.Services.TryAddSingleton<ITextGenerationService, TextGenerationService>();
        builder.Services.TryAddSingleton<IChatTemplateRegistry, ChatTemplateRegistry>();
        builder.Services.TryAddSingleton<ITokenizerRegistry, TokenizerRegistry>();
        // Per-request generation limits enforced by OpenAiController. Bound from the "ServingLimits" config
        // section when present; otherwise the industry-standard defaults on ServingLimitsOptions apply.
        builder.Services.TryAddSingleton(sp =>
        {
            var limits = new ServingLimitsOptions();
            builder.Configuration.GetSection("ServingLimits").Bind(limits);
            return limits;
        });
        builder.Services.AddHttpContextAccessor();
        builder.Services.TryAddSingleton<ITierResolver, ClaimsTierResolver>();
        builder.Services.AddSingleton<Microsoft.AspNetCore.Authorization.IAuthorizationHandler, ServingScopeAuthorizationHandler>();
        builder.Services.TryAddSingleton<ITierPolicyProvider, DefaultTierPolicyProvider>();
        builder.Services.TryAddSingleton<IModelArtifactStore, DbModelArtifactStore>();
        builder.Services.TryAddSingleton<IModelArtifactProtector, AesGcmModelArtifactProtector>();
        builder.Services.TryAddSingleton<IModelArtifactService, ModelArtifactService>();
        builder.Services.TryAddSingleton<IAttestationVerifier, DevelopmentAttestationVerifier>();
        builder.Services.TryAddSingleton<IFederatedRunStore, InMemoryFederatedRunStore>();
        builder.Services.TryAddSingleton<IFederatedCoordinatorService, FederatedCoordinatorService>();

        // Program synthesis + sandboxing (opt-in endpoints for sandboxed execution via AiDotNet.Serving).
        builder.Services.TryAddSingleton<IServingRequestContextAccessor, ServingRequestContextAccessor>();
        builder.Services.TryAddSingleton<IServingRequestContextResolver, ServingRequestContextResolver>();
        builder.Services.TryAddSingleton<IDockerRunner, DockerRunner>();
        builder.Services.TryAddSingleton<IProgramSandboxExecutor, DockerProgramSandboxExecutor>();
        builder.Services.TryAddSingleton<ISqlSandboxExecutor, SqlSandboxExecutor>();
        builder.Services.TryAddSingleton<IServingSqlExecuteResponseRedactor, ServingSqlExecuteResponseRedactor>();
        builder.Services.TryAddSingleton<IServingProgramSynthesisConcurrencyLimiter, ServingProgramSynthesisConcurrencyLimiter>();
        builder.Services.TryAddSingleton<IServingProgramExecuteResponseRedactor, ServingProgramExecuteResponseRedactor>();
        builder.Services.TryAddSingleton<IServingProgramEvaluateIoResponseRedactor, ServingProgramEvaluateIoResponseRedactor>();
        builder.Services.TryAddSingleton<IServingProgramEvaluator, ServingProgramEvaluator>();
        builder.Services.TryAddSingleton<IServingCodeTaskRequestValidator, ServingCodeTaskRequestValidator>();
        builder.Services.TryAddSingleton<IServingCodeTaskResultRedactor, ServingCodeTaskResultRedactor>();
        builder.Services.TryAddSingleton<IServingCodeTaskExecutor, ServingCodeTaskExecutor>();

        // Apply database migrations first: hosted services start in registration order, before requests.
        builder.Services.AddHostedService<ServingDatabaseMigrationService>();

        // Register hosted service to load startup models at application start
        builder.Services.AddHostedService<ModelStartupService>();

        // Register optional managed reverse tunnel status and background host
        builder.Services.TryAddSingleton(new ServingEffectivePort(port));
        builder.Services.TryAddSingleton<ReverseTunnelStatus>();
        builder.Services.TryAddSingleton<IReverseTunnelStatus>(sp => sp.GetRequiredService<ReverseTunnelStatus>());
        builder.Services.AddHostedService(sp => new ReverseTunnelHostedService(
            sp.GetRequiredService<Microsoft.Extensions.Options.IOptions<ServingOptions>>(),
            sp.GetRequiredService<ReverseTunnelStatus>(),
            sp.GetRequiredService<ILogger<ReverseTunnelHostedService>>(),
            sp.GetService<ServingEffectivePort>()));

        // Add controllers (including the AiDotNet.Serving assembly explicitly so external hosts discover them).
        builder.Services.AddControllers()
            .AddApplicationPart(typeof(ModelsController).Assembly)
            .AddNewtonsoftJson(options =>
            {
                options.SerializerSettings.Converters.Add(new StringEnumConverter(new CamelCaseNamingStrategy(), allowIntegerValues: false));
            });
        builder.Services.AddEndpointsApiExplorer();

        builder.Services.AddSwaggerGen(options =>
        {
            options.SwaggerDoc("v1", new Microsoft.OpenApi.OpenApiInfo
            {
                Title = "AiDotNet Model Serving API",
                Version = "v1",
                Description = "Production-ready REST API for serving trained AiDotNet models with dynamic request batching",
                Contact = new Microsoft.OpenApi.OpenApiContact
                {
                    Name = "AiDotNet",
                    Url = new Uri("https://github.com/ooples/AiDotNet")
                }
            });

            // Include XML comments for API documentation
            var xmlFile = $"{typeof(ModelsController).Assembly.GetName().Name}.xml";
            var xmlPath = Path.Combine(AppContext.BaseDirectory, xmlFile);
            if (File.Exists(xmlPath))
            {
                options.IncludeXmlComments(xmlPath);
            }
        });

        string[] productionCorsOrigins = builder.Environment.IsDevelopment()
            ? Array.Empty<string>()
            : builder.Configuration.GetSection("Cors:AllowedOrigins")
                .Get<string[]>() ?? Array.Empty<string>();

        builder.Services.AddCors(options =>
        {
            if (builder.Environment.IsDevelopment())
            {
                options.AddDefaultPolicy(policy =>
                {
                    policy.AllowAnyOrigin()
                          .AllowAnyMethod()
                          .AllowAnyHeader();
                });
            }
            else
            {
                options.AddDefaultPolicy(policy =>
                {
                    if (productionCorsOrigins.Length > 0)
                    {
                        policy.WithOrigins(productionCorsOrigins)
                              .AllowAnyMethod()
                              .AllowAnyHeader();
                    }
                    // else: no CORS at all in production unless explicitly
                    // configured — fail closed (warning logged in MapAiDotNetServing).
                });
            }
        });

        builder.Services.AddSingleton(new ServingHostPipelineState(
            useForwardedHeaders,
            productionCorsOrigins,
            legacyApiKeyHeaderName,
            port));

        return builder;
    }

    /// <summary>
    /// Configures the <c>AiDotNet.Serving</c> HTTP middleware pipeline and maps all serving
    /// controllers plus the anonymous <c>/health</c> probe endpoint.
    /// </summary>
    /// <param name="app">The built web application.</param>
    /// <returns>The same <paramref name="app"/> for fluent chaining.</returns>
    public static WebApplication MapAiDotNetServing(this WebApplication app)
    {
        if (app is null)
        {
            throw new ArgumentNullException(nameof(app));
        }

        var state = app.Services.GetService<ServingHostPipelineState>();

        if (!app.Environment.IsDevelopment() && state is { ProductionCorsOrigins.Length: 0 })
        {
            app.Logger.LogWarning(
                "CORS Cors:AllowedOrigins is empty in a non-Development environment. " +
                "Cross-origin requests will be REJECTED. Configure Cors:AllowedOrigins " +
                "(e.g. [\"https://app.example.com\"]) to enable CORS from specific origins, " +
                "or accept the fail-closed default for same-origin-only deployments.");
        }

        if (state is not null && !string.IsNullOrWhiteSpace(state.LegacyApiKeyHeaderName))
        {
            app.Logger.LogWarning(
                "ApiKeyAuthenticationOptions:HeaderName is deprecated; move it to ServingSecurity:ApiKeys:HeaderName. " +
                "The legacy value {HeaderName} is in effect.", state.LegacyApiKeyHeaderName);
        }

        // Configure the HTTP request pipeline
        if (app.Environment.IsDevelopment())
        {
            app.UseSwagger();
            app.UseSwaggerUI(options =>
            {
                options.SwaggerEndpoint("/swagger/v1/swagger.json", "AiDotNet Serving API v1");
                options.RoutePrefix = string.Empty; // Serve Swagger UI at root
            });
        }

        if (state?.ForwardedHeadersEnabled == true)
        {
            // First, so the rate limiter, logging and everything after see the client address from a trusted proxy.
            app.UseForwardedHeaders();
        }

        app.UseCors();
        // Before authentication, so the optional global limit also caps the cost of failed API-key checks.
        // Endpoint policies still resolve: the host routes before this middleware runs.
        app.UseRateLimiter();
        app.UseAuthentication();
        app.UseMiddleware<ServingRequestContextMiddleware>();
        app.UseAuthorization();
        app.MapControllers();

        // Health check endpoint for warmup probes. AllowAnonymous so FallbackPolicy doesn't block probes.
        app.MapGet("/health", () => Results.Ok(new { status = "healthy" }))
            .AllowAnonymous();

        return app;
    }

    /// <summary>
    /// Registers the <see cref="IRequestBatcher"/> chosen by the configured
    /// <see cref="ServingOptions.BatchingStrategy"/>.
    /// </summary>
    internal static void AddConfiguredRequestBatcher(IServiceCollection services)
    {
        services.TryAddSingleton<IRequestBatcher>(sp =>
        {
            var servingOptions = sp.GetRequiredService<Microsoft.Extensions.Options.IOptions<ServingOptions>>();
            return servingOptions.Value.BatchingStrategy == BatchingStrategyType.Continuous
                ? ActivatorUtilities.CreateInstance<ContinuousBatchingRequestBatcher>(sp)
                : ActivatorUtilities.CreateInstance<RequestBatcher>(sp);
        });
    }

    private static void ConfigureServingDb(DbContextOptionsBuilder options, ServingPersistenceOptions persistence)
    {
        static ServerVersion CreateMySqlServerVersion(ServingPersistenceOptions persistenceOptions)
        {
            var rawVersion = persistenceOptions.MySqlServerVersion ?? string.Empty;
            if (!Version.TryParse(rawVersion, out var parsedVersion))
            {
                throw new InvalidOperationException(
                    $"Invalid ServingPersistenceOptions.MySqlServerVersion '{rawVersion}'. Expected a version like '8.0.21'.");
            }

            return new MySqlServerVersion(parsedVersion);
        }

        string connectionString = persistence.ConnectionString ?? string.Empty;
        if (string.IsNullOrWhiteSpace(connectionString) && persistence.Provider == ServingDatabaseProvider.Sqlite)
        {
            var dataDir = Path.Combine(AppContext.BaseDirectory, "data");
            Directory.CreateDirectory(dataDir);
            connectionString = $"Data Source={Path.Combine(dataDir, "aidn-serving.db")};";
        }

        switch (persistence.Provider)
        {
            case ServingDatabaseProvider.PostgreSql:
                options.UseNpgsql(connectionString);
                break;
            case ServingDatabaseProvider.SqlServer:
                options.UseSqlServer(connectionString);
                break;
            case ServingDatabaseProvider.MySql:
                options.UseMySql(connectionString, CreateMySqlServerVersion(persistence));
                break;
            default:
                options.UseSqlite(connectionString);
                break;
        }

        options.ConfigureWarnings(w =>
            w.Log(Microsoft.EntityFrameworkCore.Diagnostics.RelationalEventId.PendingModelChangesWarning));
    }

    private sealed record ServingHostPipelineState(
        bool ForwardedHeadersEnabled,
        string[] ProductionCorsOrigins,
        string? LegacyApiKeyHeaderName,
        int Port);
}
