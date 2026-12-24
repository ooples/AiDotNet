using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Security.Secrets;
using Microsoft.Extensions.Options;

namespace AiDotNet.Serving;

/// <summary>
/// Main entry point for the AiDotNet Model Serving API.
/// This application provides a production-ready REST API for serving trained AiDotNet models
/// with dynamic request batching to maximize throughput.
/// </summary>
public class Program
{
    public static void Main(string[] args) => Run(args, Array.Empty<ISecretProvider>());

    /// <summary>
    /// Runs the serving host with extra secret providers: a host that keeps its secrets in a vault references them as
    /// <c>secret://&lt;Scheme&gt;/&lt;name&gt;</c> and passes a provider for that scheme here. <c>env</c> and
    /// <c>file</c> are built in.
    /// </summary>
    /// <param name="args">The command-line arguments.</param>
    /// <param name="secretProviders">Providers for schemes other than <c>env</c> and <c>file</c>.</param>
    public static void Run(string[] args, IReadOnlyList<ISecretProvider> secretProviders)
    {
        if (secretProviders is null) throw new ArgumentNullException(nameof(secretProviders));

        var builder = WebApplication.CreateBuilder(args);
        builder.AddAiDotNetServing(secretProviders);

        var app = builder.Build();
        app.MapAiDotNetServing();

        // Log startup information
        var logger = app.Services.GetRequiredService<ILogger<Program>>();
        var servingOptions = app.Services.GetRequiredService<IOptions<ServingOptions>>().Value;
        logger.LogInformation("AiDotNet Model Serving API is starting");
        logger.LogInformation("Swagger UI available at: http://localhost:{Port}", servingOptions.Port);

        app.Run();
    }

    /// <summary>
    /// Registers the <see cref="Services.IRequestBatcher"/> chosen by the configured
    /// <see cref="ServingOptions.BatchingStrategy"/>.
    /// </summary>
    internal static void AddConfiguredRequestBatcher(IServiceCollection services)
        => AiDotNetServingExtensions.AddConfiguredRequestBatcher(services);
}
