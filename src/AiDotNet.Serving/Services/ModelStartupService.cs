using System.Security.Cryptography;
using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Models;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using AiDotNet.Validation;

namespace AiDotNet.Serving.Services;

/// <summary>
/// Hosted service that loads models at application startup based on configuration.
/// </summary>
/// <remarks>
/// <para>
/// This service runs during application startup and loads models specified in the
/// ServingOptions.StartupModels configuration. Models are loaded as AiModelResult
/// instances to maintain the facade pattern and include all configured optimizations.
/// </para>
/// <para><b>For Beginners:</b> This service automatically loads models when your server starts.
///
/// Configure startup models in appsettings.json:
/// <code>
/// {
///   "ServingOptions": {
///     "StartupModels": [
///       { "Name": "my-model", "Path": "models/my-model.aidotnet", "NumericType": "double" }
///     ]
///   }
/// }
/// </code>
///
/// Benefits:
/// - Models are ready immediately when the server starts
/// - No cold start latency for first prediction
/// - Validates models exist and load correctly at startup
/// </para>
/// </remarks>
public class ModelStartupService : IHostedService
{
    private readonly IModelRepository _modelRepository;
    private readonly ILogger<ModelStartupService> _logger;
    private readonly ServingOptions _options;
    private readonly ITokenizerRegistry? _tokenizerRegistry;
    private readonly IChatTemplateRegistry? _chatTemplates;

    /// <summary>
    /// Initializes a new instance of the ModelStartupService.
    /// </summary>
    /// <param name="modelRepository">The model repository to register loaded models.</param>
    /// <param name="logger">Logger for diagnostics.</param>
    /// <param name="options">Serving options containing startup model configuration.</param>
    /// <param name="tokenizerRegistry">Optional tokenizer registry for registering startup model tokenizers.</param>
    /// <param name="chatTemplates">Shared chat template registry used by both chat APIs.</param>
    public ModelStartupService(
        IModelRepository modelRepository,
        ILogger<ModelStartupService> logger,
        IOptions<ServingOptions> options,
        ITokenizerRegistry? tokenizerRegistry = null,
        IChatTemplateRegistry? chatTemplates = null)
    {
        Guard.NotNull(modelRepository);
        _modelRepository = modelRepository;
        Guard.NotNull(logger);
        _logger = logger;
        Guard.NotNull(options);
        Guard.NotNull(options.Value);
        _options = options.Value;
        _tokenizerRegistry = tokenizerRegistry;
        _chatTemplates = chatTemplates;
    }

    /// <summary>
    /// Starts the service and loads configured startup models.
    /// </summary>
    /// <param name="cancellationToken">Cancellation token.</param>
    public async Task StartAsync(CancellationToken cancellationToken)
    {
        LogCpuInferenceThreadRecommendation();

        if (_options.StartupModels == null || _options.StartupModels.Count == 0)
        {
            _logger.LogInformation("No startup models configured");
            return;
        }

        // Reject unsupported configuration before loading any weights. Individual file
        // failures below are recoverable, but these errors require operator action.
        foreach (var model in _options.StartupModels)
        {
            if (LoadModelRequest.ValidateGenerationCache(model.EnableTextGeneration,
                model.EnablePagedKvCache, model.PagedKvCacheBlockSize) is { } cacheError)
                throw new InvalidOperationException($"Model '{model.Name}': {cacheError}");
            if (ResolveChatTemplate(model) is not null && _chatTemplates is null)
                throw new InvalidOperationException($"Model '{model.Name}' requires an IChatTemplateRegistry for ChatTemplate.");
        }

        _logger.LogInformation("Loading {Count} startup model(s)...", _options.StartupModels.Count);

        var loadedCount = 0;
        var failedCount = 0;

        foreach (var modelConfig in _options.StartupModels)
        {
            if (cancellationToken.IsCancellationRequested)
            {
                _logger.LogWarning("Model loading cancelled");
                break;
            }

            try
            {
                await LoadModelAsync(modelConfig);
                loadedCount++;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to load startup model '{Name}' from '{Path}'",
                    modelConfig.Name, modelConfig.Path);
                failedCount++;
            }
        }

        _logger.LogInformation("Startup model loading complete: {Loaded} loaded, {Failed} failed",
            loadedCount, failedCount);

        if (failedCount > 0)
        {
            _logger.LogWarning("{Failed} startup model(s) failed to load. Check configuration and file paths.",
                failedCount);
        }
    }

    /// <summary>
    /// Logs, once, how many threads the CPU kernels fan out to and where that count came from. AiDotNet.Tensors has no
    /// native BLAS (its #368), so OMP_NUM_THREADS and OPENBLAS_NUM_THREADS do nothing. Its kernels use
    /// <c>CpuParallelSettings.MaxDegreeOfParallelism</c>, which defaults to <c>AIDOTNET_CPU_THREADS</c>, else the physical
    /// core count. That default already leaves SMT siblings idle, which is what latency-sensitive serving wants.
    /// </summary>
    private void LogCpuInferenceThreadRecommendation()
    {
        string? requested = Environment.GetEnvironmentVariable("AIDOTNET_CPU_THREADS");
        // CpuParallelSettings honours the variable only when it is a positive integer; anything else falls back to the
        // physical core count, so the label follows the same rule.
        bool honoured = int.TryParse(requested, System.Globalization.NumberStyles.Integer,
            System.Globalization.CultureInfo.InvariantCulture, out int requestedThreads) && requestedThreads > 0;
        int effective = AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism;
        _logger.LogInformation(
            "CPU inference: kernels use {Threads} thread(s) on a {Cores}-logical-core host ({Source}). Set AIDOTNET_CPU_THREADS " +
            "before launch to change it.",
            effective, Environment.ProcessorCount,
            honoured ? "AIDOTNET_CPU_THREADS" : "physical core count");
    }

    /// <summary>
    /// Stops the service. No cleanup needed for loaded models.
    /// </summary>
    /// <param name="cancellationToken">Cancellation token.</param>
    public Task StopAsync(CancellationToken cancellationToken)
    {
        _logger.LogInformation("ModelStartupService stopping");
        return Task.CompletedTask;
    }

    /// <summary>
    /// Loads a single model from configuration.
    /// </summary>
    private async Task LoadModelAsync(StartupModel modelConfig)
    {
        if (string.IsNullOrWhiteSpace(modelConfig.Name))
        {
            throw new ArgumentException("Model name is required");
        }

        if (string.IsNullOrWhiteSpace(modelConfig.Path))
        {
            throw new ArgumentException($"Model path is required for '{modelConfig.Name}'");
        }

        // Resolve path relative to model directory if not absolute
        var modelPath = modelConfig.Path;
        if (!Path.IsPathRooted(modelPath))
        {
            modelPath = Path.Combine(_options.ModelDirectory, modelPath);
        }

        // Validate path is within model directory to prevent traversal attacks
        var modelsRoot = Path.GetFullPath(_options.ModelDirectory);
        if (!modelsRoot.EndsWith(Path.DirectorySeparatorChar.ToString()) &&
            !modelsRoot.EndsWith(Path.AltDirectorySeparatorChar.ToString()))
        {
            modelsRoot += Path.DirectorySeparatorChar;
        }

        var canonicalPath = Path.GetFullPath(modelPath);
        if (!canonicalPath.StartsWith(modelsRoot, StringComparison.OrdinalIgnoreCase))
        {
            throw new UnauthorizedAccessException(
                $"Model path '{modelConfig.Path}' resolves outside the allowed model directory");
        }
        modelPath = canonicalPath;

        // Validate model file exists
        if (!File.Exists(modelPath))
        {
            throw new FileNotFoundException($"Model file not found: {modelPath}");
        }

        if (!string.IsNullOrWhiteSpace(modelConfig.Sha256))
        {
            var expected = NormalizeHex(modelConfig.Sha256);
            var actual = NormalizeHex(ComputeFileSha256Hex(modelPath));
            if (!string.Equals(expected, actual, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException(
                    $"Model '{modelConfig.Name}' failed SHA-256 verification. Expected={expected}, Actual={actual}.");
            }
        }

        _logger.LogInformation("Loading model '{Name}' from '{Path}' (type: {Type})",
            modelConfig.Name, modelPath, modelConfig.NumericType);

        // Load model based on numeric type
        // Using Task.Run to avoid blocking the startup thread for file I/O
        await Task.Run(() =>
        {
            switch (modelConfig.NumericType)
            {
                case NumericType.Float:
                    LoadModelTyped<float>(modelConfig, modelPath);
                    break;
                case NumericType.Decimal:
                    LoadModelTyped<decimal>(modelConfig, modelPath);
                    break;
                case NumericType.Double:
                default:
                    LoadModelTyped<double>(modelConfig, modelPath);
                    break;
            }
        });

        _logger.LogInformation("Successfully loaded model '{Name}'", modelConfig.Name);
    }

    /// <summary>
    /// Routes a startup model to the generation loader (token-to-logits LMs) or the ordinary
    /// prediction loader (regression/classification) based on its configuration.
    /// </summary>
    private void LoadModelTyped<T>(StartupModel modelConfig, string path)
    {
        if (modelConfig.EnableTextGeneration)
        {
            LoadGenerativeModel<T>(modelConfig, path);
            return;
        }

        PredictionModelFile.Register<T>(_modelRepository, modelConfig.Name, path, _logger);
        TryRegisterStartupTokenizer(modelConfig);
    }

    /// <summary>
    /// Loads a tensor-to-tensor (token-to-logits) language model and registers it for serving with
    /// the KV-cached incremental generation path enabled (paged KV cache, per-request session
    /// isolation, and prompt-prefix sharing).
    /// </summary>
    private void LoadGenerativeModel<T>(StartupModel modelConfig, string path)
    {
        using var _ = Helpers.ModelPersistenceGuard.InternalOperation();

        // Thread the operator's startup paged-KV settings into the InferenceOptimizationConfig that the
        // unified continuous-batching engine consumes. Block size flows straight through; the incremental
        // KV-cached build additionally forces the settings it strictly requires (see
        // ServableModelWrapper.BuildIncrementalModel).
        var servingConfig = new AiDotNet.Configuration.InferenceOptimizationConfig
        {
            EnablePagedKVCache = modelConfig.EnablePagedKvCache,
            PagedKVCacheBlockSize = modelConfig.PagedKvCacheBlockSize,
        };

        var servableModel = ServableModelWrapper<T>.LoadServable(
            path,
            modelConfig.Name,
            enableBatching: true,
            enableSpeculativeDecoding: false,
            licenseKey: null,
            decryptionToken: null,
            enableTextGeneration: true,
            quantizeKvCacheWeights: modelConfig.QuantizeKvCacheWeights,
            servingInferenceConfig: servingConfig);

        var success = _modelRepository.LoadModel(modelConfig.Name, servableModel, path);
        if (!success)
        {
            throw new InvalidOperationException($"A model with name '{modelConfig.Name}' already exists");
        }

        TryRegisterStartupTokenizer(modelConfig);

        _logger.LogDebug(
            "Generative model '{Name}' registered (incremental generation: {Incremental}, quantized KV: {Quantized}, paged KV: {Paged}, block size: {BlockSize})",
            modelConfig.Name, servableModel.SupportsIncrementalGeneration, modelConfig.QuantizeKvCacheWeights,
            modelConfig.EnablePagedKvCache, modelConfig.PagedKvCacheBlockSize);
    }

    private static IServingChatTemplate? ResolveChatTemplate(StartupModel model)
        => model.ChatTemplate?.Trim().ToLowerInvariant() switch
        {
            null => null,
            "chatml" => ChatMlChatTemplate.Instance,
            "llama3" => Llama3ChatTemplate.Instance,
            "legacy" => LegacyChatTemplate.Instance,
            _ => throw new InvalidOperationException(
                $"Invalid ChatTemplate for model '{model.Name}'. Use chatml, llama3 or legacy.")
        };

    internal static string? ResolveTokenizerSource(string modelDirectory, string source)
    {
        string root = Path.GetFullPath(modelDirectory);
        string local = Path.GetFullPath(source, root);
        string relative = Path.GetRelativePath(root, local);
        if (Path.IsPathRooted(relative) || relative == ".." ||
            relative.StartsWith(".." + Path.DirectorySeparatorChar, StringComparison.Ordinal))
            return null;
        if (Directory.Exists(local) || File.Exists(local)) return local;

        // AutoTokenizer interprets non-directories as Hub IDs. Never pass an absolute
        // missing path, a traversal, or a relative name that resolves locally from cwd.
        if (Path.Exists(source) || source.Length > 96 || source.Contains("..", StringComparison.Ordinal)
            || source.Contains("--", StringComparison.Ordinal) || source.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
            || source.EndsWith(".model", StringComparison.OrdinalIgnoreCase))
            return null;
        string[] parts = source.Split('/');
        return parts.Length <= 2 && parts.All(part => part.Length > 0
            && part[0] is not ('.' or '-') && part[^1] is not ('.' or '-')
            && part.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.'))
            ? source : null;
    }

    internal void TryRegisterStartupTokenizer(StartupModel modelConfig)
    {
        TryLoadStartupTokenizer(modelConfig);
        // Explicit configuration wins over templates inferred by TokenizerRegistry.
        if (ResolveChatTemplate(modelConfig) is { } template)
            _chatTemplates!.Register(modelConfig.Name, template);
    }

    private void TryLoadStartupTokenizer(StartupModel modelConfig)
    {
        if (_tokenizerRegistry is null || string.IsNullOrWhiteSpace(modelConfig.TokenizerPath))
        {
            return;
        }

        try
        {
            var resolved = ResolveTokenizerSource(_options.ModelDirectory, modelConfig.TokenizerPath);
            if (resolved is null)
            {
                _logger.LogWarning(
                    "Invalid or unavailable tokenizer source '{TokenizerPath}' for model '{Name}', skipping tokenizer registration.",
                    modelConfig.TokenizerPath, modelConfig.Name);
                return;
            }

            _tokenizerRegistry.LoadAndRegister(modelConfig.Name, resolved);
            _logger.LogInformation(
                "Registered startup tokenizer for model '{Name}' from '{TokenizerPath}'",
                modelConfig.Name, resolved);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(
                ex,
                "Failed to load startup tokenizer for model '{Name}' from '{TokenizerPath}'; model remains usable via token-ID endpoints.",
                modelConfig.Name, modelConfig.TokenizerPath);
        }
    }

    private static string ComputeFileSha256Hex(string path)
    {
        using var stream = File.OpenRead(path);
        using var sha256 = SHA256.Create();
        var hash = sha256.ComputeHash(stream);
        return Convert.ToHexString(hash);
    }

    private static string NormalizeHex(string value)
        => (value ?? string.Empty).Replace(" ", string.Empty).Trim();
}
