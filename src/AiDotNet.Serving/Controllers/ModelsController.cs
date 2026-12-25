using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Models;
using AiDotNet.Serving.Security;
using AiDotNet.Serving.Security.Attestation;
using AiDotNet.Serving.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Options;
using AiDotNet.Validation;

namespace AiDotNet.Serving.Controllers;

/// <summary>
/// Controller for managing loaded models.
/// Provides endpoints to load, list, and unload models from the serving framework.
/// </summary>
[ApiController]
[Route("api/[controller]")]
[Produces("application/json")]
public class ModelsController : ControllerBase
{
    private readonly IModelRepository _modelRepository;
    private readonly ILogger<ModelsController> _logger;
    private readonly ServingOptions _servingOptions;
    private readonly ITierResolver _tierResolver;
    private readonly ITierPolicyProvider _tierPolicyProvider;
    private readonly IModelArtifactService _artifactService;
    private readonly IAttestationVerifier _attestationVerifier;
    private readonly ITokenizerRegistry _tokenizers;

    /// <summary>
    /// Initializes a new instance of the ModelsController.
    /// </summary>
    /// <param name="modelRepository">The model repository service</param>
    /// <param name="logger">Logger for diagnostics</param>
    /// <param name="servingOptions">Configuration options for the serving framework</param>
    /// <param name="tierResolver">Resolves the subscription tier for the current request</param>
    /// <param name="tierPolicyProvider">Provides tier policies for artifact/key access</param>
    /// <param name="artifactService">Artifact service for tier-aware download and key release</param>
    /// <param name="attestationVerifier">Verifies attestation evidence for key release</param>
    public ModelsController(
        IModelRepository modelRepository,
        ILogger<ModelsController> logger,
        IOptions<ServingOptions> servingOptions,
        ITierResolver tierResolver,
        ITierPolicyProvider tierPolicyProvider,
        IModelArtifactService artifactService,
        IAttestationVerifier attestationVerifier,
        ITokenizerRegistry tokenizers)
    {
        Guard.NotNull(modelRepository);
        _modelRepository = modelRepository;
        Guard.NotNull(logger);
        _logger = logger;
        Guard.NotNull(servingOptions);
        _servingOptions = servingOptions.Value;
        Guard.NotNull(tierResolver);
        _tierResolver = tierResolver;
        Guard.NotNull(tierPolicyProvider);
        _tierPolicyProvider = tierPolicyProvider;
        Guard.NotNull(artifactService);
        _artifactService = artifactService;
        Guard.NotNull(attestationVerifier);
        _attestationVerifier = attestationVerifier;
        Guard.NotNull(tokenizers);
        _tokenizers = tokenizers;
    }

    /// <summary>
    /// Loads a model from a file path.
    /// </summary>
    /// <param name="request">The model loading request containing name, path, and numeric type</param>
    /// <returns>Information about the loaded model</returns>
    /// <response code="200">Model loaded successfully</response>
    /// <response code="400">Invalid request or model file not found</response>
    /// <response code="409">A model with the same name already exists</response>
    [Authorize(Policy = ServingAuthorizationPolicies.Admin)]
    [HttpPost]
    [ProducesResponseType(typeof(LoadModelResponse), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status409Conflict)]
    public IActionResult LoadModel([FromBody] LoadModelRequest request)
    {
        try
        {
            if (request == null)
            {
                return BadRequest(new LoadModelResponse
                {
                    Success = false,
                    Error = "Request body is required"
                });
            }

            _logger.LogInformation("Attempting to load model '{ModelName}' from path '{Path}'",
                LogSanitizer.Sanitize(request.Name), LogSanitizer.Sanitize(request.Path));

            // Validate request
            if (string.IsNullOrWhiteSpace(request.Name))
            {
                return BadRequest(new LoadModelResponse
                {
                    Success = false,
                    Error = "Model name is required"
                });
            }

            if (string.IsNullOrWhiteSpace(request.Path))
            {
                return BadRequest(new LoadModelResponse
                {
                    Success = false,
                    Error = "Model path is required"
                });
            }

            if (LoadModelRequest.ValidateGenerationCache(request.EnableTextGeneration,
                request.EnablePagedKvCache, request.PagedKvCacheBlockSize) is { } cacheError)
            {
                return BadRequest(new LoadModelResponse { Success = false, Error = cacheError });
            }

            // Check if model already exists
            if (_modelRepository.ModelExists(request.Name))
            {
                _logger.LogWarning("Model '{ModelName}' already exists", LogSanitizer.Sanitize(request.Name));
                return Conflict(new LoadModelResponse
                {
                    Success = false,
                    Error = $"A model with name '{request.Name}' is already loaded"
                });
            }

            // Validate and canonicalize the path to prevent directory traversal
            var modelsRoot = Path.GetFullPath(_servingOptions.ModelDirectory);

            // Ensure modelsRoot ends with directory separator for proper boundary checking
            if (!modelsRoot.EndsWith(Path.DirectorySeparatorChar.ToString()) &&
                !modelsRoot.EndsWith(Path.AltDirectorySeparatorChar.ToString()))
            {
                modelsRoot += Path.DirectorySeparatorChar;
            }

            var candidatePath = Path.GetFullPath(Path.Combine(modelsRoot, request.Path));

            // Ensure the resolved path is within the models directory (with directory boundary check)
            if (!IsWithinRoot(candidatePath, modelsRoot))
            {
                _logger.LogWarning("Attempted path traversal: requested path '{Path}' resolves outside model directory",
                    LogSanitizer.Sanitize(request.Path));
                return BadRequest(new LoadModelResponse
                {
                    Success = false,
                    Error = "Model file not found or access denied"
                });
            }

            // Check if file exists
            if (!System.IO.File.Exists(candidatePath))
            {
                _logger.LogWarning("Model file not found at canonical path: {Path}", LogSanitizer.Sanitize(candidatePath));
                return BadRequest(new LoadModelResponse
                {
                    Success = false,
                    Error = "Model file not found or access denied"
                });
            }

            // Load model based on numeric type
            ModelInfo? loadedModelInfo;
            try
            {
                loadedModelInfo = request.NumericType switch
                {
                    NumericType.Float => LoadTypedModel<float>(request, candidatePath, NumericType.Float),
                    NumericType.Decimal => LoadTypedModel<decimal>(request, candidatePath, NumericType.Decimal),
                    _ => LoadTypedModel<double>(request, candidatePath, NumericType.Double)
                };
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to load model '{ModelName}' from '{Path}'",
                    LogSanitizer.Sanitize(request.Name), LogSanitizer.Sanitize(candidatePath));
                return BadRequest(new LoadModelResponse
                {
                    Success = false,
                    Error = "Failed to load model."
                });
            }

            _logger.LogInformation("Successfully loaded model '{ModelName}' from '{Path}'",
                LogSanitizer.Sanitize(request.Name), LogSanitizer.Sanitize(candidatePath));

            // Optionally associate a tokenizer so the model can be served via the OpenAI-compatible API.
            // A tokenizer failure does not fail the load — the model is still usable via the native
            // token-ID endpoint; the OpenAI endpoints will report the missing tokenizer if used.
            if (!string.IsNullOrWhiteSpace(request.TokenizerPath))
            {
                // The model is already registered at this point, so tokenizer association is best-effort:
                // ANY failure (including path canonicalization) must stay inside this warning-only boundary,
                // otherwise the request 500s while the model stays loaded and retries then get a 409.
                // The path is user-controlled, so canonicalize and boundary-check it against the model
                // directory (exactly like the model path above) — a path resolving outside is skipped so it
                // cannot be used to read arbitrary local files. Either way the model remains usable via the
                // native token-ID endpoint.
                try
                {
                    var tokenizerPath = ModelStartupService.ResolveTokenizerSource(modelsRoot, request.TokenizerPath);
                    if (tokenizerPath is null)
                    {
                        _logger.LogWarning(
                            "Invalid or unavailable tokenizer source '{TokenizerPath}', skipping tokenizer registration.",
                            LogSanitizer.Sanitize(request.TokenizerPath));
                    }
                    else
                    {
                        _tokenizers.LoadAndRegister(request.Name, tokenizerPath);
                        _logger.LogInformation("Registered tokenizer for model '{ModelName}' from '{TokenizerPath}'",
                            LogSanitizer.Sanitize(request.Name), LogSanitizer.Sanitize(tokenizerPath));
                    }
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "Failed to load tokenizer for model '{ModelName}' from '{TokenizerPath}'; " +
                        "the model is loaded but the OpenAI API will be unavailable for it.",
                        LogSanitizer.Sanitize(request.Name), LogSanitizer.Sanitize(request.TokenizerPath));
                }
            }

            return Ok(new LoadModelResponse
            {
                Success = true,
                ModelInfo = loadedModelInfo
            });
        }
        catch (UnauthorizedAccessException ex)
        {
            _logger.LogError(ex, "Access denied when loading model '{ModelName}'", LogSanitizer.Sanitize(request.Name));
            return StatusCode(403, new LoadModelResponse
            {
                Success = false,
                Error = "Access denied to model file"
            });
        }
        catch (FileNotFoundException ex)
        {
            _logger.LogError(ex, "Model file not found for '{ModelName}'", LogSanitizer.Sanitize(request.Name));
            return BadRequest(new LoadModelResponse
            {
                Success = false,
                Error = "Model file not found or access denied"
            });
        }
        catch (IOException ex)
        {
            _logger.LogError(ex, "I/O error loading model '{ModelName}'", LogSanitizer.Sanitize(request.Name));
            return StatusCode(500, new LoadModelResponse
            {
                Success = false,
                Error = "File I/O error while loading model."
            });
        }
        catch (InvalidOperationException ex)
        {
            _logger.LogError(ex, "Invalid operation when loading model '{ModelName}'", LogSanitizer.Sanitize(request.Name));
            return StatusCode(500, new LoadModelResponse
            {
                Success = false,
                Error = "Model operation error while loading model."
            });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Unexpected error loading model '{ModelName}'", LogSanitizer.Sanitize(request.Name));
            return StatusCode(500, new LoadModelResponse
            {
                Success = false,
                Error = "An unexpected error occurred while loading model."
            });
        }
    }

    /// <summary>
    /// Gets a list of all loaded models.
    /// </summary>
    /// <returns>List of model information</returns>
    /// <response code="200">Returns the list of loaded models</response>
    [Authorize(Policy = ServingAuthorizationPolicies.Inference)]
    [HttpGet]
    [ProducesResponseType(typeof(List<ModelInfo>), StatusCodes.Status200OK)]
    public ActionResult<List<ModelInfo>> GetModels()
    {
        _logger.LogDebug("Retrieving list of loaded models");
        var models = _modelRepository.GetAllModelInfo();
        _logger.LogInformation("Found {Count} loaded models", models.Count);
        return Ok(models);
    }

    /// <summary>
    /// Gets information about a specific model.
    /// </summary>
    /// <param name="modelName">The name of the model</param>
    /// <returns>Model information</returns>
    /// <response code="200">Returns the model information</response>
    /// <response code="404">Model not found</response>
    [Authorize(Policy = ServingAuthorizationPolicies.Inference)]
    [HttpGet("{modelName}")]
    [ProducesResponseType(typeof(ModelInfo), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public ActionResult<ModelInfo> GetModel(string modelName)
    {
        _logger.LogDebug("Retrieving information for model '{ModelName}'", LogSanitizer.Sanitize(modelName));

        var modelInfo = _modelRepository.GetModelInfo(modelName);
        if (modelInfo == null)
        {
            _logger.LogWarning("Model '{ModelName}' not found", LogSanitizer.Sanitize(modelName));
            return NotFound(new { error = $"Model '{modelName}' not found" });
        }

        return Ok(modelInfo);
    }

    /// <summary>
    /// Unloads a model from memory.
    /// </summary>
    /// <param name="modelName">The name of the model to unload</param>
    /// <returns>Success status</returns>
    /// <response code="200">Model unloaded successfully</response>
    /// <response code="404">Model not found</response>
    [Authorize(Policy = ServingAuthorizationPolicies.Admin)]
    [HttpDelete("{modelName}")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public IActionResult UnloadModel(string modelName)
    {
        _logger.LogInformation("Attempting to unload model '{ModelName}'", LogSanitizer.Sanitize(modelName));

        var success = _modelRepository.UnloadModel(modelName);
        if (!success)
        {
            _logger.LogWarning("Model '{ModelName}' not found for unloading", LogSanitizer.Sanitize(modelName));
            return NotFound(new { error = $"Model '{modelName}' not found" });
        }

        _artifactService.RemoveProtectedArtifact(modelName);
        _tokenizers.Remove(modelName);

        _logger.LogInformation("Model '{ModelName}' unloaded successfully", LogSanitizer.Sanitize(modelName));
        return Ok(new { message = $"Model '{modelName}' unloaded successfully" });
    }

    /// <summary>
    /// Downloads the model artifact for the specified model, subject to tier enforcement.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Option A (Free) keeps the model on the server. Higher tiers may download an artifact.
    /// Enterprise (Option C) receives an encrypted artifact and must request a decryption key using attestation.
    /// </remarks>
    [Authorize(Policy = ServingAuthorizationPolicies.ArtifactDownload)]
    [HttpGet("{modelName}/artifact")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public IActionResult DownloadModelArtifact(string modelName)
    {
        var tier = _tierResolver.ResolveTier(HttpContext);
        var policy = _tierPolicyProvider.GetPolicy(tier);

        if (!policy.AllowArtifactDownload)
        {
            return StatusCode(StatusCodes.Status403Forbidden, new { error = "Model artifact download is not available for this tier." });
        }

        try
        {
            if (policy.ArtifactIsEncrypted)
            {
                var protectedArtifact = _artifactService.GetOrCreateEncryptedArtifact(modelName);
                Response.Headers["X-AiDotNet-Artifact-Encrypted"] = "true";
                Response.Headers["X-AiDotNet-Artifact-Algorithm"] = protectedArtifact.Algorithm;
                Response.Headers["X-AiDotNet-Artifact-KeyId"] = protectedArtifact.KeyId;
                return PhysicalFile(protectedArtifact.EncryptedPath, "application/octet-stream", $"{modelName}.aidn.enc");
            }

            var path = _artifactService.GetPlainArtifactPath(modelName);
            Response.Headers["X-AiDotNet-Artifact-Encrypted"] = "false";
            return PhysicalFile(path, "application/octet-stream", Path.GetFileName(path));
        }
        catch (FileNotFoundException)
        {
            return NotFound(new { error = $"Model '{modelName}' not found" });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to download model artifact for '{ModelName}'", LogSanitizer.Sanitize(modelName));
            return StatusCode(StatusCodes.Status500InternalServerError, new { error = "Failed to download model artifact." });
        }
    }

    /// <summary>
    /// Releases the decryption key for an encrypted model artifact (Enterprise / Option C) after attestation verification.
    /// </summary>
    [Authorize(Policy = ServingAuthorizationPolicies.ArtifactKeyRelease)]
    [HttpPost("{modelName}/artifact/key")]
    [ProducesResponseType(typeof(ModelArtifactKeyResponse), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<IActionResult> ReleaseModelArtifactKey(string modelName, [FromBody] AttestationEvidence? evidence)
    {
        var tier = _tierResolver.ResolveTier(HttpContext);
        var policy = _tierPolicyProvider.GetPolicy(tier);

        if (!policy.AllowKeyRelease)
        {
            return StatusCode(StatusCodes.Status403Forbidden, new { error = "Model artifact key release is not available for this tier." });
        }

        if (policy.RequireAttestationForKeyRelease)
        {
            if (evidence == null)
            {
                return BadRequest(new { error = "Attestation evidence is required for key release." });
            }

            var attestation = await _attestationVerifier.VerifyAsync(evidence, HttpContext.RequestAborted);
            if (!attestation.IsSuccess)
            {
                return StatusCode(StatusCodes.Status403Forbidden, new { error = attestation.FailureReason ?? "Attestation failed." });
            }
        }

        try
        {
            var protectedArtifact = _artifactService.GetOrCreateEncryptedArtifact(modelName);
            var response = _artifactService.CreateKeyResponse(protectedArtifact);
            return Ok(response);
        }
        catch (FileNotFoundException)
        {
            return NotFound(new { error = $"Model '{modelName}' not found" });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to release model artifact key for '{ModelName}'", LogSanitizer.Sanitize(modelName));
            return StatusCode(StatusCodes.Status500InternalServerError, new { error = "Failed to release model artifact key." });
        }
    }

    private ModelInfo LoadTypedModel<T>(LoadModelRequest request, string path, NumericType numericType)
    {
        IServableModel<T> model;
        if (request.EnableTextGeneration)
        {
            using var _ = Helpers.ModelPersistenceGuard.InternalOperation();
            var servingConfig = new AiDotNet.Configuration.InferenceOptimizationConfig
            {
                EnablePagedKVCache = request.EnablePagedKvCache,
                PagedKVCacheBlockSize = request.PagedKvCacheBlockSize,
            };

            var servableModel = ServableModelWrapper<T>.LoadServable(
                path,
                request.Name,
                enableBatching: true,
                enableSpeculativeDecoding: false,
                licenseKey: null,
                decryptionToken: null,
                enableTextGeneration: true,
                quantizeKvCacheWeights: request.QuantizeKvCacheWeights,
                servingInferenceConfig: servingConfig);

            if (!_modelRepository.LoadModel(request.Name, servableModel, path))
            {
                throw new InvalidOperationException($"A model with name '{request.Name}' already exists");
            }

            model = servableModel;
        }
        else
        {
            model = PredictionModelFile.Register<T>(_modelRepository, request.Name, path, _logger);
        }

        var info = new ModelInfo
        {
            Name = request.Name,
            SourcePath = path,
            NumericType = numericType,
            LoadedAt = DateTime.UtcNow
        };
        info.CopyShapeFrom(model);
        return info;
    }

    /// <summary>
    /// Returns true when <paramref name="candidate"/> (already <see cref="Path.GetFullPath(string)"/>-canonicalized)
    /// lies inside <paramref name="rootWithSeparator"/> (a canonical directory ending in a separator). The prefix
    /// comparison is case-sensitive (<see cref="StringComparison.Ordinal"/>) on Unix-like file systems and
    /// case-insensitive (<see cref="StringComparison.OrdinalIgnoreCase"/>) on Windows — matching how each OS
    /// actually resolves paths, so <c>/srv/models/x</c> cannot escape a <c>/srv/Models/</c> root on Linux.
    /// </summary>
    private static bool IsWithinRoot(string candidate, string rootWithSeparator)
    {
        var comparison = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
            System.Runtime.InteropServices.OSPlatform.Windows)
            ? StringComparison.OrdinalIgnoreCase
            : StringComparison.Ordinal;
        return candidate.StartsWith(rootWithSeparator, comparison);
    }
}
