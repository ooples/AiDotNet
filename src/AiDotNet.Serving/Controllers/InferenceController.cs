using AiDotNet.Serving.Security;
using System.Diagnostics;
using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Models;
using AiDotNet.Serving.Services;
using AiDotNet.Tensors.LinearAlgebra;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using AiDotNet.Validation;

namespace AiDotNet.Serving.Controllers;

/// <summary>
/// Controller for model inference operations.
/// Handles prediction requests and routes them through the request batcher
/// for high-performance batch processing.
/// </summary>
[ApiController]
[Authorize(Policy = ServingAuthorizationPolicies.Inference)]
[Route("api/[controller]")]
[Produces("application/json")]
public class InferenceController : ControllerBase
{
    private const int MaxBatchSizeWhenBatchingDisabled = 1000;
    private const string LoraAdapterHeader = "X-AiDotNet-Lora";

    private readonly IModelRepository _modelRepository;
    private readonly IRequestBatcher _requestBatcher;
    private readonly ITextGenerationService _textGenerationService;
    private readonly ILogger<InferenceController> _logger;

    /// <summary>
    /// Initializes a new instance of the InferenceController.
    /// </summary>
    /// <param name="modelRepository">The model repository service</param>
    /// <param name="requestBatcher">The request batcher service</param>
    /// <param name="textGenerationService">The text generation service (continuous-batching engine)</param>
    /// <param name="logger">Logger for diagnostics</param>
    public InferenceController(
        IModelRepository modelRepository,
        IRequestBatcher requestBatcher,
        ITextGenerationService textGenerationService,
        ILogger<InferenceController> logger)
    {
        Guard.NotNull(modelRepository);
        _modelRepository = modelRepository;
        Guard.NotNull(requestBatcher);
        _requestBatcher = requestBatcher;
        Guard.NotNull(textGenerationService);
        _textGenerationService = textGenerationService;
        Guard.NotNull(logger);
        _logger = logger;
    }

    /// <summary>
    /// Performs prediction using the specified model.
    /// Requests are automatically batched for optimal throughput.
    /// </summary>
    /// <param name="modelName">The name of the model to use</param>
    /// <param name="request">The prediction request containing input features</param>
    /// <returns>Prediction results</returns>
    /// <response code="200">Prediction completed successfully</response>
    /// <response code="400">Invalid request format</response>
    /// <response code="404">Model not found</response>
    /// <response code="500">Error during prediction</response>
    [HttpPost("predict/{modelName}")]
    [ProducesResponseType(typeof(PredictionResponse), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status413PayloadTooLarge)]
    [ProducesResponseType(StatusCodes.Status500InternalServerError)]
    public async Task<IActionResult> Predict(string modelName, [FromBody] PredictionRequest request)
    {
        var sw = Stopwatch.StartNew();

        try
        {
            _logger.LogDebug("Received prediction request for model '{ModelName}'", LogSanitizer.Sanitize(modelName));

            // Validate request
            if (request.Features == null || request.Features.Length == 0)
            {
                return BadRequest(new { error = "Features array is required and cannot be empty" });
            }

            // Check for LoRA adapter header and resolve to variant model name
            var effectiveModelName = modelName;
            if (Request?.Headers != null && Request.Headers.TryGetValue(LoraAdapterHeader, out var adapterIdValues))
            {
                var adapterId = adapterIdValues.FirstOrDefault();
                if (!string.IsNullOrEmpty(adapterId))
                {
                    effectiveModelName = $"{modelName}__{adapterId}";
                    _logger.LogDebug("Routing to model variant '{VariantName}' via adapter header", LogSanitizer.Sanitize(effectiveModelName));
                }
            }

            // Check if model exists (use effective model name for variant routing)
            var modelInfo = _modelRepository.GetModelInfo(effectiveModelName);
            if (modelInfo == null)
            {
                _logger.LogWarning("Model '{ModelName}' not found", LogSanitizer.Sanitize(effectiveModelName));
                return NotFound(new { error = $"Model '{effectiveModelName}' not found" });
            }

            // Check batch size when batching is disabled
            if (!modelInfo.EnableBatching && request.Features.Length > MaxBatchSizeWhenBatchingDisabled)
            {
                _logger.LogWarning(
                    "Request batch size {BatchSize} exceeds maximum {MaxSize} for model '{ModelName}' with batching disabled",
                    request.Features.Length, MaxBatchSizeWhenBatchingDisabled, LogSanitizer.Sanitize(effectiveModelName));
                return StatusCode(StatusCodes.Status413PayloadTooLarge, new
                {
                    error = $"Request batch size {request.Features.Length} exceeds maximum allowed ({MaxBatchSizeWhenBatchingDisabled}) when batching is disabled. Reduce the batch size or enable batching."
                });
            }

            // Validate feature dimensions (shape-aware: respects dynamic dimensions)
            for (int i = 0; i < request.Features.Length; i++)
            {
                int featureLength = request.Features[i].Length;

                // If model has dynamic shape info, use shape-aware validation.
                // Only validate for 1D or 2D shapes (flat/tabular vectors).
                // Multi-dimensional shapes (e.g., [3,-1,-1] for C,H,W) are typically
                // flattened for transport, so product-of-fixed-dims validation would
                // incorrectly reject valid requests.
                if (modelInfo.DynamicShapeInfo.HasDynamicInput && modelInfo.InputShape.Length > 0
                    && modelInfo.InputShape.Length <= 2)
                {
                    // For flat feature vectors, validate against the product of non-dynamic input dims.
                    // If ALL dims are dynamic (-1), skip validation entirely.
                    bool hasFixedDim = false;
                    int expectedFeatures = 1;
                    for (int d = 0; d < modelInfo.InputShape.Length; d++)
                    {
                        if (modelInfo.InputShape[d] > 0)
                        {
                            expectedFeatures *= modelInfo.InputShape[d];
                            hasFixedDim = true;
                        }
                    }

                    if (hasFixedDim && featureLength != expectedFeatures)
                    {
                        return BadRequest(new
                        {
                            error = $"Feature vector at index {i} has {featureLength} dimensions, " +
                                    $"but model '{effectiveModelName}' expects {expectedFeatures} dimensions " +
                                    $"(input shape: [{string.Join(", ", modelInfo.InputShape)}])"
                        });
                    }
                }
                else if (featureLength != modelInfo.InputDimension)
                {
                    return BadRequest(new
                    {
                        error = $"Feature vector at index {i} has {featureLength} dimensions, " +
                                $"but model '{effectiveModelName}' expects {modelInfo.InputDimension} dimensions"
                    });
                }
            }

            // Process based on numeric type
            double[][] predictions;
            int batchSize = request.Features.Length;

            switch (modelInfo.NumericType)
            {
                case NumericType.Double:
                    predictions = await PredictWithType<double>(effectiveModelName, request.Features);
                    break;
                case NumericType.Float:
                    predictions = await PredictWithType<float>(effectiveModelName, request.Features);
                    break;
                case NumericType.Decimal:
                    predictions = await PredictWithType<decimal>(effectiveModelName, request.Features);
                    break;
                default:
                    return BadRequest(new { error = "Unsupported numeric type." });
            }

            sw.Stop();

            var response = new PredictionResponse
            {
                Predictions = predictions,
                RequestId = request.RequestId,
                ProcessingTimeMs = sw.ElapsedMilliseconds,
                BatchSize = batchSize
            };

            _logger.LogInformation(
                "Prediction completed for model '{ModelName}' in {ElapsedMs}ms (batch size: {BatchSize})",
                LogSanitizer.Sanitize(effectiveModelName), sw.ElapsedMilliseconds, batchSize);

            return Ok(response);
        }
        catch (InvalidOperationException ex)
        {
            _logger.LogError(ex, "Invalid operation during prediction for model '{ModelName}'", LogSanitizer.Sanitize(modelName));
            return StatusCode(StatusCodes.Status500InternalServerError, new { error = "Model operation error." });
        }
        catch (NotSupportedException ex)
        {
            _logger.LogError(ex, "Unsupported operation for model '{ModelName}'", LogSanitizer.Sanitize(modelName));
            return StatusCode(StatusCodes.Status500InternalServerError, new { error = "Unsupported operation." });
        }
        catch (ArgumentException ex)
        {
            _logger.LogError(ex, "Invalid argument during prediction for model '{ModelName}'", LogSanitizer.Sanitize(modelName));
            if (ex.Message.Contains("maximum allowed when batching is disabled", StringComparison.OrdinalIgnoreCase))
            {
                return StatusCode(StatusCodes.Status413PayloadTooLarge, new
                {
                    error = "Request batch size exceeds the allowed maximum when batching is disabled. Reduce the batch size or enable batching."
                });
            }

            return BadRequest(new { error = "Invalid input." });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Unexpected error during prediction for model '{ModelName}'", LogSanitizer.Sanitize(modelName));
            return StatusCode(StatusCodes.Status500InternalServerError, new { error = "An unexpected error occurred during prediction." });
        }
    }

    /// <summary>
    /// Performs prediction with a specific numeric type.
    /// </summary>
    private async Task<double[][]> PredictWithType<T>(string modelName, double[][] features)
    {
        // Queue all requests first to enable batching
        var tasks = features.Select(featureArray =>
        {
            var inputVector = ConvertToVector<T>(featureArray);
            return _requestBatcher.QueueRequest(modelName, inputVector);
        }).ToArray();

        // Await all requests together
        var resultVectors = await Task.WhenAll(tasks);

        // Convert results back to double arrays
        var predictions = new double[resultVectors.Length][];
        for (int i = 0; i < resultVectors.Length; i++)
        {
            predictions[i] = ConvertFromVector(resultVectors[i]);
        }

        return predictions;
    }

    /// <summary>
    /// Converts a double array to a Vector of the specified type.
    /// </summary>
    private static Vector<T> ConvertToVector<T>(double[] values)
    {
        var result = new Vector<T>(values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            result[i] = ConvertValue<T>(values[i]);
        }
        return result;
    }

    /// <summary>
    /// Converts a Vector back to a double array.
    /// </summary>
    private static double[] ConvertFromVector<T>(Vector<T> vector)
    {
        var result = new double[vector.Length];
        for (int i = 0; i < vector.Length; i++)
        {
            result[i] = Convert.ToDouble(vector[i]);
        }
        return result;
    }

    /// <summary>
    /// Converts a double value to the specified type.
    /// </summary>
    private static T ConvertValue<T>(double value)
    {
        return (T)Convert.ChangeType(value, typeof(T));
    }

    /// <summary>
    /// Gets statistics about the request batcher's performance.
    /// </summary>
    /// <returns>Batcher statistics</returns>
    /// <response code="200">Returns batcher statistics</response>
    [HttpGet("stats")]
    [ProducesResponseType(typeof(Dictionary<string, object>), StatusCodes.Status200OK)]
    public ActionResult<Dictionary<string, object>> GetStatistics()
    {
        var stats = _requestBatcher.GetStatistics();
        return Ok(stats);
    }

    /// <summary>
    /// Gets detailed performance metrics including latency percentiles, throughput,
    /// batch utilization, and queue depth monitoring.
    /// </summary>
    /// <returns>Detailed performance metrics</returns>
    /// <response code="200">Returns detailed performance metrics</response>
    [HttpGet("metrics")]
    [ProducesResponseType(typeof(Dictionary<string, object>), StatusCodes.Status200OK)]
    public ActionResult<Dictionary<string, object>> GetPerformanceMetrics()
    {
        var metrics = _requestBatcher.GetPerformanceMetrics();
        return Ok(metrics);
    }

    /// <summary>
    /// Performs text generation using speculative decoding for accelerated inference.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Speculative decoding uses a smaller draft model to propose candidate tokens,
    /// which are then verified by the target model. This can significantly speed up
    /// inference for large language models.
    /// </para>
    /// <para><b>For Beginners:</b> Instead of generating one token at a time (slow),
    /// this endpoint uses a fast draft model to guess multiple tokens at once.
    /// The main model then verifies these guesses in parallel, accepting correct ones
    /// and regenerating incorrect ones. This typically provides 2-3x speedup.
    /// </para>
    /// </remarks>
    /// <param name="modelName">The name of the target model to use for generation</param>
    /// <param name="request">The speculative decoding request</param>
    /// <returns>Generated tokens and statistics</returns>
    /// <response code="200">Generation completed successfully</response>
    /// <response code="400">Invalid request, or the model does not support text generation</response>
    /// <response code="404">Model not found</response>
    [HttpPost("generate/{modelName}")]
    [ProducesResponseType(typeof(SpeculativeDecodingResponse), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<IActionResult> GenerateWithSpeculativeDecoding(string modelName, [FromBody] SpeculativeDecodingRequest request)
    {
        var sw = Stopwatch.StartNew();

        try
        {
            _logger.LogDebug("Received text generation request for model '{ModelName}'", LogSanitizer.Sanitize(modelName));

            // Validate request
            var validationError = request.Validate();
            if (validationError != null)
            {
                return BadRequest(new SpeculativeDecodingResponse
                {
                    Error = validationError,
                    RequestId = request.RequestId
                });
            }

            // Check if model exists
            var modelInfo = _modelRepository.GetModelInfo(modelName);
            if (modelInfo == null)
            {
                _logger.LogWarning("Model '{ModelName}' not found", LogSanitizer.Sanitize(modelName));
                return NotFound(new SpeculativeDecodingResponse
                {
                    Error = $"Model '{modelName}' not found",
                    RequestId = request.RequestId
                });
            }

            // Run real autoregressive generation through the continuous-batching engine
            // (with speculative decoding). This works for any tensor-based (token-to-logits)
            // model, such as a transformer language model.
            // HttpContext can be null outside a request pipeline (e.g. unit tests); fall back to a
            // non-cancelling token rather than NRE-ing into the 500 handler.
            var requestAborted = HttpContext?.RequestAborted ?? System.Threading.CancellationToken.None;
            var response = await _textGenerationService.GenerateAsync(modelName, modelInfo.NumericType, request, requestAborted);

            sw.Stop();
            response.ProcessingTimeMs = sw.ElapsedMilliseconds;

            if (response.Error != null)
            {
                // The model loaded successfully but cannot generate text (e.g. it is a
                // regression/classification model, not a token-to-logits language model).
                _logger.LogWarning(
                    "Text generation unavailable for model '{ModelName}': {Error}", LogSanitizer.Sanitize(modelName), LogSanitizer.Sanitize(response.Error));
                return BadRequest(response);
            }

            _logger.LogInformation(
                "Text generation completed for model '{ModelName}' in {ElapsedMs}ms ({NumGenerated} tokens generated)",
                LogSanitizer.Sanitize(modelName), sw.ElapsedMilliseconds, response.NumGenerated);

            return Ok(response);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Unexpected error during text generation for model '{ModelName}'", LogSanitizer.Sanitize(modelName));
            sw.Stop();
            return StatusCode(500, new SpeculativeDecodingResponse
            {
                Error = "An unexpected error occurred during text generation.",
                RequestId = request.RequestId,
                ProcessingTimeMs = sw.ElapsedMilliseconds
            });
        }
    }

    /// <summary>
    /// Applies LoRA (Low-Rank Adaptation) fine-tuning to a loaded model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// LoRA enables efficient fine-tuning by adding small adapter layers that learn
    /// task-specific adjustments without modifying the original model weights.
    /// This dramatically reduces memory and compute requirements.
    /// </para>
    /// <para><b>For Beginners:</b> LoRA lets you customize a pre-trained model
    /// for your specific use case using much less memory than traditional fine-tuning.
    /// The original model weights stay frozen while small "adapter" layers learn
    /// the adjustments needed. Typical parameter reduction: 100x or more!
    /// </para>
    /// </remarks>
    /// <param name="request">The LoRA fine-tuning request</param>
    /// <returns>Fine-tuning results and statistics</returns>
    /// <response code="200">Fine-tuning completed successfully</response>
    /// <response code="400">Invalid request format</response>
    /// <response code="404">Model not found</response>
    /// <response code="501">LoRA fine-tuning not supported for this model</response>
    [HttpPost("finetune/lora")]
    [ProducesResponseType(typeof(LoRAFineTuneResponse), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status501NotImplemented)]
    public IActionResult FineTuneWithLoRA([FromBody] LoRAFineTuneRequest request)
    {
        var sw = Stopwatch.StartNew();

        try
        {
            _logger.LogDebug("Received LoRA fine-tuning request for model '{ModelName}'", LogSanitizer.Sanitize(request.ModelName));

            // Validate request
            var validationError = request.Validate();
            if (validationError != null)
            {
                return BadRequest(new LoRAFineTuneResponse
                {
                    Success = false,
                    Error = validationError,
                    RequestId = request.RequestId,
                    ModelName = request.ModelName
                });
            }

            // Check if model exists
            var modelInfo = _modelRepository.GetModelInfo(request.ModelName);
            if (modelInfo == null)
            {
                _logger.LogWarning("Model '{ModelName}' not found", LogSanitizer.Sanitize(request.ModelName));
                return NotFound(new LoRAFineTuneResponse
                {
                    Success = false,
                    Error = $"Model '{request.ModelName}' not found",
                    RequestId = request.RequestId,
                    ModelName = request.ModelName
                });
            }

            // LoRA fine-tuning through REST API requires:
            // - Access to model internals (layer structure)
            // - Training loop implementation
            // - Gradient computation and backpropagation
            //
            // The current IServableModel interface encapsulates prediction only,
            // not training. For fine-tuning support, models need to expose:
            // - GetLayers() to identify adaptable layers
            // - Training API (forward, backward, update)
            //
            // LoRA adapters are available programmatically via:
            // - AiDotNet.LoRA.Adapters namespace (30+ adapter types)
            // - ILoRAConfiguration for selective layer adaptation
            // - AiModelBuilder.ConfigureLoRA() for model configuration

            sw.Stop();

            return StatusCode(501, new LoRAFineTuneResponse
            {
                Success = false,
                Error = "LoRA fine-tuning is not available via the REST API in the current version.",
                RequestId = request.RequestId,
                ModelName = request.ModelName,
                ProcessingTimeMs = sw.ElapsedMilliseconds
            });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Unexpected error during LoRA fine-tuning for model '{ModelName}'", LogSanitizer.Sanitize(request.ModelName));
            sw.Stop();
            return StatusCode(500, new LoRAFineTuneResponse
            {
                Success = false,
                Error = "An unexpected error occurred during LoRA fine-tuning.",
                RequestId = request.RequestId,
                ModelName = request.ModelName,
                ProcessingTimeMs = sw.ElapsedMilliseconds
            });
        }
    }
}
