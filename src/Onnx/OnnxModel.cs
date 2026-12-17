using System.Net.Http;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Onnx;

/// <summary>
/// A wrapper for ONNX models that provides easy-to-use inference with AiDotNet Tensor types.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This class wraps the ONNX Runtime InferenceSession and provides:
/// <list type="bullet">
/// <item>Automatic tensor conversion between AiDotNet and ONNX formats</item>
/// <item>Support for multiple execution providers (CPU, CUDA, TensorRT, DirectML)</item>
/// <item>Multi-input/multi-output model support</item>
/// <item>Warm-up and async inference</item>
/// </list>
/// </para>
/// <para><b>For Beginners:</b> Use this class to run pre-trained ONNX models:
/// <code>
/// // Load a model
/// var model = new OnnxModel&lt;float&gt;("model.onnx");
///
/// // Run inference
/// var input = new Tensor&lt;float&gt;([1, 3, 224, 224]);
/// var output = model.Run(input);
///
/// // Don't forget to dispose
/// model.Dispose();
/// </code>
/// </para>
/// </remarks>
public class OnnxModel<T> : IOnnxModel<T>
{
    private readonly InferenceSession _session;
    private readonly OnnxModelOptions _options;
    private readonly INumericOperations<T> _numOps;
    private bool _disposed;

    /// <inheritdoc/>
    public IOnnxModelMetadata Metadata { get; }

    /// <inheritdoc/>
    public bool IsLoaded => _session is not null && !_disposed;

    /// <inheritdoc/>
    public string ExecutionProvider { get; }

    /// <summary>
    /// Internal access to the underlying ONNX Runtime session for multi-tensor KV-cache adapters.
    /// </summary>
    internal InferenceSession Session
    {
        get
        {
            ThrowIfDisposed();
            return _session;
        }
    }
    /// <summary>
    /// Creates a new OnnxModel from a file path.
    /// </summary>
    /// <param name="modelPath">Path to the ONNX model file.</param>
    /// <param name="options">Optional configuration options.</param>
    public OnnxModel(string modelPath, OnnxModelOptions? options = null)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!File.Exists(modelPath))
            throw new FileNotFoundException("ONNX model file not found.", modelPath);

        _options = options ?? new OnnxModelOptions();
        _numOps = MathHelper.GetNumericOperations<T>();

        var (session, provider) = CreateSession(modelPath);
        _session = session;
        ExecutionProvider = provider;

        Metadata = ExtractMetadata(_session);

        if (_options.AutoWarmUp)
        {
            WarmUp();
        }
    }

    /// <summary>
    /// Creates a new OnnxModel from a byte array.
    /// </summary>
    /// <param name="modelBytes">The ONNX model as a byte array.</param>
    /// <param name="options">Optional configuration options.</param>
    public OnnxModel(byte[] modelBytes, OnnxModelOptions? options = null)
    {
        if (modelBytes is null)
            throw new ArgumentNullException(nameof(modelBytes));

        _options = options ?? new OnnxModelOptions();
        _numOps = MathHelper.GetNumericOperations<T>();

        var (session, provider) = CreateSessionFromBytes(modelBytes);
        _session = session;
        ExecutionProvider = provider;

        Metadata = ExtractMetadata(_session);

        if (_options.AutoWarmUp)
        {
            WarmUp();
        }
    }

    /// <inheritdoc/>
    public Tensor<T> Run(Tensor<T> input)
    {
        ThrowIfDisposed();

        var primaryInputName = Metadata.Inputs.First().Name;
        var inputs = new Dictionary<string, Tensor<T>> { [primaryInputName] = input };
        var outputs = Run(inputs);

        return outputs.Values.First();
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, Tensor<T>> Run(IReadOnlyDictionary<string, Tensor<T>> inputs)
    {
        ThrowIfDisposed();

        var onnxInputs = new List<NamedOnnxValue>();

        // Get input metadata for type-aware conversion
        var inputMetadata = Metadata.Inputs.ToDictionary(i => i.Name, i => i.ElementType);

        foreach (var (name, tensor) in inputs)
        {
            // Use the model's expected element type for conversion
            var elementType = inputMetadata.TryGetValue(name, out var type) ? type : "float";
            onnxInputs.Add(OnnxTensorConverter.ToOnnxValue(name, tensor, elementType));
        }

        using var results = _session.Run(onnxInputs);

        var outputs = new Dictionary<string, Tensor<T>>();
        foreach (var result in results)
        {
            // Use type-aware conversion based on actual output type
            var converted = OnnxTensorConverter.FromOnnxValue<T>(result);
            if (converted is not null)
            {
                outputs[result.Name] = converted;
            }
        }

        return outputs;
    }

    /// <inheritdoc/>
    public Task<Tensor<T>> RunAsync(Tensor<T> input, CancellationToken cancellationToken = default)
    {
        return Task.Run(() => Run(input), cancellationToken);
    }

    /// <inheritdoc/>
    public Task<IReadOnlyDictionary<string, Tensor<T>>> RunAsync(
        IReadOnlyDictionary<string, Tensor<T>> inputs,
        CancellationToken cancellationToken = default)
    {
        return Task.Run(() => Run(inputs), cancellationToken);
    }

    /// <inheritdoc/>
    public void WarmUp()
    {
        ThrowIfDisposed();

        // Create dummy inputs based on model metadata
        var inputs = new Dictionary<string, Tensor<T>>();

        foreach (var inputInfo in Metadata.Inputs)
        {
            var shape = inputInfo.Shape.Select(d => d < 0 ? 1 : d).ToArray();
            inputs[inputInfo.Name] = new Tensor<T>(shape);
        }

        // Run inference to warm up
        Run(inputs);
    }

    /// <inheritdoc/>
    public Task WarmUpAsync(CancellationToken cancellationToken = default)
    {
        return Task.Run(WarmUp, cancellationToken);
    }

    /// <summary>
    /// Runs inference with specific output names.
    /// </summary>
    /// <param name="inputs">The input tensors.</param>
    /// <param name="outputNames">The names of outputs to retrieve.</param>
    /// <returns>Dictionary of requested outputs.</returns>
    public IReadOnlyDictionary<string, Tensor<T>> Run(
        IReadOnlyDictionary<string, Tensor<T>> inputs,
        IEnumerable<string> outputNames)
    {
        ThrowIfDisposed();

        var onnxInputs = new List<NamedOnnxValue>();

        // Get input metadata for type-aware conversion
        var inputMetadata = Metadata.Inputs.ToDictionary(i => i.Name, i => i.ElementType);

        foreach (var (name, tensor) in inputs)
        {
            // Use the model's expected element type for conversion
            var elementType = inputMetadata.TryGetValue(name, out var type) ? type : "float";
            onnxInputs.Add(OnnxTensorConverter.ToOnnxValue(name, tensor, elementType));
        }

        var outputNamesList = outputNames.ToList();
        using var results = _session.Run(onnxInputs, outputNamesList);

        var outputs = new Dictionary<string, Tensor<T>>();
        foreach (var result in results)
        {
            // Use type-aware conversion based on actual output type
            var converted = OnnxTensorConverter.FromOnnxValue<T>(result);
            if (converted is not null)
            {
                outputs[result.Name] = converted;
            }
        }

        return outputs;
    }

    /// <summary>
    /// Runs inference with integer inputs (lengths, counts, ids) kept as integers, and reads the integer outputs
    /// exactly.
    /// </summary>
    /// <remarks>
    /// <see cref="Run(IReadOnlyDictionary{string, Tensor{T}})"/> carries every value in T, which loses the integers a
    /// narrow T cannot hold: Half is exact only up to 2,048. Here each of <paramref name="integerInputs"/> is converted
    /// straight to the type the graph declares for it (int64, int32, float or double), and int64 and int32 outputs are
    /// returned as ints; a floating-point output is rounded half to even.
    /// </remarks>
    /// <param name="inputs">The inputs carried in T.</param>
    /// <param name="integerInputs">The integer inputs.</param>
    /// <returns>The outputs, as ints.</returns>
    internal IReadOnlyDictionary<string, Tensor<int>> RunToIntegers(
        IReadOnlyDictionary<string, Tensor<T>> inputs,
        IReadOnlyDictionary<string, Tensor<int>> integerInputs)
    {
        ThrowIfDisposed();
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (integerInputs is null) throw new ArgumentNullException(nameof(integerInputs));
        var onnxInputs = BuildInputs(Metadata.Inputs, inputs, integerInputs);
        using var results = _session.Run(onnxInputs);
        var outputs = new Dictionary<string, Tensor<int>>();
        foreach (var result in results)
        {
            var converted = IntegersOf(result);
            if (converted is not null) outputs[result.Name] = converted;
        }

        return outputs;
    }

    /// <summary>The session inputs for <see cref="RunToIntegers"/>: the T inputs as <see cref="Run(IReadOnlyDictionary{string, Tensor{T}})"/>
    /// converts them, and each integer input converted directly to its declared type (int64 when undeclared).</summary>
    internal static List<NamedOnnxValue> BuildInputs(IEnumerable<IOnnxTensorInfo> declared,
        IReadOnlyDictionary<string, Tensor<T>> inputs, IReadOnlyDictionary<string, Tensor<int>> integerInputs)
    {
        if (declared is null) throw new ArgumentNullException(nameof(declared));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (integerInputs is null) throw new ArgumentNullException(nameof(integerInputs));
        var types = declared.ToDictionary(i => i.Name, i => i.ElementType);
        var onnxInputs = new List<NamedOnnxValue>();
        foreach (var (name, tensor) in inputs)
            onnxInputs.Add(OnnxTensorConverter.ToOnnxValue(name, tensor, types.TryGetValue(name, out var type) ? type : "float"));
        foreach (var (name, tensor) in integerInputs)
            onnxInputs.Add(IntegerValue(name, tensor, types.TryGetValue(name, out var type) ? type : "int64"));
        return onnxInputs;
    }

    /// <summary>An integer tensor as the named ONNX input of the declared element type, without a round trip
    /// through T or double.</summary>
    internal static NamedOnnxValue IntegerValue(string name, Tensor<int> tensor, string elementType)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (elementType is null) throw new ArgumentNullException(nameof(elementType));
        var values = tensor.ToArray();
        var shape = tensor.Shape.ToArray();
        return elementType.ToLowerInvariant() switch
        {
            "int64" or "long" => NamedOnnxValue.CreateFromTensor(name, new OnnxTensors.DenseTensor<long>(Array.ConvertAll(values, v => (long)v), shape)),
            "int32" or "int" => NamedOnnxValue.CreateFromTensor(name, new OnnxTensors.DenseTensor<int>(values, shape)),
            "float" or "float32" => NamedOnnxValue.CreateFromTensor(name, new OnnxTensors.DenseTensor<float>(Array.ConvertAll(values, v => (float)v), shape)),
            "double" or "float64" => NamedOnnxValue.CreateFromTensor(name, new OnnxTensors.DenseTensor<double>(Array.ConvertAll(values, v => (double)v), shape)),
            _ => throw new System.IO.InvalidDataException($"The input {name} is declared {elementType}; an integer input needs int64, int32, float or double.")
        };
    }

    /// <summary>An output as ints: int64 and int32 exactly (an int64 outside Int32 throws), float and double rounded
    /// half to even; null for any other element type.</summary>
    internal static Tensor<int>? IntegersOf(NamedOnnxValue result)
    {
        if (result is null) throw new ArgumentNullException(nameof(result));
        if (result.AsTensor<long>() is { } longs)
        {
            var dense = longs.ToDenseTensor();
            return new Tensor<int>(Array.ConvertAll(dense.Buffer.ToArray(), v => checked((int)v)), dense.Dimensions.ToArray());
        }
        if (result.AsTensor<int>() is { } ints)
        {
            var dense = ints.ToDenseTensor();
            return new Tensor<int>(dense.Buffer.ToArray(), dense.Dimensions.ToArray());
        }
        if (result.AsTensor<float>() is { } floats)
        {
            var dense = floats.ToDenseTensor();
            return new Tensor<int>(Array.ConvertAll(dense.Buffer.ToArray(), v => checked((int)Math.Round(v))), dense.Dimensions.ToArray());
        }
        if (result.AsTensor<double>() is { } doubles)
        {
            var dense = doubles.ToDenseTensor();
            return new Tensor<int>(Array.ConvertAll(dense.Buffer.ToArray(), v => checked((int)Math.Round(v))), dense.Dimensions.ToArray());
        }
        return null;
    }

    /// <summary>
    /// Runs inference with long integer inputs (useful for token IDs).
    /// </summary>
    /// <param name="inputName">The input tensor name.</param>
    /// <param name="tokenIds">The token IDs to process.</param>
    /// <returns>The output tensor.</returns>
    public Tensor<T> RunWithLongInput(string inputName, long[] tokenIds)
    {
        ThrowIfDisposed();

        var shape = new[] { 1, tokenIds.Length };
        var onnxTensor = new OnnxTensors.DenseTensor<long>(shape);

        for (int i = 0; i < tokenIds.Length; i++)
        {
            onnxTensor[0, i] = tokenIds[i];
        }

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxTensor)
        };

        using var results = _session.Run(inputs);
        var firstResult = results.First();

        // Use type-aware conversion based on actual output type
        var converted = OnnxTensorConverter.FromOnnxValue<T>(firstResult);
        return converted ?? new Tensor<T>([0]);
    }

    private (InferenceSession session, string provider) CreateSession(string modelPath)
    {
        var providers = GetProvidersToTry();

        foreach (var provider in providers)
        {
            try
            {
                var sessionOptions = CreateSessionOptions(provider);
                var session = new InferenceSession(modelPath, sessionOptions);
                return (session, provider.ToString());
            }
            catch (Exception)
            {
                // Try next provider
                continue;
            }
        }

        // Fallback to CPU
        var cpuOptions = CreateSessionOptions(OnnxExecutionProvider.Cpu);
        return (new InferenceSession(modelPath, cpuOptions), "CPU");
    }

    private (InferenceSession session, string provider) CreateSessionFromBytes(byte[] modelBytes)
    {
        var providers = GetProvidersToTry();

        foreach (var provider in providers)
        {
            try
            {
                var sessionOptions = CreateSessionOptions(provider);
                var session = new InferenceSession(modelBytes, sessionOptions);
                return (session, provider.ToString());
            }
            catch (Exception)
            {
                // Try next provider
                continue;
            }
        }

        // Fallback to CPU
        var cpuOptions = CreateSessionOptions(OnnxExecutionProvider.Cpu);
        return (new InferenceSession(modelBytes, cpuOptions), "CPU");
    }

    private List<OnnxExecutionProvider> GetProvidersToTry()
    {
        var providers = new List<OnnxExecutionProvider>();

        if (_options.ExecutionProvider == OnnxExecutionProvider.Auto)
        {
            // Try providers in order of preference
            providers.Add(OnnxExecutionProvider.TensorRT);
            providers.Add(OnnxExecutionProvider.Cuda);
            providers.Add(OnnxExecutionProvider.DirectML);
            providers.Add(OnnxExecutionProvider.Cpu);
        }
        else
        {
            providers.Add(_options.ExecutionProvider);
            providers.AddRange(_options.FallbackProviders);
        }

        return providers;
    }

    private SessionOptions CreateSessionOptions(OnnxExecutionProvider provider)
    {
        var options = new SessionOptions();

        // Set optimization level
        options.GraphOptimizationLevel = _options.OptimizationLevel switch
        {
            GraphOptimizationLevel.None => Microsoft.ML.OnnxRuntime.GraphOptimizationLevel.ORT_DISABLE_ALL,
            GraphOptimizationLevel.Basic => Microsoft.ML.OnnxRuntime.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            GraphOptimizationLevel.Extended => Microsoft.ML.OnnxRuntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            GraphOptimizationLevel.All => Microsoft.ML.OnnxRuntime.GraphOptimizationLevel.ORT_ENABLE_ALL,
            _ => Microsoft.ML.OnnxRuntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        };

        // Set threading
        if (_options.IntraOpNumThreads > 0)
        {
            options.IntraOpNumThreads = _options.IntraOpNumThreads;
        }

        if (_options.InterOpNumThreads > 0)
        {
            options.InterOpNumThreads = _options.InterOpNumThreads;
        }

        // Enable memory pattern and arena
        options.EnableMemoryPattern = _options.EnableMemoryPattern;

        // Set profiling
        if (_options.EnableProfiling)
        {
            options.EnableProfiling = true;
            if (!string.IsNullOrEmpty(_options.ProfileOutputPath))
            {
                options.ProfileOutputPathPrefix = _options.ProfileOutputPath;
            }
        }

        // Set log level
        options.LogSeverityLevel = (OrtLoggingLevel)_options.LogLevel;

        // Add execution provider
        switch (provider)
        {
            case OnnxExecutionProvider.Cuda:
                options.AppendExecutionProvider_CUDA(_options.GpuDeviceId);
                break;

            case OnnxExecutionProvider.TensorRT:
                options.AppendExecutionProvider_Tensorrt(_options.GpuDeviceId);
                options.AppendExecutionProvider_CUDA(_options.GpuDeviceId);
                break;

            case OnnxExecutionProvider.DirectML:
                options.AppendExecutionProvider_DML(_options.GpuDeviceId);
                break;

            case OnnxExecutionProvider.CoreML:
                // CoreML is only available on macOS
                try
                {
                    options.AppendExecutionProvider_CoreML();
                }
                catch (Exception)
                {
                    // Not available on this platform
                }
                break;

            case OnnxExecutionProvider.Cpu:
            default:
                // CPU is default, no need to append
                break;
        }

        return options;
    }

    private static OnnxModelMetadata ExtractMetadata(InferenceSession session)
    {
        var inputs = new List<IOnnxTensorInfo>();
        foreach (var input in session.InputMetadata)
        {
            inputs.Add(new OnnxTensorInfo
            {
                Name = input.Key,
                Shape = input.Value.Dimensions,
                ElementType = GetElementTypeName(input.Value.ElementType)
            });
        }

        var outputs = new List<IOnnxTensorInfo>();
        foreach (var output in session.OutputMetadata)
        {
            outputs.Add(new OnnxTensorInfo
            {
                Name = output.Key,
                Shape = output.Value.Dimensions,
                ElementType = GetElementTypeName(output.Value.ElementType)
            });
        }

        var modelMetadata = session.ModelMetadata;
        var customMetadata = new Dictionary<string, string>();

        try
        {
            foreach (var kvp in modelMetadata.CustomMetadataMap)
            {
                customMetadata[kvp.Key] = kvp.Value;
            }
        }
        catch
        {
            // Custom metadata might not be available
        }

        return new OnnxModelMetadata
        {
            ModelName = modelMetadata.GraphName ?? "Unknown",
            Description = modelMetadata.Description,
            ProducerName = modelMetadata.ProducerName,
            ProducerVersion = null, // Not directly available
            OpsetVersion = 0, // Would need to parse from model file
            GraphName = modelMetadata.GraphName,
            Domain = modelMetadata.Domain,
            Inputs = inputs,
            Outputs = outputs,
            CustomMetadata = customMetadata,
            ModelCard = OnnxModelCard.FromOnnx(customMetadata, modelMetadata.Description, modelMetadata.ProducerName, null)
        };
    }

    private static string GetElementTypeName(Type elementType)
    {
        return OnnxTensorConverter.GetOnnxTypeName(elementType);
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName);
    }

    /// <summary>
    /// Disposes the ONNX session and releases resources.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Disposes managed and unmanaged resources.
    /// </summary>
    /// <param name="disposing">True if called from Dispose(), false if from finalizer.</param>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed)
            return;

        if (disposing)
        {
            _session?.Dispose();
        }

        _disposed = true;
    }

    /// <summary>
    /// Creates an OnnxModel asynchronously, optionally downloading from a URL.
    /// </summary>
    /// <param name="modelPath">Local path or URL to the ONNX model.</param>
    /// <param name="options">Optional configuration options.</param>
    /// <param name="progress">Optional download progress reporter.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>The loaded OnnxModel.</returns>
    public static async Task<OnnxModel<T>> CreateAsync(
        string modelPath,
        OnnxModelOptions? options = null,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        if (modelPath.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
            modelPath.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
        {
            // Download model from URL. The shared client's timeout bounds the request, as a client's own default
            // did; the body below streams under the caller's token alone, so a large model is not cut off.
            using var download = AiDotNet.Helpers.SharedHttp.WithTimeout(AiDotNet.Helpers.SharedHttp.DefaultTimeout, cancellationToken);
            // Disposed on every path, an error status included: the shared client outlives this call (#2363).
#if NET6_0_OR_GREATER
            using var response = await SharedHttp.Downloads.GetAsync(modelPath, HttpCompletionOption.ResponseHeadersRead, download.Token).ConfigureAwait(false);
#else
            using var response = await AiDotNet.Helpers.SharedHttp.Downloads.GetAsync(modelPath, download.Token);
#endif
            response.EnsureSuccessStatusCode();

            var totalBytes = response.Content.Headers.ContentLength ?? -1;
            var bytes = new List<byte>();

#if NET6_0_OR_GREATER
            using var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
#else
            using var stream = await response.Content.ReadAsStreamAsync();
#endif
            var buffer = new byte[8192];
            int bytesRead;
            long totalBytesRead = 0;

#if NET6_0_OR_GREATER
            while ((bytesRead = await stream.ReadAsync(buffer.AsMemory(0, buffer.Length), cancellationToken).ConfigureAwait(false)) > 0)
#else
            while ((bytesRead = await stream.ReadAsync(buffer, 0, buffer.Length, cancellationToken)) > 0)
#endif
            {
                bytes.AddRange(buffer.Take(bytesRead));
                totalBytesRead += bytesRead;

                if (totalBytes > 0)
                {
                    progress?.Report((double)totalBytesRead / totalBytes);
                }
            }

            progress?.Report(1.0);
            return new OnnxModel<T>([.. bytes], options);
        }

        // Local file
        return await Task.Run(() => new OnnxModel<T>(modelPath, options), cancellationToken).ConfigureAwait(false);
    }
}
