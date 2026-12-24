using System.Collections.Generic;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;


namespace AiDotNet.TextToSpeech.Vocoders;

/// <summary>
/// HiFi-GAN's generator (Kong et al. 2020 §2.1, Fig. 1; reference jik876/hifi-gan <c>Generator</c>): a weight-normalized
/// 7-tap input convolution, then per upsampling stage a leaky ReLU (0.1), a weight-normalized transposed convolution and
/// the average of |k_r| multi-receptive-field residual blocks, then a leaky ReLU (0.01), a 7-tap output convolution and
/// tanh. Input <c>[1, channels, frames]</c>, output <c>[1, 1, frames · Πu]</c>.
/// </summary>
internal sealed partial class HiFiGanGenerator<T>
{
    private const double Slope = 0.1;
    private static readonly bool s_gpuLifetimeDiagnostics = Environment.GetEnvironmentVariable("AIDOTNET_HIFI_GPU_LIFETIME_DIAG") == "1";
    private readonly bool _gpuOwnedResidualsEnabled = Environment.GetEnvironmentVariable("AIDOTNET_HIFI_GPU_OWNED_RESIDUALS") == "1";
    private readonly bool _gpuDetachedLifetimesEnabled = Environment.GetEnvironmentVariable("AIDOTNET_HIFI_GPU_DETACHED_LIFETIMES") == "1";
    private readonly int _gpuInferenceBatchLimit = ReadGpuInferenceBatchLimit();
    private long _gpuOwnedResidualReuses;

    /// <summary>How many branch or stage results the GPU inference path accumulated into in place.</summary>
    internal long GpuOwnedResidualReuses => Interlocked.Read(ref _gpuOwnedResidualReuses);

    /// <summary>Receives the sample count of each chunk the GPU micro-batched inference path dispatches.</summary>
    internal Action<int>? GpuInferenceChunkDispatched { get; set; }
    private string? _gpuLifetimeDiagnosticState;

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<LayerBase<T>> _layers = new();
    private readonly NormedConv1DLayer<T> _pre;
    private readonly List<NormedConv1DLayer<T>> _ups = new();
    private readonly List<NormedConv1DLayer<T>> _stageConditions = new();
    private readonly List<List<(List<NormedConv1DLayer<T>> First, List<NormedConv1DLayer<T>> Second)>> _blocks = new();
    private readonly NormedConv1DLayer<T> _post;
    private readonly bool _resblockType1;
    private readonly T _residualAverageScale;
    private readonly bool _tanhOutput;
    private readonly int _outputReflectPad;
    private readonly (int Rate, int Offset)[] _upsampleGeometry;

    /// <param name="engine">The engine.</param>
    /// <param name="inChannels">Input channels (mel bands, or VITS's latent).</param>
    /// <param name="initialChannels">The first width; every upsampling halves it.</param>
    /// <param name="upsampleRates">Upsampling rates.</param>
    /// <param name="upsampleKernels">Transposed-convolution kernels.</param>
    /// <param name="resblockKernels">Residual block kernels.</param>
    /// <param name="resblockDilations">Residual block dilations (a type-2 block uses the first two, as
    /// <c>ResBlock2</c> does).</param>
    /// <param name="resblockType1">Type-1 (two convolutions per dilation) or type-2 blocks.</param>
    /// <param name="conditionChannels">Global condition width (VITS speakers), or 0.</param>
    /// <param name="plainEnds">VITS's plain input and bias-free output convolutions.</param>
    /// <param name="outputChannels">Output channels (1 for a waveform; iSTFTNet's magnitude and phase bins).</param>
    /// <param name="tanhOutput">Whether tanh bounds the output (false for iSTFTNet's spectral head).</param>
    /// <param name="outputReflectPad">Frames reflect-padded on the left before the output convolution (iSTFTNet: 1).</param>
    /// <param name="plainOutputBias">With <paramref name="plainEnds"/>, a bias on the plain output convolution (GPT-SoVITS's
    /// <c>is_bias</c>, which its v4/V5 vocoder sets).</param>
    /// <param name="initialization">The draws of the reference's <c>init_weights</c> — N(0, 0.01) for the transposed
    /// convolutions, the residual blocks and (unless <paramref name="plainEnds"/>) the output convolution; null keeps
    /// PyTorch's default initialization everywhere.</param>
    /// <param name="conditionInEachUpsamplingLayer">Also project and add the global condition after every upsampler
    /// (XTTS-v2's <c>cond_in_each_up_layer</c>).</param>
    /// <param name="defaultInitialization">Optional stream for every layer's default weights, biases and spectral
    /// vectors, separate from the paper's normal reinitialization stream.</param>
    public HiFiGanGenerator(IEngine engine, int inChannels, int initialChannels, int[] upsampleRates, int[] upsampleKernels,
        int[] resblockKernels, int[][] resblockDilations, bool resblockType1, int conditionChannels = 0, bool plainEnds = false,
        int outputChannels = 1, bool tanhOutput = true, int outputReflectPad = 0, Random? initialization = null, bool plainOutputBias = false,
        bool conditionInEachUpsamplingLayer = false, Random? defaultInitialization = null)
    {
        _constructionEngine = engine;
        _upsampleGeometry = upsampleRates.Select((rate, i) =>
            (Rate: rate, Offset: upsampleKernels[i] - rate - 2 * ((upsampleKernels[i] - rate) / 2))).ToArray();
        _resblockType1 = resblockType1;
        // Every upsampling stage has the same parallel residual branches. This is one architecture scalar,
        // converted before the stage loops; an empty stage still fails at its existing missing-branch guard.
        var scalarOps = MathHelper.GetNumericOperations<T>();
        _residualAverageScale = resblockKernels.Length == 0 ? scalarOps.Zero : scalarOps.FromDouble(1.0 / resblockKernels.Length);
        _tanhOutput = tanhOutput;
        _outputReflectPad = outputReflectPad;
        // VITS keeps HiFi-GAN's body but uses a plain input convolution and a plain, bias-free output one.
        _pre = Add(plainEnds
            ? new NormedConv1DLayer<T>(inChannels, initialChannels, 7, 1, 1, 1, 3, false, ConvolutionNormalization.None, 0, true, defaultInitialization)
            : Conv(inChannels, initialChannels, 7, 1, 1, 3, defaultInitialization));
        if (conditionChannels > 0) Condition = Add(new NormedConv1DLayer<T>(conditionChannels, initialChannels, 1, 1, 1, 1, 0, false, ConvolutionNormalization.None, 0, true, defaultInitialization));
        int channels = initialChannels;
        for (int i = 0; i < upsampleRates.Length; i++)
        {
            int next = initialChannels >> (i + 1);
            _ups.Add(Add(new NormedConv1DLayer<T>(channels, next, upsampleKernels[i], upsampleRates[i], 1, 1,
                (upsampleKernels[i] - upsampleRates[i]) / 2, true, ConvolutionNormalization.Weight, 0, true, defaultInitialization)));
            if (conditionInEachUpsamplingLayer)
                _stageConditions.Add(Add(new NormedConv1DLayer<T>(conditionChannels, next, 1, 1, 1, 1, 0, false,
                    ConvolutionNormalization.None, 0, true, defaultInitialization)));
            channels = next;
            var stage = new List<(List<NormedConv1DLayer<T>>, List<NormedConv1DLayer<T>>)>();
            for (int j = 0; j < resblockKernels.Length; j++)
            {
                int k = resblockKernels[j];
                var dilations = resblockType1 ? resblockDilations[j] : resblockDilations[j].Take(2).ToArray();
                var first = dilations.Select(d => Add(Conv(channels, channels, k, 1, d, (k * d - d) / 2, defaultInitialization))).ToList();
                var second = resblockType1
                    ? dilations.Select(_ => Add(Conv(channels, channels, k, 1, 1, (k - 1) / 2, defaultInitialization))).ToList()
                    : new List<NormedConv1DLayer<T>>();
                stage.Add((first, second));
            }
            _blocks.Add(stage);
        }
        _post = Add(plainEnds
            ? new NormedConv1DLayer<T>(channels, outputChannels, 7, 1, 1, 1, 3, false, ConvolutionNormalization.None, 0, plainOutputBias, defaultInitialization)
            : Conv(channels, outputChannels, 7, 1, 1, 3, defaultInitialization));
        if (initialization is not null)
        {
            Func<double> normal = () =>
            {
                double u1 = 1.0 - initialization.NextDouble(), u2 = initialization.NextDouble();
                return 0.01 * Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
            };
            // init_weights touches only the weight; the bias keeps its default draw.
            foreach (var up in _ups) up.Reinitialize(normal, keepBias: true);
            foreach (var stage in _blocks)
                foreach (var (first, second) in stage)
                    foreach (var conv in first.Concat(second)) conv.Reinitialize(normal, keepBias: true);
            if (!plainEnds) _post.Reinitialize(normal, keepBias: true);
        }
    }

    /// <summary>The 1×1 projection of a global condition added after the input convolution (VITS speaker
    /// conditioning), or null.</summary>
    public NormedConv1DLayer<T>? Condition { get; }

    /// <summary>
    /// Loads a VITS/HiFi-GAN generator's PyTorch state: <c>conv_pre</c>, <c>cond</c>, <c>ups.{i}</c>,
    /// <c>resblocks.{i·K + j}.convs1/convs2.{n}</c> and <c>conv_post</c>, each weight-normalized one as <c>weight_g</c> /
    /// <c>weight_v</c> (or the parametrization's <c>original0</c> / <c>original1</c>).
    /// </summary>
    internal void LoadTorch(Func<string, double[]?> read, string prefix = "") => LoadTorch(TorchTensorSource.From(read), prefix);

    /// <summary>Loads the generator's PyTorch state straight from <paramref name="source"/> (see the function form).</summary>
    internal void LoadTorch(TorchTensorSource source, string prefix = "")
    {
        void Load(NormedConv1DLayer<T> conv, string name)
        {
            string? First(params string[] names) => names.FirstOrDefault(source.Contains);
            var v = First(name + ".weight_v", name + ".parametrizations.weight.original1");
            var g = v is null ? null : First(name + ".weight_g", name + ".parametrizations.weight.original0");
            var bias = First(name + ".bias");
            if (v is not null) conv.LoadTorchWeights(source, v, conv.TorchWeightShape, g, bias);
            else if (source.Contains(name + ".weight")) conv.LoadTorchWeights(source, name + ".weight", conv.TorchWeightShape, null, bias);
            else throw new KeyNotFoundException(name + ".weight");
        }
        Load(_pre, prefix + "conv_pre");
        if (Condition is not null) Load(Condition, prefix + "cond");
        for (int i = 0; i < _ups.Count; i++)
        {
            Load(_ups[i], $"{prefix}ups.{i}");
            if (_stageConditions.Count > 0) Load(_stageConditions[i], $"{prefix}conds.{i}");
            for (int j = 0; j < _blocks[i].Count; j++)
            {
                var (first, second) = _blocks[i][j];
                string block = $"{prefix}resblocks.{i * _blocks[i].Count + j}";
                for (int n = 0; n < first.Count; n++) Load(first[n], $"{block}.convs1.{n}");
                for (int n = 0; n < second.Count; n++) Load(second[n], $"{block}.convs2.{n}");
            }
        }
        Load(_post, prefix + "conv_post");
    }

    public IReadOnlyList<LayerBase<T>> Layers => _layers;

    private NormedConv1DLayer<T> Conv(int input, int output, int kernel, int stride, int dilation, int padding, Random? initialization = null)
        => new(input, output, kernel, stride, dilation, 1, padding, false, ConvolutionNormalization.Weight, 0, true, initialization);

    private TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
    {
        _layers.Add(layer);
        return layer;
    }

    private Tensor<T> LeakyRelu(Tensor<T> x, double slope)
        => _engine.LeakyReLU(x, MathHelper.GetNumericOperations<T>().FromDouble(slope));

    private static int ReadGpuInferenceBatchLimit()
    {
        return int.TryParse(Environment.GetEnvironmentVariable("AIDOTNET_HIFI_GPU_INFERENCE_BATCH_LIMIT"), out int limit)
            && limit >= 1 && limit <= 8 ? limit : 0;
    }

    private Tensor<T> ForwardGpuMicrobatched(Tensor<T> features, DirectGpuTensorEngine gpu)
    {
        using var owner = TensorScope.Begin();
        var outputs = new List<Tensor<T>>();
        int batch = features.Shape[0], channels = features.Shape[1], frames = features.Shape[2];
        for (int start = 0; start < batch; start += _gpuInferenceBatchLimit)
        {
            int count = Math.Min(_gpuInferenceBatchLimit, batch - start);
            GpuInferenceChunkDispatched?.Invoke(count);
            using var chunk = TensorScope.Begin();
            var input = _engine.TensorSlice(features, new[] { start, 0, 0 }, new[] { count, channels, frames });
            outputs.Add(chunk.Keep(ForwardGpuInference(input, null, gpu)));
        }
        return owner.Keep(_engine.TensorConcatenate(outputs.ToArray(), 0));
    }

    private Tensor<T> ForwardGpuInference(Tensor<T> features, Tensor<T>? condition, DirectGpuTensorEngine gpu)
    {
        using var forward = TensorScope.Begin();
        T leakySlope = MathHelper.GetNumericOperations<T>().FromDouble(Slope);

        long snapshot = gpu.ActivationCacheTimestampSnapshot();
        var released = new HashSet<object>(AiDotNet.Tensors.Engines.Autodiff.ReferenceEqualityComparer<object>.Instance);

        // Carries are our own results, but an identity/view may share a still-live boundary or caller storage.
        static bool Aliases(Tensor<T> left, Tensor<T>? right)
        {
            if (right is null) return false;
            if (ReferenceEquals(left, right) || left.SharesStorageWith(right)) return true;
            var a = left.DataVector._deviceState?.Buffer ?? left._gpuBuffer;
            var b = right.DataVector._deviceState?.Buffer ?? right._gpuBuffer;
            if (a is null || b is null || a.Handle == IntPtr.Zero || b.Handle == IntPtr.Zero) return false;
            var aRoot = AiDotNet.Tensors.Engines.DirectGpu.GpuBufferViewRoot.Of(a);
            var bRoot = AiDotNet.Tensors.Engines.DirectGpu.GpuBufferViewRoot.Of(b);
            return ReferenceEquals(aRoot, bRoot) || aRoot.Handle == bRoot.Handle;
        }
        void ReleaseConsumed(Tensor<T>? value, Tensor<T> keep, Tensor<T>? shared = null, Tensor<T>? sum = null)
        {
            if (value is null || Aliases(value, features) || Aliases(value, condition)
                || Aliases(value, keep) || Aliases(value, shared) || Aliases(value, sum)
                || !released.Add(value.StorageIdentity)) return;
            if (value.DataVector._deviceState is { Buffer: not null })
            {
                // The same stream-ordered ownership path TensorScope uses for tensor-owned results.
                gpu.ReleaseDeadDeviceStorage(value, afterQueuedWork: true);
            }
            else
            {
                // Some native outputs belong to the activation cache instead of their vector. Release only this
                // consumed carry's keys, never a pre-existing caller tensor or an engine's normalized-kernel cache.
                object vector = value.DataVector;
                var array = value.GetBackingArrayForCacheLookupUnsafe();
                gpu.EvictActivationsCreatedAfter(snapshot, protect: null, mode: ActivationReleaseMode.Release,
                    releasableOnly: key => ReferenceEquals(key, vector) || (array is not null && ReferenceEquals(key, array)),
                    afterQueuedWork: true);
            }
        }
        // A branch result is private to this invocation. Donate only its whole, resident FP32 storage; the
        // stage input is shared by the other branches and every caller boundary remains protected.
        bool CanReusePrivateResult(Tensor<T> value, Tensor<T> shared)
            => _gpuOwnedResidualsEnabled && typeof(T) == typeof(float) && ReferenceEquals(_engine, gpu)
                && !AiDotNet.Tensors.Engines.Gpu.AutocastScope.IsEnabled
                && value.IsContiguous && value._storageOffset == 0
                && value.DataVector.Length == value.Length
                && value.DataVector._deviceState is { DeviceValid: true, Buffer: { } buffer }
                && buffer.Handle != IntPtr.Zero && buffer.Size >= value.Length
                && !Aliases(value, features) && !Aliases(value, condition) && !Aliases(value, shared);


        Tensor<T> x;
        using (var pre = TensorScope.Begin())
        {
            x = _pre.Forward(features);
            if (condition is not null && Condition is not null)
                x = _engine.TensorAdd(x, _engine.TensorTile(Condition.Forward(condition), new[] { 1, 1, x.Shape[2] }));
            pre.Keep(x);
        }
        for (int i = 0; i < _ups.Count; i++)
        {
            var previous = x;
            using (var up = TensorScope.Begin())
            {
                x = _ups[i].Forward(LeakyRelu(previous, Slope));
                if (condition is not null && _stageConditions.Count > 0)
                    x = _engine.TensorAdd(x, _engine.TensorTile(_stageConditions[i].Forward(condition), new[] { 1, 1, x.Shape[2] }));
                up.Keep(x);
            }
            ReleaseConsumed(previous, x);
            var stageInput = x;
            Tensor<T>? sum = null;
            foreach (var (first, second) in _blocks[i])
            {
                var h = stageInput;
                Tensor<T>? nextActivatedResidual = null;
                for (int n = 0; n < first.Count; n++)
                {
                    var residual = h;
                    var carriedActivation = nextActivatedResidual;
                    nextActivatedResidual = null;
                    using (var pair = TensorScope.Begin())
                    {
                        var activatedResidual = carriedActivation ?? LeakyRelu(residual, Slope);
                        if (_resblockType1)
                        {
                            var activatedFirst = first[n].ForwardLeakyInference(activatedResidual, leakySlope);
                            h = second[n].ForwardResidualInference(activatedFirst, residual, leakySlope,
                                n + 1 < first.Count, out nextActivatedResidual);
                        }
                        else h = _engine.TensorAdd(first[n].Forward(activatedResidual), residual);
                        pair.Keep(h);
                        if (nextActivatedResidual is not null) pair.Keep(nextActivatedResidual);
                    }
                    ReleaseConsumed(carriedActivation, h, stageInput, sum);
                    ReleaseConsumed(residual, h, stageInput, sum);
                }
                if (sum is null) sum = h;
                else
                {
                    var previousSum = sum;
                    if (CanReusePrivateResult(previousSum, stageInput) && !Aliases(previousSum, h))
                    {
                        _engine.TensorAddInPlace(previousSum, h);
                        Interlocked.Increment(ref _gpuOwnedResidualReuses);
                        sum = previousSum;
                    }
                    else
                    {
                        using var combine = TensorScope.Begin();
                        sum = combine.Keep(_engine.TensorAdd(previousSum, h));
                    }
                    ReleaseConsumed(previousSum, sum, stageInput);
                    ReleaseConsumed(h, sum, stageInput);
                }
            }
            var completedSum = sum ?? throw new InvalidOperationException("A HiFi-GAN stage has no residual branches.");
            if (CanReusePrivateResult(completedSum, stageInput))
            {
                _engine.TensorMultiplyScalarInPlace(completedSum, _residualAverageScale);
                Interlocked.Increment(ref _gpuOwnedResidualReuses);
                x = completedSum;
            }
            else
            {
                using var average = TensorScope.Begin();
                x = average.Keep(_engine.TensorMultiplyScalar(completedSum, _residualAverageScale));
            }
            ReleaseConsumed(completedSum, x);
            ReleaseConsumed(stageInput, x);
        }
        Tensor<T> output;
        using (var post = TensorScope.Begin())
        {
            var h = LeakyRelu(x, 0.01);
            if (_outputReflectPad > 0) h = VocoderOps.ReflectPad(_engine, h, _outputReflectPad, 0);
            var y = _post.Forward(h);
            output = post.Keep(_tanhOutput ? _engine.Tanh(y) : y);
        }
        ReleaseConsumed(x, output);
        return forward.Keep(output);
    }


    private void TraceGpuInferenceEligibility(Tensor<T> features, DirectGpuTensorEngine gpu)
    {
        int trainingLayers = _layers.Count(layer => layer.InTrainingMode);
        int reasons = (gpu.ResidentStepActive ? 1 : 0)
            | (gpu.InferenceCaptureActive ? 2 : 0)
            | (AiDotNet.Tensors.Engines.Gpu.GpuBufferReleaseDeferral.IsActive ? 4 : 0)
            | (GradientTape<T>.Current is not null ? 8 : 0)
            | (GraphMode.IsActive ? 16 : 0)
            | (GraphCaptureCompatibility.IsActive ? 32 : 0)
            | (AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>.Current is not null ? 64 : 0)
            | (trainingLayers > 0 ? 128 : 0);
        string shape = string.Join(",", features.Shape.ToArray());
        string signature = $"{reasons}:{shape}";
        if (System.Threading.Interlocked.Exchange(ref _gpuLifetimeDiagnosticState, signature) == signature) return;
        System.Diagnostics.Trace.TraceInformation($"[HIFI-GPU-LIFETIME] enabled={reasons == 0} reasons={reasons} shape=[{shape}] " +
            $"resident={gpu.ResidentStepActive} inference_capture={gpu.InferenceCaptureActive} " +
            $"release_deferred={AiDotNet.Tensors.Engines.Gpu.GpuBufferReleaseDeferral.IsActive} " +
            $"current_tape={GradientTape<T>.Current is not null} any_tape={AiDotNet.Tensors.Engines.Autodiff.DifferentiableOps.AnyTapeActive()} " +
            $"recording={GradientRecording.IsRecording<T>()} graph={GraphMode.IsActive} compatibility={GraphCaptureCompatibility.IsActive} " +
            $"observer={AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>.Current is not null} " +
            $"training_layers={trainingLayers}/{_layers.Count} outer_scope={TensorScope.Current is not null}");
    }


    public Tensor<T> Forward(Tensor<T> features, Tensor<T>? condition = null)
        => ForwardCore(features, condition, allowDetachedTrainingRecycle: false);

    // This call is confined to GanVocoderBase's detached discriminator generation. The
    // generator's convolution-only layers retain no manual activation caches; its
    // training mode and normalization behavior remain unchanged.
    internal Tensor<T> ForwardDetachedForDiscriminator(Tensor<T> features)
    {
        if (_gpuDetachedLifetimesEnabled && NoGradScope<T>.IsSuppressed && GradientTape<T>.Current is null
            && _engine.GetType() == typeof(DirectGpuTensorEngine) && _engine is DirectGpuTensorEngine gpu
            && !gpu.ResidentStepActive && !gpu.InferenceCaptureActive
            && !AiDotNet.Tensors.Engines.Gpu.GpuBufferReleaseDeferral.IsActive
            && !AiDotNet.Tensors.Engines.Gpu.AutocastScope.IsEnabled
            && !GraphMode.IsActive && !GraphCaptureCompatibility.IsActive
            && AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>.Current is null
            && _layers.All(layer => layer.GetType() == typeof(NormedConv1DLayer<T>))
            && (gpu.GetBackend() is not AiDotNet.Tensors.Engines.DirectGpu.IGpuGraphCapture capture
                || !capture.SupportsGraphCapture || !capture.IsStreamCapturing()))
        {
            // Detached discriminator generation needs only the waveform. Keep training mode and the existing
            // host-owned return contract while returning convolution/residual scratch at each pair boundary.
            using var scratch = TensorScope.Begin();
            var detached = ForwardGpuInference(features, null, gpu);
            return new Tensor<T>(detached.ToArray(), detached.Shape.ToArray());
        }

        bool recycle = InferenceArenaSettings.Enabled && InferenceArenaSettings.RecycleLayerScratch
            && CanRecycleDetachedTraining;
        using var arena = recycle ? TensorArena.CreateDetached() : null;
        using var active = arena?.Activate();
        var output = ForwardCore(features, null, allowDetachedTrainingRecycle: recycle);
        // The discriminator owns only the waveform. No arena-backed intermediate
        // escapes this call, including when there was no caller arena at entry.
        return NoGradScope<T>.IsSuppressed ? new Tensor<T>(output.ToArray(), output.Shape.ToArray()) : output;
    }

    private bool CanRecycleDetachedTraining => NoGradScope<T>.IsSuppressed
        && ReferenceEquals(_engine, _engine.Unwrap()) && _engine.Unwrap().GetType() == typeof(CpuEngine)
        && !GraphMode.IsActive && !GraphCaptureCompatibility.IsActive
        && AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>.Current is null
        && _layers.All(layer => layer.GetType() == typeof(NormedConv1DLayer<T>));

    private Tensor<T> ForwardCore(Tensor<T> features, Tensor<T>? condition, bool allowDetachedTrainingRecycle)
    {
        if (s_gpuLifetimeDiagnostics && _engine.TryGet<DirectGpuTensorEngine>(out var diagnosticGpu))
            TraceGpuInferenceEligibility(features, diagnosticGpu);

        if (_engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && !gpu.ResidentStepActive && !gpu.InferenceCaptureActive
            && !AiDotNet.Tensors.Engines.Gpu.GpuBufferReleaseDeferral.IsActive
            && GradientTape<T>.Current is null && !GraphMode.IsActive && !GraphCaptureCompatibility.IsActive
            && AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>.Current is null
            && _layers.All(layer => !layer.InTrainingMode))
        {
            if (_gpuInferenceBatchLimit > 0 && condition is null && features.Rank == 3
                && features.Shape[0] > _gpuInferenceBatchLimit && typeof(T) == typeof(float)
                && ReferenceEquals(_engine, gpu) && !AiDotNet.Tensors.Engines.Gpu.AutocastScope.IsEnabled)
                return ForwardGpuMicrobatched(features, gpu);
            return ForwardGpuInference(features, condition, gpu);
        }


        if (TryForwardPrivateCpu(features, condition, out var privateCpuOutput)) return privateCpuOutput;

        // The native forward bypasses the generic layer walk's scratch recycling. Keep each branch's residual
        // boundary, not every convolution's normalization and activation temporaries. A private arena never
        // resets caller-owned input/condition tensors. GPU boundaries stay resident on their existing path.
        bool detachedTraining = allowDetachedTrainingRecycle && CanRecycleDetachedTraining;
        bool recycle = InferenceArenaSettings.RecycleLayerScratch && TensorArena.Current is not null
            && (!_pre.InTrainingMode || detachedTraining) && !GradientRecording.IsRecording<T>() && !GraphMode.IsActive
            && !_engine.Is<DirectGpuTensorEngine>();
        using var scratch = recycle ? TensorArena.CreateDetached() : null;
        var ops = MathHelper.GetNumericOperations<T>();
        var x = _pre.Forward(features);
        if (condition is not null && Condition is not null)
            x = _engine.TensorAdd(x, _engine.TensorTile(Condition.Forward(condition), new[] { 1, 1, x.Shape[2] }));
        // The branch arena resets after every residual pair, so its carry cannot own the sum.
        // One separate, maximum-stage buffer survives those resets and is reused by every stage.
        // Keep custom engines and an identity average on their existing ownership path.
        int accumulatorLength = recycle && _engine.Unwrap().GetType() == typeof(CpuEngine)
            && _blocks.Count > 0 && _blocks[0].Count > 1 && !ops.Equals(_residualAverageScale, ops.One)
                ? ResidualAccumulatorLength(x)
                : 0;
        var accumulatorOwner = accumulatorLength > 0 ? TensorArena.Current : null;
        bool scaleOwnedAccumulator = accumulatorOwner is not null && _engine.GetType() == typeof(CpuEngine);
        Tensor<T>? accumulator = null;
        // The upsampler's activation/output temporaries die once the stage result
        // has been copied into the independent caller-owned prefix. Reuse their
        // slots across stages instead of retaining every stage in the caller arena.
        using var stageScratch = scaleOwnedAccumulator
            && AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>.Current is null
                ? TensorArena.CreateDetached() : null;
        for (int i = 0; i < _ups.Count; i++)
        {
            using var stageActive = stageScratch?.Activate();
            x = _ups[i].Forward(LeakyRelu(x, Slope));
            if (condition is not null && _stageConditions.Count > 0)
                x = _engine.TensorAdd(x, _engine.TensorTile(_stageConditions[i].Forward(condition), new[] { 1, 1, x.Shape[2] }));
            Tensor<T>? sum = null;
            bool ownsStageSum = false;
            foreach (var (first, second) in _blocks[i])
            {
                using var active = scratch?.Activate();
                var h = x;
                for (int n = 0; n < first.Count; n++)
                {
                    var t = first[n].Forward(LeakyRelu(h, Slope));
                    if (_resblockType1) t = second[n].Forward(LeakyRelu(t, Slope));
                    h = _engine.TensorAdd(t, h);
                    if (scratch is not null) h = scratch.DetachBoundaryAndReset(h);
                }
                if (sum is null)
                {
                    if (scratch is null) sum = h;
                    else if (accumulatorOwner is not null && h.Length <= accumulatorLength)
                    {
                        if (accumulator is null)
                        {
                            using (accumulatorOwner.Activate())
                                accumulator = TensorAllocator.RentUninitialized<T>(new[] { accumulatorLength });
                        }
                        sum = Tensor<T>.FromMemory(accumulator.DataUnmarked.Slice(0, h.Length), h.Shape.ToArray());
                        using var sourceKeep = new KeepAliveScope(h);
                        using var destinationKeep = new KeepAliveScope(sum);
                        h.AsSpanUnmarked().CopyTo(sum.AsWritableSpanUnmarked());
                        ownsStageSum = true;
                    }
                    else
                    {
                        // Own the first branch's sum outside the recyclable carry pool. Consume later branches
                        // into this owned sum before they are recycled, preserving the original addition order.
                        using (TensorArena.Suspend())
                        using (TensorScope.Suspend())
                            sum = new Tensor<T>(h.ToArray(), h.Shape.ToArray());
                    }
                }
                else if (scratch is null) sum = _engine.TensorAdd(sum, h);
                else _engine.TensorAddInPlace(sum, h);
            }
            var average = _residualAverageScale;
            if (scaleOwnedAccumulator && ownsStageSum && sum is not null)
            {
                // The next stage consumes x through its activation/upsampler before copying
                // its first branch into this prefix. The post-convolution also produces a
                // separate result, so no caller-visible output aliases this private workspace.
                _engine.TensorMultiplyScalarInPlace(sum, average);
                x = sum;
                // Only this owned-prefix path proves that no stage workspace
                // remains an input to the next iteration. Fallbacks keep it live.
                stageScratch?.Reset();
            }
            else x = _engine.TensorMultiplyScalar(
                sum ?? throw new InvalidOperationException("The residual stage produced no branch output."), average);
        }
        // F.leaky_relu with its default slope 0.01 before the output convolution (reference Generator.forward).
        x = LeakyRelu(x, 0.01);
        if (_outputReflectPad > 0) x = VocoderOps.ReflectPad(_engine, x, _outputReflectPad, 0);
        var y = _post.Forward(x);
        return _tanhOutput ? _engine.Tanh(y) : y;
    }

    private int ResidualAccumulatorLength(Tensor<T> preOutput)
    {
        long time = preOutput.Shape[2];
        long maximum = 0;
        for (int i = 0; i < _upsampleGeometry.Length; i++)
        {
            // ConvTranspose1D: (time - 1) * rate + kernel - 2 * padding.
            // The offset also preserves odd kernel/rate differences instead of assuming time * rate.
            var geometry = _upsampleGeometry[i];
            time = time * geometry.Rate + geometry.Offset;
            // Leave unrepresentable/empty shapes on the existing convolution/error path.
            if (time <= 0 || time > int.MaxValue || preOutput.Shape[0] <= 0) return 0;
            long elements = time * (preOutput.Shape[1] >> (i + 1));
            if (elements <= 0 || elements > int.MaxValue / preOutput.Shape[0]) return 0;
            elements *= preOutput.Shape[0];
            maximum = Math.Max(maximum, elements);
        }
        return (int)maximum;
    }

}

/// <summary>
/// HiFi-GAN's discriminators (§2.2–2.3): the multi-period discriminator (periods 2, 3, 5, 7, 11; the waveform reshaped
/// to [T/p, p] and convolved along time with (5, 1) kernels, stride 3) and the multi-scale discriminator (raw, ×2 and ×4
/// average-pooled audio; grouped strided convolutions; spectral normalization on the raw scale). Each sub-discriminator
/// returns its score and its feature maps.
/// </summary>
internal sealed class HiFiGanDiscriminators<T>
{
    private readonly double _slope;
    private readonly bool _padFullPeriod;
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<LayerBase<T>> _layers = new();
    private readonly List<(int Period, List<NormedConv1DLayer<T>> Convs, NormedConv1DLayer<T> Post)> _periods = new();
    private readonly List<(List<NormedConv1DLayer<T>> Convs, NormedConv1DLayer<T> Post)> _scales = new();

    /// <param name="engine">The engine.</param>
    /// <param name="periods">The period discriminators' periods.</param>
    /// <param name="scales">The scale discriminators (HiFi-GAN: 3).</param>
    /// <param name="useScaleDiscriminator">Whether to build the scale discriminators.</param>
    /// <param name="widthDivisor">A divisor on every width (1: the paper's).</param>
    /// <param name="spectralFirstScale">Spectral normalization on the raw-audio scale discriminator (HiFi-GAN).</param>
    /// <param name="periodChannels">The period discriminators' widths: four stride-3 convolutions and a stride-1 one
    /// (HiFi-GAN 32, 128, 512, 1024, 1024; UnivNet 64, 128, 256, 512, 1024).</param>
    /// <param name="slope">The leaky ReLU slope (HiFi-GAN 0.1; UnivNet 0.2).</param>
    /// <param name="padFullPeriod">Whether a length already divisible by the period still gets a full period of reflect
    /// padding (DAC's reference pads <c>period − t mod period</c> unconditionally; HiFi-GAN pads only when needed).</param>
    /// <param name="vitsScale">Build VITS's scale discriminator (jaywalnut310/vits <c>DiscriminatorS</c>, also MeloTTS's):
    /// MelGAN's widths 16, 64, 256, 1024, 1024, 1024 with stride-4 grouped convolutions (groups 4, 16, 64, 256), in place
    /// of HiFi-GAN's 128-to-1024 layout.</param>
    /// <param name="initialization">Optional stream for all default directions, biases and spectral vectors.</param>
    public HiFiGanDiscriminators(IEngine engine, int[] periods, int scales, bool useScaleDiscriminator = true, int widthDivisor = 1,
        bool spectralFirstScale = true, int[]? periodChannels = null, double slope = 0.1, bool padFullPeriod = false, bool vitsScale = false,
        Random? initialization = null)
    {
        _constructionEngine = engine;
        _padFullPeriod = padFullPeriod;
        _slope = slope;
        int W(int c) => Math.Max(1, c / Math.Max(1, widthDivisor));
        NormedConv1DLayer<T> Build(int input, int output, int kernel, int stride, int dilation, int groups, int padding,
            bool transposed, ConvolutionNormalization normalization) =>
            new(input, output, kernel, stride, dilation, groups, padding, transposed, normalization, 0, true, initialization);
        var widths = periodChannels ?? new[] { 32, 128, 512, 1024, 1024 };
        if (widths.Length != 5) throw new ArgumentException("A period discriminator has five convolutions.", nameof(periodChannels));
        foreach (int p in periods)
        {
            int[] channels = { 1, W(widths[0]), W(widths[1]), W(widths[2]), W(widths[3]) };
            var convs = new List<NormedConv1DLayer<T>>();
            for (int i = 0; i < 4; i++) convs.Add(Add(Build(channels[i], channels[i + 1], 5, 3, 1, 1, 2, false, ConvolutionNormalization.Weight)));
            convs.Add(Add(Build(W(widths[3]), W(widths[4]), 5, 1, 1, 1, 2, false, ConvolutionNormalization.Weight)));
            _periods.Add((p, convs, Add(Build(W(widths[4]), 1, 3, 1, 1, 1, 1, false, ConvolutionNormalization.Weight))));
        }
        if (!useScaleDiscriminator) return;
        for (int s = 0; s < scales; s++)
        {
            var norm = s == 0 && spectralFirstScale ? ConvolutionNormalization.Spectral : ConvolutionNormalization.Weight;
            if (vitsScale)
            {
                var vits = new List<NormedConv1DLayer<T>>
                {
                    Add(Build(1, W(16), 15, 1, 1, 1, 7, false, norm)),
                    Add(Build(W(16), W(64), 41, 4, 1, Groups(W(16), 4), 20, false, norm)),
                    Add(Build(W(64), W(256), 41, 4, 1, Groups(W(64), 16), 20, false, norm)),
                    Add(Build(W(256), W(1024), 41, 4, 1, Groups(W(256), 64), 20, false, norm)),
                    Add(Build(W(1024), W(1024), 41, 4, 1, Groups(W(1024), 256), 20, false, norm)),
                    Add(Build(W(1024), W(1024), 5, 1, 1, 1, 2, false, norm)),
                };
                _scales.Add((vits, Add(Build(W(1024), 1, 3, 1, 1, 1, 1, false, norm))));
                continue;
            }
            var convs = new List<NormedConv1DLayer<T>>
            {
                Add(Build(1, W(128), 15, 1, 1, 1, 7, false, norm)),
                Add(Build(W(128), W(128), 41, 2, 1, Groups(W(128), 4), 20, false, norm)),
                Add(Build(W(128), W(256), 41, 2, 1, Groups(W(128), 16), 20, false, norm)),
                Add(Build(W(256), W(512), 41, 4, 1, Groups(W(256), 16), 20, false, norm)),
                Add(Build(W(512), W(1024), 41, 4, 1, Groups(W(512), 16), 20, false, norm)),
                Add(Build(W(1024), W(1024), 41, 1, 1, Groups(W(1024), 16), 20, false, norm)),
                Add(Build(W(1024), W(1024), 5, 1, 1, 1, 2, false, norm)),
            };
            _scales.Add((convs, Add(Build(W(1024), 1, 3, 1, 1, 1, 1, false, norm))));
        }
    }

    public IReadOnlyList<LayerBase<T>> Layers => _layers;

    /// <summary>
    /// Loads a PyTorch state dictionary of the discriminators (<c>discriminators.{k}.convs.{i}</c> and
    /// <c>.conv_post</c>, each <c>weight_g</c>, <c>weight_v</c>, <c>bias</c>, or for a spectrally normalized one
    /// <c>weight_orig</c>, <c>weight_u</c>, <c>weight_v</c>, <c>bias</c>). VITS's and MeloTTS's
    /// <c>MultiPeriodDiscriminator</c> list the scale discriminator first (<paramref name="scalesFirst"/>); HiFi-GAN's keeps
    /// separate period and scale modules, which callers address with <paramref name="prefix"/>.
    /// </summary>
    internal void LoadTorch(Func<string, double[]?> read, string prefix = "", bool scalesFirst = true) =>
        LoadTorch(TorchTensorSource.From(read), prefix, scalesFirst);

    /// <summary>Loads the discriminators' PyTorch state straight from <paramref name="source"/> (see the function form).</summary>
    internal void LoadTorch(TorchTensorSource source, string prefix = "", bool scalesFirst = true)
    {
        string Require(string name) => source.Contains(name) ? name : throw new KeyNotFoundException(name);
        void Load(NormedConv1DLayer<T> conv, string name)
        {
            if (conv.Normalization == ConvolutionNormalization.Spectral)
            {
                conv.LoadSpectralTorchWeights(source, Require(name + ".weight_orig"), conv.TorchWeightShape, Require(name + ".bias"),
                    Require(name + ".weight_u"), Require(name + ".weight_v"));
                return;
            }
            conv.LoadTorchWeights(source, Require(name + ".weight_v"), conv.TorchWeightShape, Require(name + ".weight_g"), Require(name + ".bias"));
        }
        int k = 0;
        void Scales()
        {
            foreach (var (convs, post) in _scales)
            {
                for (int i = 0; i < convs.Count; i++) Load(convs[i], $"{prefix}discriminators.{k}.convs.{i}");
                Load(post, $"{prefix}discriminators.{k}.conv_post");
                k++;
            }
        }
        if (scalesFirst) Scales();
        foreach (var (_, convs, post) in _periods)
        {
            for (int i = 0; i < convs.Count; i++) Load(convs[i], $"{prefix}discriminators.{k}.convs.{i}");
            Load(post, $"{prefix}discriminators.{k}.conv_post");
            k++;
        }
        if (!scalesFirst) Scales();
    }

    // The paper's group count, reduced to the largest divisor of a narrowed channel count.
    private static int Groups(int channels, int groups)
    {
        while (channels % groups != 0) groups--;
        return groups;
    }

    private TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
    {
        _layers.Add(layer);
        return layer;
    }

    private Tensor<T> LeakyRelu(Tensor<T> x)
        => _engine.LeakyReLU(x, MathHelper.GetNumericOperations<T>().FromDouble(_slope));

    /// <summary>Every sub-discriminator's score and feature maps for <paramref name="audio"/> <c>[samples]</c>.</summary>
    public List<(Tensor<T> Score, List<Tensor<T>> Features)> Forward(Tensor<T> audio)
    {
        var results = new List<(Tensor<T>, List<Tensor<T>>)>();
        int length = audio.Length;
        foreach (var (period, convs, post) in _periods)
        {
            // Reflect-pad to a multiple of the period, fold to [period, 1, T/p]: each column is one sequence.
            var x = audio;
            if (length % period != 0 || _padFullPeriod)
            {
                int pad = period - length % period;
                var reflected = new int[pad];
                for (int i = 0; i < pad; i++) reflected[i] = DifferentiableMel<T>.Reflect(length + i, length);
                var index = new Tensor<int>(reflected, new[] { pad });
                var tail = _engine.Reshape(_engine.TensorIndexSelect(_engine.Reshape(audio, new[] { length, 1 }), index, 0), new[] { pad });
                x = _engine.TensorConcatenate(new[] { audio, tail }, 0);
            }
            int rows = x.Length / period;
            var h = _engine.Reshape(_engine.TensorTranspose(_engine.Reshape(x, new[] { rows, period })), new[] { period, 1, rows });
            var features = new List<Tensor<T>>();
            foreach (var conv in convs)
            {
                h = LeakyRelu(conv.Forward(h));
                features.Add(h);
            }
            h = post.Forward(h);
            features.Add(h);
            results.Add((h, features));
        }
        var scaled = _engine.Reshape(audio, new[] { 1, 1, length });
        for (int s = 0; s < _scales.Count; s++)
        {
            if (s > 0) scaled = AveragePool(scaled);
            var (convs, post) = _scales[s];
            var h = scaled;
            var features = new List<Tensor<T>>();
            foreach (var conv in convs)
            {
                h = LeakyRelu(conv.Forward(h));
                features.Add(h);
            }
            h = post.Forward(h);
            features.Add(h);
            results.Add((h, features));
        }
        return results;
    }

    // AvgPool1d(4, 2, padding = 2) with count_include_pad = True, as a fixed convolution.
    private Tensor<T> AveragePool(Tensor<T> x)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var taps = new T[4];
        taps.AsSpan().Fill(ops.FromDouble(0.25));
        var kernel = new Tensor<T>(taps, new[] { 1, 1, 1, 4 });
        int length = x.Shape[2];
        var y = _engine.Conv2D(_engine.Reshape(x, new[] { 1, 1, 1, length }), kernel, new[] { 1, 2 }, new[] { 0, 2 }, new[] { 1, 1 });
        return _engine.Reshape(y, new[] { 1, 1, y.Shape[3] });
    }
}

/// <summary>
/// The log-mel spectrogram of a waveform on the autodiff tape (reference <c>meldataset.mel_spectrogram</c>): reflect
/// padding of (n_fft − hop) / 2, a Hann-windowed transform of each hop-spaced frame, magnitude
/// <c>√(re² + im² + 1e-9)</c>, librosa's Slaney mel filterbank, and <c>log(max(x, 1e-5))</c>.
/// </summary>
internal sealed class DifferentiableMel<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _fft;
    private readonly int _hop;
    private readonly Tensor<T>? _cos;
    private readonly Tensor<T>? _sin;
    private readonly Tensor<T>? _fftWindow;
    private static readonly Func<IEngine, Tensor<T>, double, Tensor<T>>? RealFftMagnitude =
        OptionalEngineOperation.Find<Func<IEngine, Tensor<T>, double, Tensor<T>>>(
            typeof(IEngine).Assembly.GetType("AiDotNet.Tensors.Engines.RfftMagnitudeEngineExtensions"), "TensorRfftMagnitude", typeof(T));
    private readonly Tensor<T> _mel;

    /// <param name="singlePrecisionBasis">librosa's float32 filterbank exactly (its default dtype, as references that keep
    /// it, such as Amphion's <c>MelSpectrogram</c>, compute with it).</param>
    public DifferentiableMel(IEngine engine, int sampleRate, int fftSize, int hopSize, int windowSize, int melChannels, double fMin, double fMax,
        bool singlePrecisionBasis = false)
    {
        _constructionEngine = engine;
        _fft = fftSize;
        _hop = hopSize;
        int bins = fftSize / 2 + 1;
        if (RealFftMagnitude is not null && typeof(T) == typeof(float)
            && (engine.Is<CpuEngine>() || (engine.SupportsGpu && engine.Is<DirectGpuTensorEngine>())))
        {
            // Separate FP32 windowing is part of the real-FFT recipe. Folding a
            // double-precision window into DFT tables changes quiet-band VJPs.
            _fftWindow = (Tensor<T>)(object)new Tensor<float>(PeriodicHannFloat(fftSize, windowSize), new[] { 1, fftSize });
        }
        else
        {
            // Generic numeric types and other engines retain the folded-window DFT.
            var window = new double[fftSize];
            int offset = (fftSize - windowSize) / 2;
            // torch.hann_window(1) is [1], not the formula's 0: a one-sample window passes its sample through, as
            // PeriodicHannFloat does on the real-FFT path.
            if (windowSize == 1) window[offset] = 1;
            else for (int n = 0; n < windowSize; n++) window[offset + n] = 0.5 - 0.5 * Math.Cos(2 * Math.PI * n / windowSize);
            var cos = new double[fftSize * bins];
            var sin = new double[fftSize * bins];
            for (int n = 0; n < fftSize; n++)
                for (int k = 0; k < bins; k++)
                {
                    double a = 2 * Math.PI * n * k / fftSize;
                    cos[n * bins + k] = window[n] * Math.Cos(a);
                    sin[n * bins + k] = -window[n] * Math.Sin(a);
                }
            _cos = new Tensor<T>(ConversionsHelper.FromDoubles<T>(cos), new[] { fftSize, bins });
            _sin = new Tensor<T>(ConversionsHelper.FromDoubles<T>(sin), new[] { fftSize, bins });
        }
        var basis = singlePrecisionBasis ? TacotronSpectrogram.LibrosaFloat32MelBasis(sampleRate, fftSize, melChannels, fMin, fMax)
            : new TacotronSpectrogram(sampleRate, fftSize, hopSize, windowSize, melChannels, fMin, fMax).MelBasis;
        var bank = new double[bins * melChannels];
        for (int m = 0; m < melChannels; m++)
            for (int k = 0; k < bins; k++) bank[k * melChannels + m] = basis[m, k];
        _mel = new Tensor<T>(ConversionsHelper.FromDoubles<T>(bank), new[] { bins, melChannels });
    }

    private static float[] PeriodicHannFloat(int fftSize, int windowSize)
    {
        var result = new float[fftSize];
        int offset = (fftSize - windowSize) / 2;
        if (windowSize == 1) { result[offset] = 1; return result; }
        float step = (float)(2 * Math.PI / windowSize);
        for (int n = 0; n < windowSize; n++)
        {
            float angle = HannMultiply(n, step);
#if NET5_0_OR_GREATER
            float cosine = MathF.Cos(angle);
#else
            float cosine = (float)Math.Cos(angle);
#endif
            result[offset + n] = HannAdd(HannMultiply(cosine, -.5f), .5f);
        }
        return result;
    }

    // Window construction consists of distinct FP32 stages, as in separate
    // arange/multiply/cos/multiply/add operations; do not contract them to FMA.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static float HannMultiply(float a, float b) => a * b;
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static float HannAdd(float a, float b) => a + b;

    /// <summary>The source index of position <paramref name="i"/> under reflect padding (repeated reflection when the pad
    /// exceeds the signal, where PyTorch would refuse).</summary>
    internal static int Reflect(int i, int length)
    {
        if (length == 1) return 0;
        int period = 2 * (length - 1);
        int m = ((i % period) + period) % period;
        return m < length ? m : period - m;
    }

    /// <summary>Log-mel <c>[frames, mel]</c> of <paramref name="audio"/> <c>[samples]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> audio) => LogMel(Magnitude(audio));

    /// <summary>Log-mel <c>[frames, mel]</c> of a magnitude spectrogram <c>[frames, bins]</c> (spec_to_mel).</summary>
    public Tensor<T> LogMel(Tensor<T> magnitude)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var mel = _engine.TensorMatMul(magnitude, _mel);
        // log(max(x, 1e-5)) = log(1e-5 + relu(x − 1e-5))
        var clipped = _engine.TensorAddScalar(_engine.ReLU(_engine.TensorAddScalar(mel, ops.FromDouble(-1e-5))), ops.FromDouble(1e-5));
        return _engine.TensorLog(clipped);
    }

    /// <summary>The magnitude spectrogram <c>[frames, fft/2 + 1]</c> of <paramref name="audio"/> <c>[samples]</c>:
    /// reflect padding of (n_fft − hop)/2, a Hann-windowed DFT, <c>√(re² + im² + ε)</c> (reference
    /// <c>spectrogram_torch</c>, ε = 1e-6; HiFi-GAN's mel uses 1e-9, a difference below the log floor).</summary>
    public Tensor<T> Magnitude(Tensor<T> audio, double epsilon = 1e-9)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int length = audio.Length, pad = (_fft - _hop) / 2;
        // The first window must fit. For negative numerators integer division truncates
        // toward zero and would otherwise request a full FFT from a shorter padded input.
        int minimum = _fft - 2 * pad;
        if (length < minimum)
            throw new ArgumentException($"One complete spectrogram frame requires at least {minimum} samples. Received {length}.", nameof(audio));
        var column = _engine.Reshape(audio, new[] { length, 1 });
        var headRows = new int[pad];
        var tailRows = new int[pad];
        for (int i = 0; i < pad; i++)
        {
            headRows[i] = Reflect(i - pad, length);
            tailRows[i] = Reflect(length + i, length);
        }
        var head = new Tensor<int>(headRows, new[] { pad });
        var tail = new Tensor<int>(tailRows, new[] { pad });
        var padded = _engine.TensorConcatenate(new[] { _engine.TensorIndexSelect(column, head, 0), column, _engine.TensorIndexSelect(column, tail, 0) }, 0);
        int total = length + 2 * pad, frames = 1 + (total - _fft) / _hop;
        var rows = new Tensor<T>[frames];
        for (int f = 0; f < frames; f++)
            rows[f] = _engine.Reshape(_engine.TensorSlice(padded, new[] { f * _hop, 0 }, new[] { _fft, 1 }), new[] { 1, _fft });
        var framed = frames == 1 ? rows[0] : _engine.TensorConcatenate(rows, 0);                       // [frames, fft]
        if (_fftWindow is not null && RealFftMagnitude is { } magnitude)
            return magnitude(_engine, _engine.TensorMultiply(framed, _fftWindow), epsilon);
        if (_cos is null || _sin is null)
            throw new InvalidOperationException("The folded-window DFT tables were not built for this transform.");
        var re = _engine.TensorMatMul(framed, _cos);
        var im = _engine.TensorMatMul(framed, _sin);
        return _engine.TensorPow(_engine.TensorAddScalar(_engine.TensorAdd(_engine.TensorMultiply(re, re), _engine.TensorMultiply(im, im)),
            ops.FromDouble(epsilon)), ops.FromDouble(0.5));
    }
}
