using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Training;

/// <summary>
/// The compiled forward and backward of one training step, without an optimizer update: the plan computes the loss and
/// every parameter's gradient, and the caller hands them to an optimizer that has no fused kernel (its own
/// <c>Step(TapeStepContext)</c>). The optimizer's state stays in the optimizer, so a later step may run on the eager
/// tape without losing anything.
/// </summary>
/// <remarks>
/// One instance per model. A plan is compiled per (input, target) shape and replayed while the layer set and the
/// parameter surface stay the same; the batch is copied into persistent tensors the plan reads, as the fused path does.
/// </remarks>
internal sealed class CompiledGradientsStep<T> : IDisposable
{
    private CompiledModelCache<T>? _cache;
    private readonly Dictionary<string, (Tensor<T> Input, Tensor<T> Target)> _persistent = new(StringComparer.Ordinal);
    private Tensor<T>[]? _parameters;
    private ITrainableLayer<T>[]? _layers;
    private long _surfaceEpoch;
    private bool _disabled;
    // The optimizer the plans were compiled for: an optimizer that needs layer statistics hooks the backward while the
    // plan compiles (the beforeCompile callback), so a plan compiled for another optimizer cannot serve it.
    private WeakReference<object>? _optimizer;
    private long _layerStatisticsGeneration;

    // Distinct (input, target) shapes kept at once. Training cycles through a full batch and a last short batch, so a few
    // shapes cover it; a run with more distinct shapes drops every plan and buffer and starts again, which bounds the
    // persistent batch buffers as well as the plans.
    internal const int MaxShapes = 4;

    /// <summary>Why the last step did not run compiled, or null when it did.</summary>
    internal string? LastMissReason { get; private set; }

    /// <summary>Steps that ran compiled.</summary>
    internal long CompiledStepCount { get; private set; }

    /// <summary>
    /// Runs the compiled forward and backward for <paramref name="request"/>'s batch.
    /// <paramref name="beforeCompile"/> sees the parameters before a plan is compiled over them.
    /// </summary>
    internal bool TryStep(
        FusedTrainingStepRequest<T> request,
        Action<IReadOnlyList<Tensor<T>>>? beforeCompile,
        out Tensor<T>[] parameters,
        out Dictionary<Tensor<T>, Tensor<T>> gradients,
        out Tensor<T> loss)
    {
        parameters = Array.Empty<Tensor<T>>();
        gradients = new Dictionary<Tensor<T>, Tensor<T>>(Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        loss = Tensor<T>.Empty();
        LastMissReason = null;
        if (_disabled)
            return Miss("compiled gradients disabled after a failed compile");
        if (!AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation)
            return Miss("TensorCodecOptions.EnableCompilation = false");
        if (request.ClosureObjective is not null)
            return Miss("a closure objective runs on the eager tape");

        var layers = request.Layers;
        long generation = (request.Optimizer as Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>)?.LayerStatisticsGeneration ?? 0;
        if (_optimizer is not null && (!_optimizer.TryGetTarget(out var compiledFor) || !ReferenceEquals(compiledFor, request.Optimizer)
            || generation != _layerStatisticsGeneration))
            Reset();
        if (LayersChanged(layers))
            Reset();
        else if (_parameters is not null && _surfaceEpoch != NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch)
        {
            // The epoch is process-wide: a layer of any model that registers or materializes a parameter advances it
            // (an evaluation copy between epochs did, recompiling every plan once per epoch). Recompile only when this
            // model's own parameter tensors changed.
            var current = CompiledTapeTrainingStep<T>.FusedParameterOrder(layers, request.ExtraParameters, request.Selection);
            if (SameTensors(current, _parameters)) _surfaceEpoch = NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch;
            else Reset();
        }

        string key = ShapeKey(request.Input._shape, request.Target._shape);
        if (!_persistent.ContainsKey(key) && _persistent.Count >= MaxShapes)
            Reset();   // retires the plans before the buffers they read
        if (!_persistent.TryGetValue(key, out var persistent))
        {
            persistent = (new Tensor<T>(request.Input._shape), new Tensor<T>(request.Target._shape));
            _persistent[key] = persistent;
        }
        CompiledTapeTrainingStep<T>.CopyStepData(request.Input, persistent.Input);
        CompiledTapeTrainingStep<T>.CopyStepData(request.Target, persistent.Target);

        bool compiledThisCall = false;
        try
        {
            if (_parameters is null)
            {
                layers = SizeLazyLayers(request, persistent);
                _parameters = CompiledTapeTrainingStep<T>.FusedParameterOrder(layers, request.ExtraParameters, request.Selection);
                _layers = layers.ToArray();
                _surfaceEpoch = NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch;
            }
            _optimizer = new WeakReference<object>(request.Optimizer);
            _layerStatisticsGeneration = generation;

            var cache = _cache ??= new CompiledModelCache<T>();
            foreach (var layer in layers)
                layer.ZeroGrad();

            ICompiledTrainingPlan<T> plan;
            var trainedParameters = _parameters;
            using (var stepRandom = CompiledStepRandom<T>.BeginRecording())
            {
                plan = cache.GetOrCompileTraining(
                    CompositeShape(request.Input._shape, request.Target._shape),
                    () =>
                    {
                        compiledThisCall = true;
                        beforeCompile?.Invoke(trainedParameters);
                        return request.ComputeLoss(request.Forward(persistent.Input), persistent.Target);
                    },
                    trainedParameters);
                if (compiledThisCall)
                    CompiledStepRandom<T>.Attach(plan, stepRandom);
            }
            if (!compiledThisCall)
                CompiledStepRandom<T>.RedrawFor(plan);

            loss = plan.Step();
            var planGradients = plan.Gradients;
            for (int i = 0; i < trainedParameters.Length && i < planGradients.Length; i++)
                if (planGradients[i] is { } gradient)
                    gradients[trainedParameters[i]] = gradient;
            parameters = trainedParameters;
            CompiledStepCount++;
            return true;
        }
        catch (Exception ex) when (ex is NotSupportedException or InvalidOperationException or ArgumentException)
        {
            // The plan cannot represent this model; the eager tape keeps training it, with the optimizer's state intact.
            _disabled = true;
            Reset();
            return Miss($"compile or replay failed ({ex.GetType().Name}: {ex.Message})");
        }
    }

    private bool Miss(string reason)
    {
        LastMissReason = reason;
        return false;
    }

    // Runs the forward once in inference mode, without per-step random draws, so lazily sized layers create their
    // parameters before they are collected; returns the layer set as it stands afterwards.
    private static IReadOnlyList<ITrainableLayer<T>> SizeLazyLayers(
        FusedTrainingStepRequest<T> request, (Tensor<T> Input, Tensor<T> Target) persistent)
    {
        var layers = request.Layers;
        if (layers.Count == 0) return layers;
        for (int i = 0; i < layers.Count; i++) layers[i].SetTrainingMode(false);
        try
        {
            using var noDraws = CompiledStepRandom<T>.SuppressDraws();
            using var sizingScope = AiDotNet.Tensors.Engines.TensorScope.Begin();
            request.Forward(CompiledTapeTrainingStep<T>.LazyInitializationSample(
                persistent.Input, persistent.Target, CompiledTapeTrainingStep<T>.LeadingAxisIsBatchOnThisThread));
            if (request.LayersAfterLazyInitialization?.Invoke() is { Count: > 0 } sized)
                layers = sized;
            foreach (var kept in CompiledTapeTrainingStep<T>.FusedParameterOrder(layers, request.ExtraParameters, null))
                sizingScope.Keep(kept);
            CompiledTapeTrainingStep<T>.KeepRegisteredBuffers(layers, sizingScope);
        }
        finally
        {
            for (int i = 0; i < layers.Count; i++) layers[i].SetTrainingMode(true);
        }
        return layers;
    }

    private bool LayersChanged(IReadOnlyList<ITrainableLayer<T>> layers)
    {
        if (_layers is null) return false;
        if (_layers.Length != layers.Count) return true;
        for (int i = 0; i < _layers.Length; i++)
            if (!ReferenceEquals(_layers[i], layers[i])) return true;
        return false;
    }

    private static bool SameTensors(Tensor<T>[] a, Tensor<T>[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
            if (!ReferenceEquals(a[i], b[i])) return false;
        return true;
    }

    private static string ShapeKey(int[] input, int[] target)
        => string.Join(",", input) + "|" + string.Join(",", target);

    // The cache keys plans by one shape; input and target are joined with a -1 separator, as the fused path does.
    private static int[] CompositeShape(int[] input, int[] target)
    {
        var composite = new int[input.Length + 1 + target.Length];
        Array.Copy(input, composite, input.Length);
        composite[input.Length] = -1;
        Array.Copy(target, 0, composite, input.Length + 1, target.Length);
        return composite;
    }

    /// <summary>Drops every compiled plan and the collected parameters (the next step recompiles).</summary>
    internal void Reset()
    {
        _cache?.Dispose();
        _cache = null;
        _persistent.Clear();
        _parameters = null;
        _layers = null;
        _optimizer = null;
    }

    /// <summary>Drops every compiled plan; called when a plan's capture settings change (a restored checkpoint).</summary>
    internal void Invalidate() => Reset();

    public void Dispose() => Reset();
}
