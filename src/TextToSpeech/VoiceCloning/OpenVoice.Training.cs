using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.TextToSpeech.VoiceCloning;

public partial class OpenVoice<T>
{
    private OpenVoiceTrainingController<T>? _training;
    private readonly bool _usesDefaultOptimizer;
    internal OpenVoiceTrainingController<T> TrainingForAudit => EnsurePaperTraining();
    /// <inheritdoc/>
    protected override TtsSupervision RequiredSupervision => _native is null ? TtsSupervision.None : TtsSupervision.Recording;
    /// <inheritdoc/>
    public override bool TrainsOnSampleObjective => _native is not null;

    private OpenVoiceTrainingController<T> EnsurePaperTraining()
    {
        ThrowIfDisposed();
        if (_native is null) throw new NotSupportedException("OpenVoice training requires the native converter.");
        if (_training is not null) return _training;
        // Built after construction: its layers draw seeds from this model's own construction sequence
        OpenVoiceTrainingGraph<T>? graph = null;
        var native = _native;
        BuildFromConstructionSequence(() =>
            graph = new OpenVoiceTrainingGraph<T>(Engine, native, _options.Training, _options.HiddenDim, SampleRate));
        if (graph is null) throw new InvalidOperationException("The OpenVoice training graph was not built.");
        if (ComponentLayers.Count != 0) graph.RestoreAuxiliaryParameters(ComponentLayers);
        ComponentLayers.Clear();
        ComponentLayers.AddRange(graph.AdditionalLayers); _options.Training.IncludeTrainingComponents = true;
        InvalidateParameterCountCache();
        var effectiveTraining = EffectiveTrainingOptions();
        return _training = new OpenVoiceTrainingController<T>(
            this, graph, _options.Training,
            _usesDefaultOptimizer ? null : _optimizer,
            optimizerSettings: effectiveTraining);
    }

    private OpenVoiceTrainingOptions EffectiveTrainingOptions()
    {
        var copy = new OpenVoiceTrainingOptions(_options.Training);
        var defaults = new OpenVoiceOptions();
        if (copy.LearningRate == defaults.Training.LearningRate && _options.LearningRate != defaults.LearningRate)
            copy.LearningRate = _options.LearningRate;
        if (copy.WeightDecay == defaults.Training.WeightDecay && _options.WeightDecay != defaults.WeightDecay)
            copy.WeightDecay = _options.WeightDecay;
        return copy;
    }

    /// <inheritdoc/>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        _training = null;
        if (_native is not null && _options.Training.IncludeTrainingComponents) EnsurePaperTraining();
    }

    /// <inheritdoc/>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
        => _training?.SelectParameters(parameters) ?? parameters;

    /// <summary>Trains on IPA-token IDs and their recording through the complete paper objective.</summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (IsOnnxMode) throw new NotSupportedException("Training is not supported in ONNX mode.");
        Train(new TtsTrainingSample<T> { Tokens = input, Audio = expectedOutput });
        return true;
    }

    /// <inheritdoc/>
    protected override T TrainOnSample(TtsTrainingSample<T> sample)
    {
        var controller = EnsurePaperTraining(); MaxGradNorm = NumOps.Zero;
        return controller.Train(sample, TrainWithCustomObjective);
    }

    /// <inheritdoc/>
    public override T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        var controller = EnsurePaperTraining(); bool previous = IsTrainingMode; SetTrainingMode(false);
        try { using var noGrad = new NoGradScope<T>(); return controller.Evaluate(sample); }
        finally { SetTrainingMode(previous); }
    }
}
