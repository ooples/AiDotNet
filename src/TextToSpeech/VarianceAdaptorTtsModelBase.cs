using AiDotNet.Audio.Pitch;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.TextToSpeech;

/// <summary>
/// Base class for non-autoregressive acoustic models of the FastSpeech family: a phoneme encoder, a variance adaptor
/// (duration and length regulation, optionally pitch and energy), and a mel decoder.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The layer stack is <c>encoder layers, <see cref="VarianceAdaptorLayer{T}"/>, decoder layers</c>, registered with
/// <see cref="TtsModelBase{T}.AddEncoderDecoderLayers"/> so the adaptor sits at <c>Layers[EncoderLayerCount]</c>.
/// Inference is an ordinary sequential forward (the adaptor uses its predictions). Training is the papers'
/// teacher-forced objective: forced-alignment durations, and pitch and energy when the adaptor has those branches,
/// drive the adaptor, and the loss is the mel reconstruction error plus the mean squared error of each predictor
/// (FastSpeech, Ren et al. 2019 §3.3; FastSpeech 2, Ren et al. 2021 §2.3).
/// </para>
/// <para>A model supplies its layers and its paper's mel loss; the training and inference plumbing is shared.</para>
/// </remarks>
public abstract class VarianceAdaptorTtsModelBase<T> : TtsModelBase<T>
{
    /// <summary>Creates the model.</summary>
    protected VarianceAdaptorTtsModelBase(NeuralNetworkArchitecture<T> architecture, ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction) { }

    /// <summary>The variance adaptor between the phoneme encoder and the mel decoder.</summary>
    public VarianceAdaptorLayer<T> VarianceAdaptor =>
        EncoderLayerCount < Layers.Count && Layers[EncoderLayerCount] is VarianceAdaptorLayer<T> adaptor
            ? adaptor
            : throw new InvalidOperationException(
                $"{GetType().Name} has no variance adaptor after its encoder; build it with AddEncoderDecoderLayers.");

    /// <inheritdoc />
    /// <remarks>Durations come from a forced alignment outside the recording (an attention teacher for FastSpeech,
    /// the Montreal Forced Aligner for FastSpeech 2).</remarks>
    protected override TtsSupervision RequiredSupervision => TtsSupervision.Durations;

    /// <summary>Whether the paper scores the mel spectrogram with mean absolute error (true) or squared error.</summary>
    protected abstract bool UsesL1MelLoss { get; }

    /// <summary>
    /// Weight on each variance reconstruction loss (duration, pitch, energy): 1 for FastSpeech 2, whose paper sums them
    /// unweighted; ProDiff sets all three to 0.1 (Huang et al. 2022 §4.5).
    /// </summary>
    protected virtual double VarianceLossWeight => 1.0;

    /// <summary>Whether a step trains the phoneme encoder and the variance adaptor. When it does not, their losses still count
    /// in the reported value but reach no weight.</summary>
    private protected virtual bool TrainsEncoderAndAdaptor => true;

    /// <summary>
    /// The mel term of the objective for the expanded (length-regulated) hidden sequence: by default the decoder layers
    /// scored with mean absolute or squared error per <see cref="UsesL1MelLoss"/>. A model whose decoder is not a
    /// feed-forward stack (ProDiff's diffusion denoiser) supplies its own term.
    /// </summary>
    /// <param name="expanded">Variance-adaptor output, <c>[frames, hidden]</c>.</param>
    /// <param name="decoderCondition">The decoder condition, if the model has acoustic conditioning.</param>
    /// <param name="mel">Target mel spectrogram, <c>[frames, melChannels]</c>.</param>
    protected virtual Tensor<T> MelObjective(Tensor<T> expanded, Tensor<T>? decoderCondition, Tensor<T> mel)
    {
        var predictedMel = RunDecoderLayers(expanded, decoderCondition);
        return UsesL1MelLoss ? MeanAbsoluteError(predictedMel, mel) : MeanSquaredError(predictedMel, mel);
    }

    /// <inheritdoc />
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // A model of this family that declares its own objective or learning rule takes its step through it.
        if (TryTrainDeclaredObjectives(input, expectedOutput)) return;
        if (IsOnnxMode)
            throw new NotSupportedException("Training is not supported in ONNX mode.");
        ThrowIfTokenMelTrainingUnsupported();
    }

    /// <inheritdoc />
    // These models train on durations, pitch and energy, which a token/mel pair does not carry.
    private protected override bool TrainTakesOwnStep(Tensor<T> input, Tensor<T> expectedOutput) => true;

    private bool _adaptorModelDisposed;

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        _adaptorModelDisposed = true;
        base.Dispose(disposing);
    }

    private void ThrowIfDisposed()
    {
        if (_adaptorModelDisposed)
            throw new ObjectDisposedException(GetType().FullName ?? GetType().Name);
    }

    /// <summary>The variance adaptor rounds the durations it predicts, and those decide how many frames follow.</summary>
    internal override bool ChoosesNextStepWhilePredicting => Layers.Any(layer => layer is VarianceAdaptorLayer<T>);

    /// <inheritdoc />
    /// <remarks>An unconditioned model runs its layers front to back (the adaptor uses its own predictions). A model
    /// with acoustic conditioning runs the encoder, adds its inference-time conditions, and runs the adaptor and the
    /// conditioned decoder.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        SetTrainingMode(false);
        if (!HasAcousticConditioning)
        {
            var x = input;
            foreach (var layer in Layers)
                x = layer.Forward(x);
            return x;
        }

        var conditioned = EncodeForInference(input);
        var adapted = VarianceAdaptor.Forward(conditioned.Hidden);
        return RunDecoderLayers(adapted, conditioned.DecoderCondition);
    }

    /// <summary>
    /// Whether the model adds acoustic conditions to the phoneme hidden sequence and conditions its decoder
    /// (AdaSpeech), which <see cref="ConditionForTraining"/> and <see cref="ConditionForInference"/> supply.
    /// </summary>
    protected virtual bool HasAcousticConditioning => false;

    /// <summary>
    /// Adds the training-time acoustic conditions to the phoneme hidden sequence, from the utterance's own recording.
    /// </summary>
    /// <param name="hidden">Phoneme encoder output.</param>
    /// <param name="sample">The utterance.</param>
    /// <param name="mel">Its target mel spectrogram, <c>[frames, melChannels]</c>.</param>
    /// <param name="durations">Frames per phoneme.</param>
    /// <returns>The conditioned hidden sequence, the decoder's condition, and any auxiliary loss the paper adds.</returns>
    protected virtual AcousticConditioning<T> ConditionForTraining(
        Tensor<T> hidden, TtsTrainingSample<T> sample, Tensor<T> mel, int[] durations)
        => new(hidden, null, null);

    /// <summary>
    /// The phoneme hidden sequence and its conditions in training: by default the encoder layers, then
    /// <see cref="ConditionForTraining"/>. A model whose condition enters the encoder itself (PromptTTS prepends its
    /// style representation to every encoder block) runs its encoder here.
    /// </summary>
    protected virtual AcousticConditioning<T> EncodeForTraining(Tensor<T> tokens, TtsTrainingSample<T> sample, Tensor<T> mel,
        int[] durations)
        => ConditionForTraining(RunEncoder(tokens), sample, mel, durations);

    /// <summary>The phoneme hidden sequence and its conditions at inference: by default the encoder layers, then
    /// <see cref="ConditionForInference"/>.</summary>
    protected virtual AcousticConditioning<T> EncodeForInference(Tensor<T> input) => ConditionForInference(RunEncoder(input));

    /// <summary>Adds the inference-time acoustic conditions (from <see cref="TtsModelBase{T}.Voice"/> and the
    /// model's own predictors) to the phoneme hidden sequence.</summary>
    protected virtual AcousticConditioning<T> ConditionForInference(Tensor<T> hidden) => new(hidden, null, null);

    /// <summary>
    /// Runs the decoder layers after the adaptor, passing <paramref name="condition"/> to every layer that takes a
    /// second input (conditional layer normalization).
    /// </summary>
    protected Tensor<T> RunDecoderLayers(Tensor<T> expanded, Tensor<T>? condition)
    {
        var x = expanded;
        for (int i = EncoderLayerCount + 1; i < Layers.Count; i++)
        {
            var layer = Layers[i];
            if (layer is LayerBase<T> { RequiresMultipleInputs: true } conditioned)
                x = conditioned.Forward(x, condition ?? throw new InvalidOperationException(
                    $"Decoder layer {i} ({layer.GetType().Name}) is conditioned, but no condition was supplied."));
            else
                x = layer.Forward(x);
        }
        return x;
    }

    /// <inheritdoc />
    protected override T TrainOnSample(TtsTrainingSample<T> sample)
    {
        ThrowIfDisposed();
        if (IsOnnxMode)
            throw new NotSupportedException("Training is not supported in ONNX mode.");
        var (tokens, mel, objective) = BuildObjective(sample);
        return TrainWithCustomObjective(tokens, mel, objective, TrainingOptimizer);
    }

    /// <inheritdoc />
    /// <remarks>The teacher-forced objective that <see cref="TtsModelBase{T}.Train(TtsTrainingSample{T})"/> minimizes,
    /// evaluated with dropout off and without updating any weight.</remarks>
    public override T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        ThrowIfDisposed();
        var (tokens, mel, objective) = BuildObjective(sample);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            return objective(tokens, mel)[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// Builds the paper objective for one utterance: targets derived from the sample, and a function of the tokens and
    /// mel that runs the teacher-forced forward and returns the summed loss.
    /// </summary>
    private (Tensor<T> Tokens, Tensor<T> Mel, Func<Tensor<T>, Tensor<T>, Tensor<T>> Objective) BuildObjective(
        TtsTrainingSample<T> sample)
    {
        Validation.Guard.NotNull(sample);
        var durations = sample.Durations ?? throw new ArgumentException(
            $"{GetType().Name} trains on per-token durations from a forced alignment; set Durations.", nameof(sample));
        var adaptor = VarianceAdaptor;
        var targets = DeriveAcousticTargets(sample);
        int frames = targets.MelFrames;
        if (durations.Sum() != frames)
            throw new ArgumentException(
                $"The durations sum to {durations.Sum()} frames but the mel spectrogram has {frames}.", nameof(sample));

        Tensor<T>? continuousF0 = null;
        Tensor<T>? pitchTarget = null, statisticsTarget = null, energyTarget = null;
        if (adaptor.UsePitch)
        {
            var pitch = targets.Pitch ?? throw new ArgumentException(
                $"{GetType().Name} trains on frame pitch: supply the recording or Pitch.", nameof(sample));
            // FastSpeech 2 App. C.2: fill unvoiced frames, log, normalize per utterance, 10-scale CWT.
            var (_, contLogF0) = PitchWaveletTransform.ContinuousLogF0(pitch);
            T mean = Engine.TensorMean(contLogF0);
            var centred = Engine.TensorSubtractScalar(contLogF0, mean);
            T std = NumOps.Sqrt(Engine.TensorMean(Engine.TensorMultiply(centred, centred)));
            var normalized = NumOps.GreaterThan(std, NumOps.Zero)
                ? Engine.TensorDivideScalar(centred, std)
                : new Tensor<T>(new[] { contLogF0.Length });
            pitchTarget = PitchWaveletTransform.Forward(normalized);                       // [frames, scales]
            continuousF0 = Engine.TensorExp(contLogF0);
            statisticsTarget = new Tensor<T>(new[] { mean, std }, new[] { 2 });
        }
        if (adaptor.UseEnergy)
        {
            var energy = targets.Energy ?? throw new ArgumentException(
                $"{GetType().Name} trains on frame energy: supply the recording or Energy.", nameof(sample));
            energyTarget = energy.Rank == 1 ? energy : Engine.Reshape(energy, new[] { energy.Length });
        }

        var adaptorTargets = new VarianceTargets<T> { Durations = durations, Pitch = continuousF0, Energy = energyTarget };
        var logDurationTarget = Engine.TensorLog(Engine.TensorAddScalar(
            new Tensor<int>(durations, new[] { durations.Length }).Cast<T>(), NumOps.One));

        Tensor<T> Objective(Tensor<T> tokens, Tensor<T> mel)
        {
            if (!TrainsEncoderAndAdaptor)
            {
                Tensor<T> expanded, fixedLoss;
                Tensor<T>? decoderCondition;
                using (new NoGradScope<T>())
                {
                    var frozen = EncodeForTraining(tokens, sample, mel, durations);
                    var frozenAdapted = VarianceAdaptor.Adapt(frozen.Hidden, adaptorTargets);
                    expanded = DetachTensor(frozenAdapted.Expanded);
                    decoderCondition = frozen.DecoderCondition is null ? null : DetachTensor(frozen.DecoderCondition);
                    fixedLoss = DetachTensor(VarianceObjective(frozenAdapted, frozen.AuxiliaryLoss));
                }
                return Engine.TensorAdd(MelObjective(expanded, decoderCondition, mel), fixedLoss);
            }

            var conditioned = EncodeForTraining(tokens, sample, mel, durations);
            var adapted = VarianceAdaptor.Adapt(conditioned.Hidden, adaptorTargets);
            return Engine.TensorAdd(MelObjective(adapted.Expanded, conditioned.DecoderCondition, mel),
                VarianceObjective(adapted, conditioned.AuxiliaryLoss));
        }

        // The duration, pitch and energy losses, and the model's auxiliary loss if it has one.
        Tensor<T> VarianceObjective(VarianceAdaptation<T> adapted, Tensor<T>? auxiliary)
        {
            var variance = MeanSquaredError(adapted.LogDuration, logDurationTarget);
            if (adapted.PitchSpectrogram is not null && adapted.PitchStatistics is not null && pitchTarget is not null && statisticsTarget is not null)
            {
                variance = Engine.TensorAdd(variance, MeanSquaredError(adapted.PitchSpectrogram, pitchTarget));
                variance = Engine.TensorAdd(variance, MeanSquaredError(adapted.PitchStatistics, statisticsTarget));
            }
            if (adapted.Energy is not null && energyTarget is not null)
                variance = Engine.TensorAdd(variance, MeanSquaredError(adapted.Energy, energyTarget));
            var weighted = VarianceLossWeight == 1.0
                ? variance
                : Engine.TensorMultiplyScalar(variance, NumOps.FromDouble(VarianceLossWeight));
            return auxiliary is null ? weighted : Engine.TensorAdd(auxiliary, weighted);
        }

        return (sample.Tokens, targets.Mel, Objective);
    }

    /// <summary>Mean absolute error over every element.</summary>
    protected Tensor<T> MeanAbsoluteError(Tensor<T> prediction, Tensor<T> target)
    {
        var targetReshaped = prediction._shape.SequenceEqual(target._shape) ? target : Engine.Reshape(target, prediction._shape);
        var diff = Engine.TensorAbs(Engine.TensorSubtract(prediction, targetReshaped));
        return Engine.ReduceMean(diff, Enumerable.Range(0, diff.Rank).ToArray(), keepDims: false);
    }

    /// <summary>Mean squared error over every element.</summary>
    protected Tensor<T> MeanSquaredError(Tensor<T> prediction, Tensor<T> target)
    {
        var targetReshaped = prediction._shape.SequenceEqual(target._shape) ? target : Engine.Reshape(target, prediction._shape);
        var diff = Engine.TensorSubtract(prediction, targetReshaped);
        var sq = Engine.TensorMultiply(diff, diff);
        return Engine.ReduceMean(sq, Enumerable.Range(0, sq.Rank).ToArray(), keepDims: false);
    }
}
