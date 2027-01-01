using AiDotNet.Attributes;
using System.Threading;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Training;

namespace AiDotNet.UncertaintyQuantification.Layers;

/// <summary>
/// Implements Monte Carlo Dropout layer for uncertainty estimation in neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Monte Carlo Dropout is a simple yet powerful technique for estimating uncertainty.
///
/// Unlike regular dropout which is only active during training, MC Dropout keeps dropout active
/// during prediction as well. By running multiple predictions with different random dropout masks,
/// we get a distribution of predictions. The spread of this distribution tells us how uncertain
/// the model is.
///
/// Think of it like asking multiple slightly different versions of the same expert for their opinion.
/// If they all agree, you can be confident. If they disagree widely, there's high uncertainty.
///
/// This is particularly useful for:
/// - Detecting out-of-distribution samples
/// - Active learning (selecting which data to label next)
/// - Safety-critical applications (knowing when to defer to a human expert)
/// </para>
/// </remarks>
// Value-only: zeroes elements at inference too (that is the point - it samples), never resizes.
[AiDotNet.Attributes.ElementWiseShape(
    Note = "Dropout kept active at inference for MC sampling; shape untouched at any rank.")]
[AutoParameters]
public partial class MCDropoutLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly double _dropoutRate;
    private readonly T _scale;
    private readonly int? _initialSeed;
    private readonly ThreadLocal<Random> _rng;

    // The number of training masks drawn since the last reset.
    private ulong _trainingDraws;

    /// <inheritdoc />
    /// <remarks>
    /// The training-mask counter, so a checkpoint resumes the mask sequence and each data-parallel rank's stream draws
    /// its own masks, as for <see cref="AiDotNet.NeuralNetworks.Layers.DropoutLayer{T}"/>.
    /// </remarks>
    internal override long? StochasticDrawCounter
    {
        get => unchecked((long)_trainingDraws);
        set => _trainingDraws = unchecked((ulong)(value ?? 0L));
    }
    private bool _mcMode; // Monte Carlo mode - always apply dropout

    /// <summary>
    /// Gets or sets whether Monte Carlo mode is enabled (applies dropout during inference).
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> When MC mode is on, dropout is applied even during prediction,
    /// allowing you to estimate uncertainty by running multiple forward passes.
    /// </remarks>
    public bool MonteCarloMode
    {
        get => _mcMode;
        set => _mcMode = value;
    }

    /// <summary>
    /// Gets a value indicating whether this layer supports training mode.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Initializes a new instance of the MCDropoutLayer class.
    /// </summary>
    /// <param name="dropoutRate">The probability of dropping out a neuron (between 0 and 1).</param>
    /// <param name="mcMode">Whether to enable Monte Carlo mode by default.</param>
    /// <exception cref="ArgumentException">Thrown when dropout rate is not between 0 and 1.</exception>
    public MCDropoutLayer(double dropoutRate = 0.5, bool mcMode = false, int? randomSeed = null)
        : base(Array.Empty<int>(), [])
    {
        if (dropoutRate < 0 || dropoutRate >= 1)
            throw new ArgumentException("Dropout rate must be between 0 and 1", nameof(dropoutRate));

        _scale = NumOps.FromDouble(1.0 / (1.0 - dropoutRate));
        _dropoutRate = dropoutRate;
        _mcMode = mcMode;
        _initialSeed = randomSeed;
        _rng = new ThreadLocal<Random>(() =>
        {
            if (_initialSeed.HasValue)
            {
                return RandomHelper.CreateSeededRandom(unchecked(_initialSeed.Value + Thread.CurrentThread.ManagedThreadId));
            }

            return RandomHelper.CreateSecureRandom();
        });
    }

    internal void ResetRng(int seed)
    {
        _rng.Value = RandomHelper.CreateSeededRandom(seed);
    }

    /// <summary>
    /// Performs the forward pass of the MC dropout layer.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>The output tensor with dropout applied if in training or MC mode.</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Apply dropout if in training mode OR Monte Carlo mode
        if (!IsTrainingMode && !_mcMode)
            return input;

        // Inverted dropout (Srivastava et al. 2014; Gal and Ghahramani 2016): keep each unit with
        // probability 1 - p and scale kept units by 1 / (1 - p). The mask is drawn by the engine, seeded
        // from the layer's generator so a seeded layer stays reproducible, and applied with an engine
        // multiply so training gradients flow through the layer (the old element loop built a fresh
        // tensor and cut the tape).
        //
        // A training step draws its mask from the layer's seed and a step counter, as DropoutLayer does, so two
        // trainings at one seed draw the same masks on any thread. A Monte Carlo sample draws from the generator,
        // which ResetRng sets per sample when the caller wants a reproducible set of samples.
        if (IsTrainingMode)
        {
            // A forward that is not a training step (sizing lazy layers before a compiled trace) builds the mask from
            // the current counter without advancing it, so the next real step draws the mask the eager tape would.
            ulong counter = CompiledStepRandom<T>.InNonStepForward
                ? _trainingDraws
                : CompiledStepRandom<T>.StepCounter(AdvanceTrainingDraws);
            var trainingMask = Engine.TensorDropoutMask<T>(input._shape, NumOps.FromDouble(_dropoutRate), _scale,
                TrainingMaskSeed(counter));
            // A compiled training plan captures the mask by reference: every replay refills it in place from the
            // advancing counter, as DropoutLayer's mask is, instead of replaying the traced step's mask forever.
            CompiledStepRandom<T>.RecordCustom(trainingMask, RefreshTrainingMask, onDevice: true);
            return Engine.TensorMultiply(input, trainingMask);
        }

        // The mask is not copied out to a vector: nothing reads it back (the tape holds the multiply's operands for
        // the backward pass), and a Monte Carlo prediction draws NumSamples masks per call (#1622).
        // Draw one per-pass realization across the feature dimensions and broadcast across batch axis 0 so each
        // sample in a batch sees the exact same sampled network realization as when predicted alone.
        int sampleSeed = NextSampleSeed();
        Tensor<T> mask;
        if (input.Rank >= 2 && input._shape[0] > 1)
        {
            var singleShape = (int[])input._shape.Clone();
            singleShape[0] = 1;
            var singleMask = Engine.TensorDropoutMask<T>(singleShape, NumOps.FromDouble(_dropoutRate), _scale, sampleSeed);
            var tileFactors = new int[input.Rank];
            tileFactors[0] = input._shape[0];
            for (int d = 1; d < tileFactors.Length; d++) tileFactors[d] = 1;
            mask = Engine.TensorTile(singleMask, tileFactors);
        }
        else
        {
            mask = Engine.TensorDropoutMask<T>(input._shape, NumOps.FromDouble(_dropoutRate), _scale, sampleSeed);
        }
        return Engine.TensorMultiply(input, mask);
    }

    /// <summary>
    /// Its forward reads only its input and a freshly drawn mask, and keeps neither, so an inference call may free its
    /// intermediates as it returns. Only this exact type has been checked: a derived layer may keep more.
    /// </summary>
    protected internal override bool KeepsResultsBetweenCalls => GetType() != typeof(MCDropoutLayer<T>);

    private ulong AdvanceTrainingDraws() => unchecked(_trainingDraws++);

    private int NextSampleSeed()
    {
        var rng = _rng.Value ?? throw new InvalidOperationException("Value has not been initialized.");
        return rng.Next();
    }

    // The seed of training draw counter: the layer's seed mixed with the counter, else (an unseeded layer) the generator.
    private int TrainingMaskSeed(ulong counter) => TrainingDrawSeed(counter) ?? NextSampleSeed();

    /// <summary>
    /// Refills a training mask a compiled plan captured, in place, with the next training draw, so each replay trains
    /// on a fresh mask without replacing the tensor reference embedded in the plan.
    /// </summary>
    private void RefreshTrainingMask(Tensor<T> targetMask)
    {
        if (!IsTrainingMode || targetMask.Length == 0)
            return;

        // Through StepCounter, so a fused session that may still undo this replay keeps the counter it took.
        ulong counter = CompiledStepRandom<T>.StepCounter(AdvanceTrainingDraws);
        using var refreshed = Engine.TensorDropoutMask<T>(targetMask._shape, NumOps.FromDouble(_dropoutRate), _scale,
            TrainingMaskSeed(counter));
        if (refreshed.Length != targetMask.Length)
            throw new InvalidOperationException(
                $"Compiled dropout mask length changed from {targetMask.Length} to {refreshed.Length}.");
        Engine.TensorCopy(refreshed, targetMask);
    }

    /// <summary>
    /// Resets the internal state of the layer.
    /// </summary>
    public override void ResetState()
    {
        _trainingDraws = 0;
    }

    /// <summary>
    /// The seed of training draw <paramref name="counter"/>: the layer's seed (else the seed it was built with) mixed
    /// with the counter, or null for an unseeded layer.
    /// </summary>
    private int? TrainingDrawSeed(ulong counter)
    {
        if (StochasticDrawSeed(counter) is int seed) return seed;
        if (_initialSeed is not int initial) return null;
        return unchecked((int)(((uint)initial * 2654435761u) ^ (uint)counter));
    }
}
