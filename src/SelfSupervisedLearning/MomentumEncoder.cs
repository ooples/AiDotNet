using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Momentum-updated encoder for self-supervised learning methods.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A momentum encoder is a copy of the main encoder that updates
/// more slowly using exponential moving average (EMA). This provides stable, consistent targets
/// during self-supervised training.</para>
///
/// <para><b>Update formula:</b></para>
/// <code>
/// θ_momentum = m * θ_momentum + (1 - m) * θ_main
/// </code>
/// <para>Where m is momentum (typically 0.99-0.9999).</para>
///
/// <para><b>Why slow updates?</b></para>
/// <list type="bullet">
/// <item>Provides stable targets that don't change rapidly</item>
/// <item>Prevents collapse in methods like BYOL</item>
/// <item>Ensures consistent embeddings in memory bank (MoCo)</item>
/// </list>
///
/// <para><b>Example usage:</b></para>
/// <code>
/// // Initialize with copy of main encoder
/// var momentumEncoder = new MomentumEncoder&lt;float&gt;(mainEncoder.Clone(), momentum: 0.999);
///
/// // Training loop:
/// var targets = momentumEncoder.Encode(augmentedBatch2);  // Get targets
/// // ... compute loss with main encoder output ...
/// momentumEncoder.UpdateFromMainEncoder(mainEncoder);  // EMA update
/// </code>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Momentum Contrast for Unsupervised Visual Representation Learning", "https://arxiv.org/abs/1911.05722", Year = 2020, Authors = "Kaiming He, Haoqi Fan, Yuxin Wu, Saining Xie, Ross Girshick")]
public class MomentumEncoder<T> : IMomentumEncoder<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<(Type, Type), bool> ChunkEligibility = new();

    private readonly INeuralNetwork<T> _encoder;
    private double _momentum;

    /// <inheritdoc />
    public double Momentum => _momentum;

    /// <inheritdoc />
    public INeuralNetwork<T> Encoder => _encoder;

    /// <inheritdoc />
    public long ParameterCount => _encoder.ParameterCount;

    /// <summary>
    /// Initializes a new instance of the MomentumEncoder class.
    /// </summary>
    /// <param name="encoder">The encoder network (should be a copy/clone of the main encoder).</param>
    /// <param name="momentum">Initial momentum coefficient (0-1, typically 0.99-0.9999).</param>
    public MomentumEncoder(INeuralNetwork<T> encoder, double momentum = 0.999)
    {
        Guard.NotNull(encoder);
        _encoder = encoder;

        if (momentum < 0 || momentum > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(momentum), "Momentum must be between 0 and 1");
        }

        _momentum = momentum;

        // Set to evaluation mode by default (no dropout, etc.)
        _encoder.SetTrainingMode(false);
    }

    /// <inheritdoc />
    public Tensor<T> Encode(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        // Always use evaluation mode for momentum encoder
        _encoder.SetTrainingMode(false);

        // Forward pass without storing gradients
        return _encoder.Predict(input);
    }

    /// <summary>
    /// The encoder's output inside a training step: dropout stays off, and batch normalization uses the statistics of
    /// this batch and moves its own running averages.
    /// </summary>
    /// <remarks>
    /// <para>
    /// That is what the authors' code does for every method with such an encoder. BYOL runs its target with
    /// <c>is_training=True</c> on a state of its own (byol_experiment.py, <c>target_state</c>); MoCo v3
    /// (moco/builder.py), DINO (main_dino.py) and iBOT (main_ibot.py) average <c>parameters()</c> only and never put the
    /// momentum network in evaluation mode, and MoCo (arXiv:1911.05722, Sec. 3.3) normalizes the keys with their own
    /// batches. None of them averages the running mean and variance of the online encoder.
    /// </para>
    /// <para>
    /// The running averages of this copy used to stay at their initial 0 and 1, so <see cref="Encode"/> compared the
    /// online encoder with a target that did not normalize at all.
    /// </para>
    /// </remarks>
    internal Tensor<T> EncodeForTrainingStep(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (_encoder is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network) return Encode(input);

        var norms = new List<AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer<T>>();
        CollectBatchNorms(network.LayersReadOnly, norms);
        if (norms.Count == 0) return Encode(input);

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        network.SetTrainingMode(false);
        foreach (var norm in norms) norm.SetTrainingMode(true);
        try
        {
            return network.ForwardForTraining(input);
        }
        finally
        {
            network.SetTrainingMode(false);
        }
    }

    private static void CollectBatchNorms(
        IReadOnlyList<ILayer<T>> layers, List<AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer<T>> found)
    {
        foreach (var layer in layers)
        {
            if (layer is AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer<T> norm)
            {
                if (!found.Contains(norm)) found.Add(norm);
            }
            else
            {
                CollectBatchNorms(layer.GetSubLayers(), found);
            }
        }
    }

    /// <inheritdoc />
    public void UpdateFromMainEncoder(INeuralNetwork<T> mainEncoder)
    {
        if (mainEncoder is null) throw new ArgumentNullException(nameof(mainEncoder));

        if (TryUpdateFromChunks(mainEncoder, _momentum)) return;
        var mainParams = mainEncoder.GetParameters();
        UpdateFromParameters(mainParams);
    }

    /// <inheritdoc />
    public void UpdateFromParameters(Vector<T> mainEncoderParams)
    {
        if (mainEncoderParams is null) throw new ArgumentNullException(nameof(mainEncoderParams));

        var momentumParams = _encoder.GetParameters();

        if (mainEncoderParams.Length != momentumParams.Length)
        {
            throw new ArgumentException(
                $"Parameter count mismatch. Main: {mainEncoderParams.Length}, Momentum: {momentumParams.Length}",
                nameof(mainEncoderParams));
        }

        // EMA update: θ_momentum = m * θ_momentum + (1 - m) * θ_main
        var m = NumOps.FromDouble(_momentum);
        var oneMinusM = NumOps.FromDouble(1.0 - _momentum);

        // Detached, as master's fresh parameter array was
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var newParams = AiDotNetEngine.Current.TensorAdd(
            AiDotNetEngine.Current.TensorMultiplyScalar(momentumParams.AsTensor(), m),
            AiDotNetEngine.Current.TensorMultiplyScalar(mainEncoderParams.AsTensor(), oneMinusM));

        _encoder.UpdateParameters(newParams.AsVector());
    }

    /// <inheritdoc />
    public void SetMomentum(double momentum)
    {
        if (momentum < 0 || momentum > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(momentum), "Momentum must be between 0 and 1");
        }

        _momentum = momentum;
    }

    /// <inheritdoc />
    public void CopyFromMainEncoder(INeuralNetwork<T> mainEncoder)
    {
        if (mainEncoder is null) throw new ArgumentNullException(nameof(mainEncoder));

        if (TryUpdateFromChunks(mainEncoder, 0)) return;
        var mainParams = mainEncoder.GetParameters();
        _encoder.UpdateParameters(mainParams);
    }

    private bool TryUpdateFromChunks(INeuralNetwork<T> mainEncoder, double momentum)
    {
#if AIDN_LEGACY_TFM
        return false;
#else
        // Preserve custom UpdateParameters contracts rather than bypassing their side effects.
        var types = (mainEncoder.GetType(), _encoder.GetType());
        if (!ChunkEligibility.TryGetValue(types, out bool eligible))
        {
            eligible = types.Item2.GetMethod(nameof(INeuralNetwork<T>.UpdateParameters), new[] { typeof(Vector<T>) })?.DeclaringType
                == typeof(AiDotNet.NeuralNetworks.NeuralNetworkBase<T>)
                && AiDotNet.Models.Parameters.ParameterTransfer.UsesChunkContract(mainEncoder)
                && AiDotNet.Models.Parameters.ParameterTransfer.UsesChunkContract(_encoder);
            ChunkEligibility.TryAdd(types, eligible);
        }
        if (!eligible) return false;
        var from = mainEncoder.GetParameterChunks().ToArray();
        var to = _encoder.GetParameterChunks().ToArray();
        if (from.Length != to.Length) return false;
        for (int i = 0; i < to.Length; i++)
        {
            if (from[i].Rank != to[i].Rank) return false;
            for (int d = 0; d < to[i].Rank; d++)
                if (from[i].Shape[d] != to[i].Shape[d]) return false;
        }
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var engine = AiDotNetEngine.Current;
        var keep = NumOps.FromDouble(momentum);
        var take = NumOps.FromDouble(1 - momentum);
        var updated = momentum == 0
            ? AiDotNet.Training.TensorCheckpoint<T>.Capture(from)
            : to.Select((tensor, i) => engine.TensorAdd(
                engine.TensorMultiplyScalar(tensor, keep),
                engine.TensorMultiplyScalar(from[i], take))).ToArray();
        _encoder.SetParameterChunks(updated);
        return true;
#endif
    }

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        return _encoder.GetParameters();
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        _encoder.UpdateParameters(parameters);
    }

    /// <summary>
    /// Creates a momentum encoder from a main encoder by cloning.
    /// </summary>
    /// <typeparam name="TEncoder">The specific encoder type.</typeparam>
    /// <param name="mainEncoder">The main encoder to clone.</param>
    /// <param name="momentum">Initial momentum coefficient.</param>
    /// <param name="cloneFunc">Function to clone the encoder.</param>
    /// <returns>A new momentum encoder wrapping a cloned encoder.</returns>
    public static MomentumEncoder<T> Create<TEncoder>(
        TEncoder mainEncoder,
        double momentum,
        Func<TEncoder, TEncoder> cloneFunc) where TEncoder : INeuralNetwork<T>
    {
        if (mainEncoder is null) throw new ArgumentNullException(nameof(mainEncoder));
        if (cloneFunc is null) throw new ArgumentNullException(nameof(cloneFunc));

        var clonedEncoder = cloneFunc(mainEncoder);
        return new MomentumEncoder<T>(clonedEncoder, momentum);
    }

    /// <summary>
    /// Computes the scheduled momentum value based on training progress.
    /// </summary>
    /// <param name="baseMomentum">Starting momentum value.</param>
    /// <param name="finalMomentum">Final momentum value.</param>
    /// <param name="currentEpoch">Current training epoch.</param>
    /// <param name="totalEpochs">Total training epochs.</param>
    /// <returns>The scheduled momentum value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Some methods like BYOL schedule momentum to increase
    /// during training. This typically uses a cosine schedule from base to final momentum.</para>
    /// </remarks>
    public static double ScheduleMomentum(
        double baseMomentum,
        double finalMomentum,
        int currentEpoch,
        int totalEpochs)
    {
        if (totalEpochs <= 0) return finalMomentum;

        // Cosine schedule from base to final
        var progress = Math.Min(1.0, (double)currentEpoch / totalEpochs);
        var cosineProgress = (1.0 - Math.Cos(Math.PI * progress)) / 2.0;

        return baseMomentum + (finalMomentum - baseMomentum) * cosineProgress;
    }
}
