using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Results;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.UncertaintyQuantification.Interfaces;
using AiDotNet.UncertaintyQuantification.Layers;

namespace AiDotNet.UncertaintyQuantification.BayesianNeuralNetworks;

/// <summary>
/// Implements Monte Carlo Dropout for uncertainty estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> MC Dropout is the simplest way to add uncertainty estimation to existing neural networks.
///
/// The idea is straightforward:
/// 1. Add dropout layers to your network
/// 2. Keep dropout active even during prediction (normally it's turned off)
/// 3. Run multiple predictions with different random dropout patterns
/// 4. The variation in predictions tells you the uncertainty
///
/// This is much easier than full Bayesian neural networks but still provides useful uncertainty estimates.
/// It's like getting a second (and third, and fourth...) opinion from slightly different versions of your model.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputTensor = Tensor&lt;float&gt;.CreateRandom(2, 4);
/// // Create an MC Dropout network for uncertainty-aware predictions
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 10, outputSize: 1);
/// // Add MCDropoutLayer instances to the architecture for stochastic inference
/// var mcDropout = new MCDropoutNeuralNetwork&lt;float&gt;(architecture, options: new MCDropoutNeuralNetworkOptions { NumSamples = 50 });
/// var result = mcDropout.PredictWithUncertainty(inputTensor);
/// // result.Mean = average prediction, result.Variance = epistemic uncertainty
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning", "https://arxiv.org/abs/1506.02142")]
public class MCDropoutNeuralNetwork<T> : NeuralNetwork<T>, IUncertaintyEstimator<T>, NeuralNetworkBase<T>.IInternalStateRegistrant
{
    /// <summary>The options this network was built with; a clone rebuilds from them.</summary>
    private readonly MCDropoutNeuralNetworkOptions? _options;

    /// <summary>
    /// The seed the Monte Carlo samples restart from on every prediction, so a seeded network predicts the same mean
    /// and spread for the same input; null when the network was built without a seed (fresh samples every call).
    /// </summary>
    private int? _samplingSeed;

    void NeuralNetworkBase<T>.IInternalStateRegistrant.RegisterInternalState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        // Use DeclareString without ResetWhenAbsent so loading a pre-change checkpoint (lacking the key)
        // preserves the constructor-configured _samplingSeed instead of clearing it to null.
        state.DeclareString(
            "MCDropoutNeuralNetwork._samplingSeed",
            () => _samplingSeed.HasValue
                ? _samplingSeed.Value.ToString(System.Globalization.CultureInfo.InvariantCulture)
                : "null",
            value =>
            {
                if (string.Equals(value, "null", StringComparison.Ordinal))
                    _samplingSeed = null;
                else if (int.TryParse(value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int parsed))
                    _samplingSeed = parsed;
            });
    }

    /// <summary>
    /// Each Predict frees its intermediates as it ends when no layer keeps a result between calls, as
    /// <see cref="NeuralNetwork{T}"/> does. The Monte Carlo passes then reuse one pass's buffers instead of allocating
    /// every pass's activations and masks afresh (#1622); the running mean is detached from them. Only this exact
    /// type opts in: a derived model may keep a result itself.
    /// </summary>
    protected override bool ReleasesInferenceIntermediates =>
        GetType() == typeof(MCDropoutNeuralNetwork<T>) && LayersKeepNoResultsBetweenCalls();

    /// <summary>
    /// Initializes a new instance of the MCDropoutNeuralNetwork class.
    /// </summary>
    /// <param name="architecture">The network architecture. Without custom layers the network is the default
    /// multilayer perceptron for it; with custom layers those layers are used.</param>
    /// <param name="options">The sample count, dropout rate, gradient clipping threshold, seed and the number of
    /// leading layers left deterministic.</param>
    /// <remarks>
    /// <para>
    /// Gal and Ghahramani (2016) apply dropout before every weight layer and keep it on at test time. Unless the
    /// layers already hold <see cref="MCDropoutLayer{T}"/> instances, the network inserts one at
    /// <see cref="MCDropoutNeuralNetworkOptions.DropoutRate"/> after every activation that a weight layer follows.
    /// When <see cref="MCDropoutNeuralNetworkOptions.EncoderLayerCount"/> is set, the first that many layers form a
    /// deterministic encoder and only the layers after it are sampled (the partial Bayesian network of Kendall et al.
    /// 2017, Bayesian SegNet).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The more samples you use, the better the uncertainty estimate, but prediction becomes
    /// slower. 50 samples is a good default that balances accuracy and speed.
    /// </para>
    /// </remarks>
    public MCDropoutNeuralNetwork(NeuralNetworkArchitecture<T> architecture,
        MCDropoutNeuralNetworkOptions? options = null)
        : base(architecture)
    {
        options ??= new MCDropoutNeuralNetworkOptions();
        options.Validate();

        _options = options;
        Options = _options;
        // The base constructor ran InitializeLayers before these options existed; build the layers now, so the
        // dropout rate, the encoder split and the seed reach them.
        InitializeLayers();
    }

    /// <summary>
    /// The gradient clipping threshold of <see cref="ModelHyperparameterOptions.MaxGradNorm"/>.
    /// </summary>
    public override double MaxGradNormValue => _options?.MaxGradNorm ?? base.MaxGradNormValue;

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        // Called first by the base constructor, before this network's options exist: the layers are built once they do.
        if (_options is null) return;

        // Monte Carlo dropout is a way of training and predicting with a network, not a network of its own (Gal and
        // Ghahramani 2016, section 3): the layers are NeuralNetwork's (the architecture's own, else the default
        // multilayer perceptron), with dropout layers inserted below. The architecture's own layers are counted before
        // Layers is touched, so a rejected model never claims them.
        int encoderEnd = _options.EncoderLayerCount ?? 0;
        if (Architecture.Layers is { Count: > 0 } custom && encoderEnd > custom.Count)
            throw new ArgumentOutOfRangeException(nameof(Options),
                $"EncoderLayerCount is {encoderEnd}, but the network has only {custom.Count} layers.");
        Layers.Clear();
        base.InitializeLayers();
        var layers = Layers.ToList();
        Layers.Clear();

        if (encoderEnd > layers.Count)
            throw new ArgumentOutOfRangeException(nameof(Options),
                $"EncoderLayerCount is {encoderEnd}, but the network has only {layers.Count} layers.");

        if (!layers.OfType<MCDropoutLayer<T>>().Any())
        {
            for (int i = layers.Count - 1; i >= encoderEnd; i--)
            {
                bool weightLayerFollows = false;
                for (int j = i + 1; j < layers.Count && !weightLayerFollows; j++)
                    weightLayerFollows = layers[j] is not ActivationLayer<T> && layers[j].SupportsTraining;
                if (layers[i] is ActivationLayer<T> && weightLayerFollows)
                    layers.Insert(i + 1, new MCDropoutLayer<T>(_options.DropoutRate, mcMode: false,
                        randomSeed: LayerInitializationSeedScope.NextSeedOrNull()));
            }
        }

        _samplingSeed = _options.Seed ?? LayerInitializationSeedScope.NextSeedOrNull();
        Layers.AddRange(layers);
        SetSamplingMode(false);
    }

    /// <summary>
    /// The predictive mean of <see cref="MCDropoutNeuralNetworkOptions.NumSamples"/> passes with dropout on, the
    /// Monte Carlo estimate of Gal and Ghahramani (2016, eq. 8); a network with no dropout layers predicts once.
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var dropoutLayers = SampledDropoutLayers();
        if (dropoutLayers.Count == 0)
        {
            SetSamplingMode(false);
            return base.PredictCore(input);
        }

        // Only the mean is needed here, so each pass is added into one running sum while it is still in its pass
        // arena, instead of copying every pass out and stacking all of them for a reduction (#1622: that kept
        // NumSamples output copies plus a [NumSamples, ...] stack alive per Predict). The mean is the same sum over
        // the same samples divided by their count.
        int samples = _options?.NumSamples ?? 1;
        Tensor<T>? sum = null;
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        SetSamplingMode(true);
        try
        {
            for (int i = 0; i < samples; i++)
            {
                try
                {
                    sum = AccumulateSample(input, dropoutLayers, i, sum);
                }
                catch (Exception ex) when (IsGpuTransientFailure(ex))
                {
                    // As in SamplePredictions: redraw the same sample on CPU. The running sum is only written after
                    // a pass completes, so a pass that faulted has added nothing.
                    sum = AccumulateSample(input, dropoutLayers, i, sum);
                }
            }
        }
        finally
        {
            SetSamplingMode(false);
            SetTrainingMode(wasTraining);
        }

        return sum is null
            ? base.PredictCore(input)
            : Engine.TensorDivideScalar(sum, NumOps.FromDouble(samples));
    }

    /// <summary>
    /// Runs sample <paramref name="index"/> and adds it to <paramref name="sum"/>; the first sample becomes the sum,
    /// copied out of its pass arena.
    /// </summary>
    private Tensor<T> AccumulateSample(Tensor<T> input, List<MCDropoutLayer<T>> dropoutLayers, int index,
        Tensor<T>? sum)
    {
        using var passArena = AiDotNet.Tensors.Helpers.TensorArena.Create(poolWhenNested: ReleasesPredictResults);
        var current = ForwardSample(input, dropoutLayers, index);
        if (sum is null)
            return DetachFromArena(current);
        Engine.TensorAddInPlace(sum, current);
        return sum;
    }

    /// <summary>
    /// Predicts output with uncertainty estimates using MC dropout.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>A prediction result augmented with uncertainty information.</returns>
    public UncertaintyPredictionResult<T, Tensor<T>> PredictWithUncertainty(Tensor<T> input)
    {
        var predictions = SamplePredictions(input);

        // Compute mean and variance
        var mean = ComputeMean(predictions);
        var variance = ComputeVariance(predictions, mean);

        var metrics = PredictiveSampleStatistics<T>.Metrics(predictions, mean);
        return new UncertaintyPredictionResult<T, Tensor<T>>(
            methodUsed: UncertaintyQuantificationMethod.MonteCarloDropout,
            prediction: mean,
            variance: variance,
            metrics: metrics);
    }

    /// <summary>
    /// Draws one prediction per dropout mask with Monte Carlo mode on (Gal and Ghahramani 2016).
    /// </summary>
    private List<Tensor<T>> SamplePredictions(Tensor<T> input)
        => SamplePredictions(input, _options?.NumSamples ?? 1);

    /// <summary>
    /// Draws <paramref name="samples"/> predictions, one per dropout mask, sampling only the dropout layers past the
    /// deterministic encoder (used by the Bayesian active-learning acquisitions).
    /// </summary>
    internal List<Tensor<T>> SamplePredictions(Tensor<T> input, int samples)
    {
        var predictions = new List<Tensor<T>>(samples);
        var dropoutLayers = SampledDropoutLayers();
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        SetSamplingMode(true);

        try
        {
            for (int i = 0; i < samples; i++)
            {
                Tensor<T> sample;
                try
                {
                    sample = SampleOnce(input, dropoutLayers, i);
                }
                catch (Exception ex) when (IsGpuTransientFailure(ex))
                {
                    // A sticky GPU fault tripped the circuit breaker (the engine is now CPU): redraw the same sample on
                    // CPU, as NeuralNetwork's PredictCore retries its forward.
                    sample = SampleOnce(input, dropoutLayers, i);
                }

                predictions.Add(sample);
            }
        }
        finally
        {
            SetSamplingMode(false);
            SetTrainingMode(wasTraining);
        }

        return predictions;
    }

    /// <summary>
    /// Estimates aleatoric uncertainty.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>The aleatoric uncertainty estimate.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> MC Dropout primarily captures epistemic uncertainty.
    /// For class-probability outputs this returns the expected Bernoulli variance E_s[p_s (1 - p_s)] over the
    /// dropout samples (Kwon et al. 2020). For other outputs it is zero: aleatoric uncertainty would require
    /// the network to explicitly model output variance (Kendall and Gal 2017).
    /// A single sigmoid output ([batch, 1]) has the same shape as a regression output and is treated as one
    /// (zero aleatoric part); output the two-class distribution [1 - p, p] to get the Bernoulli terms.
    /// </remarks>
    public Tensor<T> EstimateAleatoricUncertainty(Tensor<T> input)
    {
        var predictions = SamplePredictions(input);
        var mean = ComputeMean(predictions);
        // Expected Bernoulli variance E_s[p_s (1 - p_s)] for class-probability outputs (Kwon et al. 2020);
        // zero for other outputs, since the network predicts no noise variance (Kendall and Gal 2017).
        return PredictiveSampleStatistics<T>.AleatoricVariance(predictions, mean);
    }

    /// <summary>
    /// Estimates epistemic uncertainty.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>The epistemic uncertainty estimate.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> MC Dropout excels at capturing epistemic uncertainty,
    /// which represents the model's lack of knowledge about the correct prediction.
    /// </remarks>
    public Tensor<T> EstimateEpistemicUncertainty(Tensor<T> input)
    {
        var predictions = SamplePredictions(input);
        var mean = ComputeMean(predictions);
        // Variance of the sampled predictions around their mean (Kendall and Gal 2017; Kwon et al. 2020).
        return ComputeVariance(predictions, mean);
    }

    /// <summary>
    /// Enables or disables Monte Carlo mode for all MC dropout layers.
    /// </summary>
    /// <summary>
    /// Sets Monte Carlo mode on the sampled dropout layers and clears it on the encoder's, whatever mode a layer was
    /// built with, so the encoder stays deterministic.
    /// </summary>
    private void SetSamplingMode(bool sampling)
    {
        int encoderEnd = _options?.EncoderLayerCount ?? 0;
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is MCDropoutLayer<T> dropout) dropout.MonteCarloMode = sampling && i >= encoderEnd;
        }
    }

    /// <summary>
    /// The dropout layers sampled at prediction: those at or after
    /// <see cref="MCDropoutNeuralNetworkOptions.EncoderLayerCount"/>, so the encoder stays deterministic whether its
    /// dropout layers were inserted here or came with the architecture's own layers.
    /// </summary>
    private List<MCDropoutLayer<T>> SampledDropoutLayers()
    {
        int encoderEnd = _options?.EncoderLayerCount ?? 0;
        var sampled = new List<MCDropoutLayer<T>>();
        for (int i = encoderEnd; i < Layers.Count; i++)
        {
            if (Layers[i] is MCDropoutLayer<T> dropout) sampled.Add(dropout);
        }

        return sampled;
    }

    /// <summary>
    /// One pass with dropout on. A seeded network restarts sample <paramref name="index"/> from the seed, so equal
    /// inputs give equal estimates and a retried sample draws the same masks.
    /// </summary>
    private Tensor<T> SampleOnce(Tensor<T> input, List<MCDropoutLayer<T>> dropoutLayers, int index)
    {
        // The layers run directly: a compiled replay of one pass would repeat its dropout masks. The result is copied,
        // since a layer can return a buffer it reuses on the next pass, which would overwrite earlier samples. Each pass
        // gets its own arena, as each Predict call did, so its scratch is released after the copy instead of piling up
        // in the enclosing Predict's arena for every sample.
        using var passArena = AiDotNet.Tensors.Helpers.TensorArena.Create(poolWhenNested: ReleasesPredictResults);
        return DetachFromArena(ForwardSample(input, dropoutLayers, index));
    }

    /// <summary>
    /// The forward pass of sample <paramref name="index"/>, in the caller's arena. A seeded network restarts the
    /// sample's dropout layers from the seed first.
    /// </summary>
    private Tensor<T> ForwardSample(Tensor<T> input, List<MCDropoutLayer<T>> dropoutLayers, int index)
    {
        if (_samplingSeed is int seed)
        {
            for (int l = 0; l < dropoutLayers.Count; l++)
                dropoutLayers[l].ResetRng(unchecked(seed + (index + 1) * 10007 + (l + 1) * 1009));
        }

        var current = input;
        foreach (var layer in Layers)
            current = layer.Forward(current);
        return current;
    }

    /// <summary>
    /// Computes the mean of multiple predictions.
    /// </summary>
    private static Tensor<T> ComputeMean(List<Tensor<T>> predictions)
        => PredictiveSampleStatistics<T>.Mean(predictions);

    /// <summary>
    /// Computes the variance of multiple predictions.
    /// </summary>
    private static Tensor<T> ComputeVariance(List<Tensor<T>> predictions, Tensor<T> mean)
        => PredictiveSampleStatistics<T>.Variance(predictions, mean);
}
