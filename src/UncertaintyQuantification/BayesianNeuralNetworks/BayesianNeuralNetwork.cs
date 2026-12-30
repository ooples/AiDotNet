using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.UncertaintyQuantification.Layers;
using AiDotNet.UncertaintyQuantification.Interfaces;

namespace AiDotNet.UncertaintyQuantification.BayesianNeuralNetworks;

/// <summary>
/// Implements a Bayesian Neural Network that provides uncertainty estimates with predictions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A Bayesian Neural Network (BNN) is a neural network that can tell you
/// not just what it predicts, but also how uncertain it is about that prediction.
///
/// This is incredibly important for safety-critical applications like:
/// - Medical diagnosis: "This might be cancer, but I'm very uncertain - get a second opinion"
/// - Autonomous driving: "I'm not sure what that object is - proceed with caution"
/// - Financial predictions: "The market might go up, but there's high uncertainty"
///
/// The network achieves this by making multiple predictions with slightly different weights
/// (sampled from learned probability distributions) and analyzing how much these predictions vary.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputTensor = Tensor&lt;float&gt;.CreateRandom(2, 4);
/// // Create a Bayesian Neural Network with uncertainty estimation
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 10, outputSize: 1);
/// var bnn = new BayesianNeuralNetwork&lt;float&gt;(architecture, options: new BayesianNeuralNetworkOptions { NumSamples = 30 });
/// // Get prediction with uncertainty via multiple weight-sampled forward passes
/// var result = bnn.PredictWithUncertainty(inputTensor);
/// // result.Mean, result.Variance provide prediction and uncertainty
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Weight Uncertainty in Neural Networks", "https://arxiv.org/abs/1505.05424")]
public partial class BayesianNeuralNetwork<T> : NeuralNetwork<T>, IUncertaintyEstimator<T>
{
    /// <summary>The options this network was built with; a clone rebuilds from them.</summary>
    private readonly BayesianNeuralNetworkOptions? _options;

    /// <summary>
    /// The seed the posterior samples of a prediction restart from, so a seeded network predicts the same mean and
    /// spread for the same input; null when the network was built without a seed (fresh samples every call).
    /// </summary>
    private int? _samplingSeed;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Initializes a new instance of the BayesianNeuralNetwork class.
    /// </summary>
    /// <param name="architecture">The network architecture.</param>
    /// <remarks>
    /// <b>For Beginners:</b> The number of samples determines how many times we run the network
    /// with different weight samples to estimate uncertainty. More samples = better uncertainty
    /// estimates but slower inference. 30 is usually a good balance.
    /// </remarks>
    public BayesianNeuralNetwork(NeuralNetworkArchitecture<T> architecture,
        BayesianNeuralNetworkOptions? options = null)
        : base(architecture)
    {
        options ??= new BayesianNeuralNetworkOptions();
        options.Validate();

        _options = options;
        Options = _options;
        // The base constructor ran InitializeLayers before these options existed; build the layers now, so the
        // seed and the encoder split reach them.
        InitializeLayers();
    }

    /// <summary>
    /// The complexity cost of Bayes by Backprop: the KL divergence of the weight posterior from the prior, which the
    /// variational free energy adds to the data term (Blundell et al. 2015, eq. 2). The training loss is a mean over
    /// the batch, so the cost is divided by the batch's example count, the full-batch weighting of eq. 8 on the
    /// per-example scale. Each Bayesian layer produces its cost in its training forward; layers kept as point
    /// estimates (before EncoderLayerCount) carry no posterior and no cost. Within an accumulated step the cost is
    /// divided by the logical batch's example count, so splitting a batch into micro-batches keeps the objective.
    /// </summary>
    protected override Tensor<T>? ConsumeAuxiliaryTapeLoss()
    {
        Tensor<T>? total = null;
        // KL/N per example (Blundell et al. 2015, eq. 8: KL/M on each of M minibatches of a training set of N), so
        // every epoch carries the KL once whatever the batch size. N is the option, else the training set the fitting
        // optimizer batches (summed over the ranks of a data-parallel world), else the logical batch (each Train call
        // then is the training set).
        // Read again on every compiled replay of this step (TakeComplexityCost), so a cached plan divides by the current
        // logical batch rather than the one it was traced on.
        int? LogicalExamples() => _options?.TrainingSetSize ?? StepTrainingSetExamples ?? AccumulationLogicalBatchExamples;
        foreach (var layer in Layers)
        {
            if (layer is not BayesianDenseLayer<T> bayesian
                || bayesian.TakeComplexityCost(LogicalExamples) is not { } cost) continue;
            total = total is null ? cost : Engine.TensorAdd(total, cost);
        }

        return total;
    }

    /// <summary>
    /// Drops any complexity cost an earlier forward left behind (a forward no step consumed, or a step whose loss
    /// threw), so this forward's objective carries only its own cost.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        foreach (var layer in Layers)
        {
            if (layer is BayesianDenseLayer<T> bayesian) bayesian.ClearComplexityCost();
        }

        ApplyEncoderSplit();
        return base.ForwardForTraining(input);
    }

    /// <summary>
    /// Also reapplies the <see cref="BayesianNeuralNetworkOptions.EncoderLayerCount"/> split. Training and prediction
    /// both set the mode before they run, and deserialization sets it after installing its layers, so a restored
    /// layer that does not carry the split gets it before it is used.
    /// </summary>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        ApplyEncoderSplit();
    }

    /// <summary>
    /// The gradient clipping threshold of <see cref="AiDotNet.Models.Options.ModelHyperparameterOptions.MaxGradNorm"/>.
    /// </summary>
    public override double MaxGradNormValue => _options?.MaxGradNorm ?? base.MaxGradNormValue;

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        // Called first by the base constructor, before this network's options exist: the layers are built once they do.
        if (_options is null) return;

        // The layer count is checked before Layers is touched, so a rejected model never claims the architecture's
        // explicit layers and a corrected model can be built on the same architecture straight away.
        var custom = Architecture.Layers is { Count: > 0 } supplied ? supplied : null;
        var generated = custom is null ? LayerHelper<T>.CreateDefaultBayesianNeuralNetworkLayers(Architecture).ToList() : null;
        int layerCount = custom?.Count ?? generated!.Count;
        int encoderEnd = _options.EncoderLayerCount ?? 0;
        if (encoderEnd > layerCount)
            throw new ArgumentOutOfRangeException(nameof(Options),
                $"EncoderLayerCount is {encoderEnd}, but the network has only {layerCount} layers.");

        Layers.Clear();
        if (custom is not null)
        {
            Layers.AddRange(custom);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(generated!);
        }

        ApplyEncoderSplit();
        _samplingSeed = _options.Seed ?? LayerInitializationSeedScope.NextSeedOrNull();
    }

    /// <summary>
    /// EncoderLayerCount keeps the first layers as point estimates: a partially Bayesian network whose posterior covers
    /// only the layers after the encoder (the split Bayesian SegNet uses, Kendall et al. 2017).
    /// </summary>
    private void ApplyEncoderSplit()
    {
        int encoderEnd = _options?.EncoderLayerCount ?? 0;
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is BayesianDenseLayer<T> bayesian)
                bayesian.UsePosteriorMeanOnly = i < encoderEnd;
        }
    }

    /// <summary>
    /// The posterior predictive mean over <see cref="BayesianNeuralNetworkOptions.NumSamples"/> weight samples, the
    /// Monte Carlo estimate of Blundell et al. (2015, section 3); a network with no Bayesian layers predicts once.
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (!Layers.OfType<IBayesianLayer<T>>().Any())
            return base.PredictCore(input);

        int samples = _options?.NumSamples ?? 1;
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            Tensor<T>? sum = null;
            for (int i = 0; i < samples; i++)
            {
                Tensor<T> sample;
                try
                {
                    sample = SampleOnce(input, i);
                }
                catch (Exception ex) when (IsGpuTransientFailure(ex))
                {
                    sample = SampleOnce(input, i);
                }

                if (sum is null)
                {
                    sum = sample;
                }
                else
                {
                    sum = Engine.TensorAdd(sum, sample);
                }
            }

            if (sum is null)
                return base.PredictCore(input);

            if (samples > 1)
            {
                sum = Engine.TensorMultiplyScalar(sum, NumOps.FromDouble(1.0 / samples));
            }

            return sum;
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// Predicts output with uncertainty estimates.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>A prediction result augmented with uncertainty information.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method runs the network multiple times with different
    /// sampled weights and returns both the average prediction and how much the predictions varied.
    /// </remarks>
    public UncertaintyPredictionResult<T, Tensor<T>> PredictWithUncertainty(Tensor<T> input)
    {
        var predictions = SamplePredictions(input);

        // Compute mean and variance
        var mean = ComputeMean(predictions);
        var variance = ComputeVariance(predictions, mean);

        var metrics = PredictiveSampleStatistics<T>.Metrics(predictions, mean);
        return new UncertaintyPredictionResult<T, Tensor<T>>(
            methodUsed: UncertaintyQuantificationMethod.BayesianNeuralNetwork,
            prediction: mean,
            variance: variance,
            metrics: metrics);
    }

    /// <summary>
    /// Draws one prediction per weight sample (Blundell et al. 2015, Sec. 3.4).
    /// </summary>
    private List<Tensor<T>> SamplePredictions(Tensor<T> input)
    {
        int samples = _options?.NumSamples ?? 1;
        var predictions = new List<Tensor<T>>(samples);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            for (int i = 0; i < samples; i++)
            {
                Tensor<T> sample;
                try
                {
                    sample = SampleOnce(input, i);
                }
                catch (Exception ex) when (IsGpuTransientFailure(ex))
                {
                    // A sticky GPU fault tripped the circuit breaker (the engine is now CPU): redraw the sample on CPU,
                    // as NeuralNetwork's PredictCore retries its forward.
                    sample = SampleOnce(input, i);
                }

                predictions.Add(sample);
            }
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }

        return predictions;
    }

    /// <summary>
    /// One pass on one set of sampled weights. A seeded network restarts sample <paramref name="index"/> from the
    /// seed, so equal inputs give equal estimates and a retried sample draws the same weights; an unseeded one draws
    /// from each layer's own stream.
    /// </summary>
    private Tensor<T> SampleOnce(Tensor<T> input, int index)
    {
        for (int l = 0; l < Layers.Count; l++)
        {
            if (Layers[l] is BayesianDenseLayer<T> dense)
            {
                if (dense.UsePosteriorMeanOnly) continue;
                if (_samplingSeed is int seed)
                    dense.SampleWeights(RandomHelper.CreateSeededRandom(unchecked(seed + (index + 1) * 10007 + (l + 1) * 1009)));
                else
                    dense.SampleWeights();
            }
            else if (Layers[l] is IBayesianLayer<T> bayesian)
            {
                bayesian.SampleWeights();
            }
        }

        // The layers run directly: a compiled replay of one pass would repeat its weight sample. The result is copied,
        // since a layer can return a buffer it reuses on the next pass, which would overwrite earlier samples. Each pass
        // gets its own arena, as each Predict call did, so its scratch is released after the copy instead of piling up
        // in the enclosing Predict's arena for every sample.
        using var passArena = TensorArena.Create(poolWhenNested: ReleasesPredictResults);
        var current = input;
        foreach (var layer in Layers)
            current = layer.Forward(current);
        return DetachFromArena(current);
    }

    /// <summary>
    /// Estimates aleatoric (data) uncertainty.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>The aleatoric uncertainty estimate.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Aleatoric uncertainty represents irreducible randomness in the data itself.
    /// For example, if you're predicting dice rolls, there's inherent randomness that can't be eliminated.
    /// For class-probability outputs this returns the expected Bernoulli variance E_s[p_s (1 - p_s)] over the
    /// weight samples (Kwon et al. 2020); for other outputs it is zero, since the network predicts no noise
    /// variance (Kendall and Gal 2017).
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
    /// Estimates epistemic (model) uncertainty.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>The epistemic uncertainty estimate.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Epistemic uncertainty represents the model's lack of knowledge.
    /// This type of uncertainty can be reduced by collecting more training data.
    /// It's high when the model encounters inputs unlike anything it was trained on.
    /// </remarks>
    public Tensor<T> EstimateEpistemicUncertainty(Tensor<T> input)
    {
        var predictions = SamplePredictions(input);
        var mean = ComputeMean(predictions);
        // Variance of the sampled predictions around their mean (Kendall and Gal 2017; Kwon et al. 2020).
        return ComputeVariance(predictions, mean);
    }

    /// <summary>
    /// Computes the total KL divergence from all Bayesian layers.
    /// </summary>
    /// <returns>The sum of KL divergences.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This is used during training to regularize the weight distributions.
    /// It's added to the main loss to prevent the network from becoming overconfident.
    /// </remarks>
    public T ComputeKLDivergence()
    {
        var layerKL = Layers.OfType<IBayesianLayer<T>>().Select(layer => layer.GetKLDivergence()).ToArray();
        if (layerKL.Length == 0)
            return NumOps.Zero;

        return Engine.TensorSum(new Tensor<T>([layerKL.Length], new Vector<T>(layerKL)));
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
