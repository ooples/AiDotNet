using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of Neural Process (NP) (Garnelo et al., 2018).
/// Extends CNP with a latent variable z for modeling uncertainty and function correlations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para><b>Algorithm:</b>
/// <code>
/// For each task:
///   1. Encode context: r_c = aggregate(encoder(x_c_i, y_c_i))
///   2. Compute latent: mu, sigma = latent_encoder(r_c)
///   3. Sample: z ~ N(mu, sigma) via reparameterization
///   4. Decode: y_t = decoder(z, x_t) for each target
///   5. Loss = -log_likelihood + KL(q(z|context,target) || q(z|context))
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Neural Processes",
    "https://arxiv.org/abs/1807.01622",
    Year = 2018,
    Authors = "Marta Garnelo, Jonathan Schwarz, Dan Rosenbaum, Fabio Viola, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class NPAlgorithm<T, TInput, TOutput> : NeuralProcessBase<T, TInput, TOutput>
{
    private readonly NPOptions<T, TInput, TOutput> _npOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.NP;

    /// <summary>Initializes a new NP meta-learner.</summary>
    /// <param name="options">The NP options.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <see cref="NPOptions{T, TInput, TOutput}.LatentDim"/> or <see cref="NPOptions{T, TInput, TOutput}.NumLatentSamples"/>
    /// is not positive, or <see cref="NPOptions{T, TInput, TOutput}.KLWeight"/> is negative or not finite.
    /// </exception>
    public NPAlgorithm(NPOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Regression),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
               options.RepresentationDim)
    {
        if (options.LatentDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "LatentDim must be positive.");
        if (options.NumLatentSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumLatentSamples must be positive.");
        if (double.IsNaN(options.KLWeight) || double.IsInfinity(options.KLWeight) || options.KLWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(options), "KLWeight must be finite and not negative.");

        _npOptions = options;
    }

    /// <summary>
    /// The latent neural process (Garnelo et al. 2018b): the deterministic path plus a global latent
    /// <c>z ~ N(mu(s), sigma(s)^2)</c>. Training minimizes the negative ELBO
    /// <c>E_{q(z|C,T)}[-log p(y_T | x_T, r_C, z)] + KLWeight KL(q(z | C, T) || q(z | C))</c>, estimated with
    /// <see cref="NPOptions{T, TInput, TOutput}.NumLatentSamples"/> reparameterized posterior draws; prediction
    /// averages the same number of prior draws.
    /// </summary>
    private protected override NeuralProcessSpec ProcessSpec => new NeuralProcessSpec(
        RepresentationDim,
        latent: _npOptions.LatentDim,
        klWeight: _npOptions.KLWeight,
        trainingSamples: _npOptions.NumLatentSamples,
        predictiveSamples: _npOptions.NumLatentSamples);

    /// <summary>
    /// Meta-trains the latent neural process: the negative ELBO of each task's query targets given its support set
    /// trains the encoders, the decoder and the embedding network.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
        => StandardNPMetaTrain(taskBatch, _npOptions.OuterLearningRate);

    /// <summary>Conditions the process on the support set; the adapted model predicts the mixture over prior draws.</summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
        => StandardNPAdapt(task);

    /// <summary>
    /// KL(N(mean1, exp(logvar1)) || N(mean2, exp(logvar2))) for diagonal Gaussians:
    /// 0.5 * sum(logvar2 - logvar1 + (exp(logvar1) + (mean1 - mean2)^2) / exp(logvar2) - 1).
    /// </summary>
    internal static T GaussianKL(Vector<T> mean1, Vector<T> logvar1, Vector<T> mean2, Vector<T> logvar2)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var difference = engine.Subtract(mean1, mean2);
        var ratio = engine.Divide(
            engine.Add(engine.Exp(logvar1), engine.Multiply(difference, difference)), engine.Exp(logvar2));
        var terms = engine.Add(engine.Subtract(logvar2, logvar1), ratio);
        return ops.Multiply(ops.FromDouble(0.5), ops.Subtract(engine.Sum(terms), ops.FromDouble(mean1.Length)));
    }
}
