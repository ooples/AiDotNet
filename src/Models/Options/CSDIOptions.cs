using System;
using System.Collections.Generic;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for CSDI (Conditional Score-based Diffusion model for Imputation).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// CSDI is a probabilistic model for time series imputation that uses score-based
/// diffusion to fill in missing values with well-calibrated uncertainty estimates.
/// </para>
/// <para><b>For Beginners:</b> CSDI solves a critical problem in real-world data:
/// missing values. Instead of simple interpolation, it generates plausible values
/// that are consistent with the observed data.
///
/// <b>The Key Insight:</b>
/// Unlike TimeGrad which forecasts future values, CSDI focuses on imputation:
/// filling in missing values WITHIN the observed time series. It conditions on
/// what you DO know to infer what you DON'T know.
///
/// <b>How CSDI Works:</b>
/// 1. <b>Conditional Masking:</b> Identify which values are observed vs missing
/// 2. <b>Score Matching:</b> Learn the gradient of log probability (the "score")
/// 3. <b>Reverse Diffusion:</b> Start from noise, gradually denoise conditioned on observed values
/// 4. <b>Imputation:</b> Generate multiple samples for uncertainty quantification
///
/// <b>Architecture:</b>
/// - Transformer-based score network with self-attention
/// - Temporal and feature embeddings for position encoding
/// - Conditional U-Net style residual blocks
/// - Side information integration for covariates
///
/// <b>Key Benefits:</b>
/// - Handles arbitrary missing patterns (not just regular gaps)
/// - Provides uncertainty estimates for imputed values
/// - Can incorporate side information (covariates)
/// - State-of-the-art imputation quality
/// </para>
/// <para>
/// <b>Reference:</b> Tashiro et al., "CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation", 2021.
/// https://arxiv.org/abs/2107.03502
/// </para>
/// </remarks>
public class CSDIOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="CSDIOptions{T}"/> class with default values.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a default CSDI configuration optimized for
    /// probabilistic time series imputation with score-based diffusion.
    /// </para>
    /// </remarks>
    public CSDIOptions()
    {
        DropoutRate = 0.1;
        // Seed is INHERITED from ModelOptions and set here rather than shadowed with `new`,
        // which would leave anything holding a ModelOptions reference reading null.
        //
        // Defaulted so repeated predictions agree. This does not collapse the sampling: the
        // NumSamples paths still differ from one another, so the median stays a real estimate
        // and the 5% / 95% intervals the paper reports remain meaningful. It fixes only that
        // Predict called twice on the same input returns the same answer - the sampler
        // equivalent of seeding a generator before inference, not of switching sampling off.
        // Set it to another value for a different sample set, or vary it per call for
        // independent draws.
        Seed = 1;
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public CSDIOptions(CSDIOptions<T> other) : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        SequenceLength = other.SequenceLength;
        NumFeatures = other.NumFeatures;
        HiddenDimension = other.HiddenDimension;
        NumResidualLayers = other.NumResidualLayers;
        NumDiffusionSteps = other.NumDiffusionSteps;
        BetaStart = other.BetaStart;
        BetaEnd = other.BetaEnd;
        BetaSchedule = other.BetaSchedule;
        NumSamples = other.NumSamples;
        NumHeads = other.NumHeads;
        TimeEmbeddingDim = other.TimeEmbeddingDim;
        FeatureEmbeddingDim = other.FeatureEmbeddingDim;
        InputProjectionFactory = other.InputProjectionFactory;
        DiffusionStepEmbeddingFactory = other.DiffusionStepEmbeddingFactory;
        TimeLayerFactory = other.TimeLayerFactory;
        FeatureLayerFactory = other.FeatureLayerFactory;
        OutputHeadFactory = other.OutputHeadFactory;
    }

    /// <summary>
    /// Gets or sets the number of input features (variables) per time step.
    /// </summary>
    /// <value>The number of features, defaulting to 1 (a univariate series).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many values the model reads at each time step: 1 for a single series, more when
    /// several related series are forecast together.</para>
    /// </remarks>
    public int NumFeatures { get; set; } = 1;

    /// <summary>
    /// Gets or sets the sequence length (time steps).
    /// </summary>
    /// <value>The sequence length, defaulting to 100.</value>
    /// <remarks>
    /// <para>
    /// The number of steps the model reads, and the number it forecasts from them. A step that was not observed is NaN.
    /// </para>
    /// <para><b>For Beginners:</b> How many past time steps the model looks at. It forecasts the same number of steps.
    /// </para>
    /// </remarks>
    public int SequenceLength { get; set; } = 100;

    /// <summary>
    /// Gets or sets the hidden dimension for the score network.
    /// </summary>
    /// <value>The hidden dimension, defaulting to 64.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The internal representation size of the neural network.
    /// Larger values capture more complex patterns but require more computation.
    /// </para>
    /// </remarks>
    public int HiddenDimension { get; set; } = 64;

    /// <summary>
    /// Gets or sets the number of residual layers in the score network.
    /// </summary>
    /// <value>The number of residual layers, defaulting to 4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many residual blocks process the data.
    /// Residual connections help gradients flow and enable deeper networks.
    /// </para>
    /// </remarks>
    public int NumResidualLayers { get; set; } = 4;

    /// <summary>
    /// Gets or sets the number of diffusion steps.
    /// </summary>
    /// <value>The number of diffusion steps, defaulting to 50.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many steps in the diffusion process.
    /// More steps = better quality but slower. CSDI typically uses fewer
    /// steps than image diffusion models because time series are lower-dimensional.
    /// </para>
    /// </remarks>
    public int NumDiffusionSteps { get; set; } = 50;

    /// <summary>
    /// Gets or sets the starting noise level (beta_1).
    /// </summary>
    /// <value>The starting beta, defaulting to 0.0001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Initial variance of noise added in forward diffusion.
    /// Small values mean the first step barely perturbs the data.
    /// </para>
    /// </remarks>
    public double BetaStart { get; set; } = 0.0001;

    /// <summary>
    /// Gets or sets the ending noise level (beta_T).
    /// </summary>
    /// <value>The ending beta, defaulting to 0.5.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Final variance of noise. By step T, the data
    /// should be approximately standard Gaussian noise.
    /// Note: CSDI uses a higher beta_end than TimeGrad because imputation
    /// requires more aggressive noise schedules.
    /// </para>
    /// </remarks>
    public double BetaEnd { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the noise schedule type.
    /// </summary>
    /// <value>Defaults to <see cref="AiDotNet.Enums.BetaSchedule.ScaledLinear"/>, the CSDI reference "quad" schedule.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How noise levels change across diffusion steps:
    /// - <see cref="AiDotNet.Enums.BetaSchedule.ScaledLinear"/>: the CSDI "quad" schedule,
    ///   <c>linspace(sqrt(BetaStart), sqrt(BetaEnd), NumDiffusionSteps)^2</c> (default)
    /// - <see cref="AiDotNet.Enums.BetaSchedule.Linear"/>: uniform increase from BetaStart to BetaEnd
    /// - <see cref="AiDotNet.Enums.BetaSchedule.SquaredCosine"/>: the cosine schedule of Nichol and Dhariwal (2021);
    ///   BetaStart and BetaEnd are not used
    /// </para>
    /// </remarks>
    public AiDotNet.Enums.BetaSchedule BetaSchedule { get; set; } = AiDotNet.Enums.BetaSchedule.ScaledLinear;

    /// <summary>
    /// Gets or sets the number of samples to generate for uncertainty estimation.
    /// </summary>
    /// <value>The number of samples, defaulting to 100.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many different imputation paths to generate.
    /// More samples = better uncertainty estimates but slower inference.
    /// The variance across samples indicates imputation uncertainty.
    /// </para>
    /// <para>
    /// The point forecast is the median of these paths, and quantile forecasts are read from the same paths.
    /// </para>
    /// </remarks>
    public int NumSamples { get; set; } = 100;

    /// <summary>
    /// Gets or sets the number of attention heads in the transformer layers.
    /// </summary>
    /// <value>The number of attention heads, defaulting to 8.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Attention heads let the model attend to
    /// different aspects of the input simultaneously. Multiple heads capture
    /// different types of temporal and feature dependencies.
    /// </para>
    /// <para>Used by the attention over time and the attention over features of every residual block. Must divide
    /// <see cref="HiddenDimension"/>.</para>
    /// </remarks>
    public int NumHeads { get; set; } = 8;

    /// <summary>
    /// Gets or sets the dimension of time step embeddings.
    /// </summary>
    /// <value>The time embedding dimension, defaulting to 128.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each diffusion time step gets an embedding vector.
    /// This helps the network understand "how much noise" is present at each step.
    /// Uses sinusoidal embeddings similar to positional encodings in transformers.
    /// </para>
    /// <para>The embedding of the series' own time steps has the same width; the published model uses 128 for both.</para>
    /// </remarks>
    public int TimeEmbeddingDim { get; set; } = 128;

    /// <summary>
    /// Gets or sets the dimension of feature embeddings.
    /// </summary>
    /// <value>The feature embedding dimension, defaulting to 16.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each feature (variable) gets a learned embedding.
    /// This helps the model understand which feature is which, similar to
    /// how word embeddings represent words in NLP.
    /// </para>
    /// <para>Joined to the time embedding and the mask of observed values as the side information every residual block
    /// reads.</para>
    /// </remarks>
    public int FeatureEmbeddingDim { get; set; } = 16;

    /// <summary>
    /// Gets or sets a function that builds the network's first layers, or null for the published layers.
    /// </summary>
    /// <value>Null by default. The layers run in order, each on the output of the one before.</value>
    /// <remarks>
    /// <para>They read [rows, features x window, 2], the observed and the noisy value of each position, and must return
    /// [rows, features x window, <see cref="HiddenDimension"/>]. The window is the history followed by the forecast steps.</para>
    /// <para>
    /// The function is called for every model built from these options, clones included, and must create new layers on
    /// every call. A saved model records that this option was set but not the function, so set the same one on the model
    /// that loads it. It cannot be combined with layers in the architecture.
    /// </para>
    /// <para><b>For Beginners:</b> The first layers turn each value into a list of numbers the rest of the network works with.</para>
    /// </remarks>
    public Func<IEnumerable<ILayer<T>>>? InputProjectionFactory { get; set; }

    /// <summary>
    /// Gets or sets a function that builds the layers that read the diffusion step, or null for the published layers.
    /// </summary>
    /// <value>Null by default. The layers run in order, each on the output of the one before.</value>
    /// <remarks>
    /// <para>They read the step's sine and cosine waves, [rows, <see cref="TimeEmbeddingDim"/>], and must return the same shape.</para>
    /// <para>
    /// The function is called for every model built from these options, clones included, and must create new layers on
    /// every call. A saved model records that this option was set but not the function, so set the same one on the model
    /// that loads it. It cannot be combined with layers in the architecture.
    /// </para>
    /// <para><b>For Beginners:</b> These layers tell the network how much noise is left at the current step.</para>
    /// </remarks>
    public Func<IEnumerable<ILayer<T>>>? DiffusionStepEmbeddingFactory { get; set; }

    /// <summary>
    /// Gets or sets a function that builds the attention over time in each residual block, or null for the published layers.
    /// </summary>
    /// <value>Null by default. The layers run in order, each on the output of the one before.</value>
    /// <remarks>
    /// <para>Called once per residual block. The layers read [rows x features, window, <see cref="HiddenDimension"/>] and must return
    /// the same shape. They replace the whole block part: attention, feed-forward, residuals, normalization and dropout.</para>
    /// <para>
    /// The function is called for every model built from these options, clones included, and must create new layers on
    /// every call. A saved model records that this option was set but not the function, so set the same one on the model
    /// that loads it. It cannot be combined with layers in the architecture.
    /// </para>
    /// <para><b>For Beginners:</b> Use this to relate the time steps in another way, for example with a recurrent or convolutional layer.</para>
    /// </remarks>
    public Func<IEnumerable<ILayer<T>>>? TimeLayerFactory { get; set; }

    /// <summary>
    /// Gets or sets a function that builds the attention over the features in each residual block, or null for the published layers.
    /// </summary>
    /// <value>Null by default. The layers run in order, each on the output of the one before.</value>
    /// <remarks>
    /// <para>Called once per residual block, and only allowed when <see cref="NumFeatures"/> is above 1. The layers read
    /// [rows x window, features, <see cref="HiddenDimension"/>] and must return the same shape. They replace the whole block
    /// part: attention, feed-forward, residuals, normalization and dropout.</para>
    /// <para>
    /// The function is called for every model built from these options, clones included, and must create new layers on
    /// every call. A saved model records that this option was set but not the function, so set the same one on the model
    /// that loads it. It cannot be combined with layers in the architecture.
    /// </para>
    /// <para><b>For Beginners:</b> Use this to relate the series to each other in another way.</para>
    /// </remarks>
    public Func<IEnumerable<ILayer<T>>>? FeatureLayerFactory { get; set; }

    /// <summary>
    /// Gets or sets a function that builds the network's last layers, or null for the published layers.
    /// </summary>
    /// <value>Null by default. The layers run in order, each on the output of the one before.</value>
    /// <remarks>
    /// <para>They read [rows, features x window, <see cref="HiddenDimension"/>] and must return [rows, features x window, 1], the noise
    /// in each position. The published last layer starts at zero.</para>
    /// <para>
    /// The function is called for every model built from these options, clones included, and must create new layers on
    /// every call. A saved model records that this option was set but not the function, so set the same one on the model
    /// that loads it. It cannot be combined with layers in the architecture.
    /// </para>
    /// <para><b>For Beginners:</b> The last layers turn the network's internal numbers back into one value per position.</para>
    /// </remarks>
    public Func<IEnumerable<ILayer<T>>>? OutputHeadFactory { get; set; }
}
