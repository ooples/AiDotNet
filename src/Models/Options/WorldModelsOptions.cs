using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>The layers of V in World Models.</summary>
public enum WorldModelsVisionNetwork
{
    /// <summary>The paper's convolutions and transposed convolutions, for square images with pixels from 0 to 1.</summary>
    Convolutional,

    /// <summary>Dense layers with an unbounded output, for observations of any kind.</summary>
    Dense,
}

/// <summary>
/// Configuration options for World Models agents (Ha &amp; Schmidhuber 2018, "Recurrent World Models Facilitate
/// Policy Evolution", arXiv 1803.10122).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// World Models has three parts. V is a variational autoencoder that compresses each observation into a latent
/// code z. M is a mixture-density recurrent network (an LSTM whose output parameterises a Gaussian mixture over
/// the next z) that models how z evolves under an action. C is a small controller mapping [z, h] to an action,
/// trained with CMA-ES. The defaults below are the paper's Car Racing configuration unless a property says
/// otherwise.
/// </para>
/// <para><b>For Beginners:</b>
/// World Models is inspired by how humans learn: we build mental models of the world,
/// then make decisions based on those models rather than raw sensory input.
///
/// Key components:
/// - **VAE (V)**: Compresses visual observations into compact latent codes
/// - **MDN-RNN (M)**: Learns temporal dynamics (what happens next)
/// - **Controller (C)**: A tiny policy acting on V's code and M's memory
/// - **Learning in Dreams**: The controller is evolved inside rollouts imagined by M
///
/// Think of it like: First, learn to compress images (VAE). Then, learn how
/// compressed images change over time (RNN). Finally, learn to act based on
/// compressed predictions (controller).
/// </para>
/// </remarks>
[PaperDefault(nameof(ActionSize), 3, Source = "Ha & Schmidhuber 2018, Car Racing: steering, acceleration and brake")]
[PaperDefault(nameof(DiscountFactor), 1.0, Source = "Ha & Schmidhuber 2018, Controller (C) Model: the expected cumulative reward")]
public class WorldModelsOptions<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Creates the settings of the paper's Car Racing experiment.</summary>
    /// <remarks>
    /// The paper first collects 10,000 random episodes of up to 1000 steps. That many images do not fit into memory, so <c>WarmupSteps</c>
    /// is 10,000 steps here; raise it, and <c>ReplayBufferSize</c>, as far as your memory allows.
    /// It gives no batch size either; 100 is SketchRNN's (Ha &amp; Eck 2017), the model M follows.
    /// </remarks>
    public WorldModelsOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        StateSize = 3 * 64 * 64;
        ActionSize = 3;
        DiscountFactor = numOps.One;
        BatchSize = 100;
        WarmupSteps = 10_000;
        RandomWarmupActions = true;
        VAELearningRate = numOps.FromDouble(1e-3);
        RNNLearningRate = numOps.FromDouble(1e-4);
    }

    /// <summary>Copies <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    public WorldModelsOptions(WorldModelsOptions<T> other) : base(other)
    {
        VisionNetwork = other.VisionNetwork;
        ObservationChannels = other.ObservationChannels;
        ObservationScale = other.ObservationScale;
        LatentSize = other.LatentSize;
        VAEEncoderChannels = [.. other.VAEEncoderChannels];
        VAEBeta = other.VAEBeta;
        VAEFreeNats = other.VAEFreeNats;
        VAELearningRate = other.VAELearningRate;
        VAEEpochs = other.VAEEpochs;
        RNNHiddenSize = other.RNNHiddenSize;
        RNNLayers = other.RNNLayers;
        NumMixtures = other.NumMixtures;
        RNNLearningRate = other.RNNLearningRate;
        RNNLearningRateDecay = other.RNNLearningRateDecay;
        RNNMinimumLearningRate = other.RNNMinimumLearningRate;
        RNNMaxGradientValue = other.RNNMaxGradientValue;
        RNNEpochs = other.RNNEpochs;
        RNNSequenceLength = other.RNNSequenceLength;
        Temperature = other.Temperature;
        RolloutLength = other.RolloutLength;
        ControllerLayers = [.. other.ControllerLayers];
        ControllerGenerations = other.ControllerGenerations;
        ControllerPopulationSize = other.ControllerPopulationSize;
        ControllerEvaluationRollouts = other.ControllerEvaluationRollouts;
        ControllerInitialStepSize = other.ControllerInitialStepSize;
        ControllerWeightPenalty = other.ControllerWeightPenalty;
        OptimizerFactory = other.OptimizerFactory;
    }

    /// <summary>
    /// V's layers: the paper's convolutions for square images, or dense layers for any other observation.
    /// </summary>
    [PaperDefault(WorldModelsVisionNetwork.Convolutional, Source = "Ha & Schmidhuber 2018, appendix, Variational Autoencoder")]
    public WorldModelsVisionNetwork VisionNetwork { get; set; } = WorldModelsVisionNetwork.Convolutional;

    /// <summary>
    /// The colour channels of an image (3). <c>StateSize</c> is channels x side x side, and an observation holds one channel after
    /// the other, each row by row. Dense layers do not use it.
    /// </summary>
    [PaperDefault(3, Source = "Ha & Schmidhuber 2018, appendix, Variational Autoencoder")]
    public int ObservationChannels { get; set; } = 3;

    /// <summary>
    /// What observations are multiplied by before V reads them (1). The convolutional V needs pixels from 0 to 1, so set 1/255 for
    /// images of bytes.
    /// </summary>
    public double ObservationScale { get; set; } = 1.0;

    /// <summary>
    /// The number of values in the latent code z: 32 for Car Racing, 64 for VizDoom.
    /// </summary>
    [PaperDefault(32, Source = "Ha & Schmidhuber 2018, appendix, Variational Autoencoder: Car Racing")]
    public int LatentSize { get; set; } = 32;

    /// <summary>
    /// The channels of V's convolutions, 32, 64, 128 and 256 in the paper, or the widths of its dense layers. The decoder mirrors
    /// them.
    /// </summary>
    public List<int> VAEEncoderChannels { get; set; } = [32, 64, 128, 256];

    /// <summary>
    /// The weight of the KL divergence in V's loss (1).
    /// </summary>
    [PaperDefault(1.0, Source = "Ha & Schmidhuber 2018, appendix, Variational Autoencoder")]
    public double VAEBeta { get; set; } = 1.0;

    /// <summary>
    /// The KL divergence for each latent value, in nats, below which it is not trained (0, which
    /// is off: the paper has no such bound).
    /// </summary>
    public double VAEFreeNats { get; set; }

    /// <summary>
    /// V's Adam step size (1e-3, Adam's own default in Kingma &amp; Ba 2015; the paper does not give one).
    /// </summary>
    public T VAELearningRate { get; set; }

    /// <summary>
    /// How often V goes through the stored observations in one cycle (1).
    /// </summary>
    [PaperDefault(1, Source = "Ha & Schmidhuber 2018, appendix, Variational Autoencoder")]
    public int VAEEpochs { get; set; } = 1;

    /// <summary>
    /// The LSTM's hidden units: 256 for Car Racing, 512 for VizDoom.
    /// </summary>
    [PaperDefault(256, Source = "Ha & Schmidhuber 2018, appendix, Mixture Density Network + Recurrent Neural Network: Car Racing")]
    public int RNNHiddenSize { get; set; } = 256;

    /// <summary>
    /// The number of LSTM layers on top of each other (1).
    /// </summary>
    [PaperDefault(1, Source = "Ha & Schmidhuber 2018, appendix, Mixture Density Network + Recurrent Neural Network")]
    public int RNNLayers { get; set; } = 1;

    /// <summary>
    /// The Gaussians in the mixture that M predicts for each latent value (5).
    /// </summary>
    [PaperDefault(5, Source = "Ha & Schmidhuber 2018, appendix, Mixture Density Network + Recurrent Neural Network")]
    public int NumMixtures { get; set; } = 5;

    /// <summary>
    /// M's first Adam step size (1e-4). The paper does not give one; it calls M very similar to SketchRNN's decoder, whose rate
    /// this is (Ha &amp; Eck 2017, arXiv 1704.03477).
    /// </summary>
    public T RNNLearningRate { get; set; }

    /// <summary>
    /// What M's step size is multiplied by after every step (1, which keeps it constant: the paper names no decay).
    /// </summary>
    public double RNNLearningRateDecay { get; set; } = 1.0;

    /// <summary>
    /// The value M's step size does not fall below when it decays (0, no bound).
    /// </summary>
    public double RNNMinimumLearningRate { get; set; }

    /// <summary>
    /// The bound on each value of M's gradient (1, SketchRNN's gradient clipping in Ha &amp; Eck 2017; the paper does not give
    /// one); 0 means no bound.
    /// </summary>
    public double RNNMaxGradientValue { get; set; } = 1.0;

    /// <summary>
    /// How often M goes through the stored episodes in one cycle (20).
    /// </summary>
    [PaperDefault(20, Source = "Ha & Schmidhuber 2018, appendix, Mixture Density Network + Recurrent Neural Network")]
    public int RNNEpochs { get; set; } = 20;

    /// <summary>
    /// The most steps M is trained through at once; longer episodes are cut into windows (1000, the length of the paper's
    /// episodes).
    /// </summary>
    public int RNNSequenceLength { get; set; } = 1000;

    /// <summary>
    /// The temperature of dreams (1). Above 1 the next z is more random, which keeps the controller from exploiting M's mistakes; the
    /// paper gets its best VizDoom result with 1.15.
    /// </summary>
    public double Temperature { get; set; } = 1.0;

    /// <summary>
    /// The most steps of a dream (1000).
    /// </summary>
    public int RolloutLength { get; set; } = 1000;

    /// <summary>
    /// The widths of hidden tanh layers in the controller. The paper's controller has none.
    /// </summary>
    public List<int> ControllerLayers { get; set; } = [];

    /// <summary>
    /// The CMA-ES generations in one cycle (1800).
    /// </summary>
    [PaperDefault(1800, Source = "Ha & Schmidhuber 2018, Controller experiment: Car Racing")]
    public int ControllerGenerations { get; set; } = 1800;

    /// <summary>
    /// The controllers in a CMA-ES generation (64), at least 4.
    /// </summary>
    [PaperDefault(64, Source = "Ha & Schmidhuber 2018, appendix, Evolution Strategies")]
    public int ControllerPopulationSize { get; set; } = 64;

    /// <summary>
    /// The dreams over which a controller's return is averaged (16).
    /// </summary>
    [PaperDefault(16, Source = "Ha & Schmidhuber 2018, appendix, Evolution Strategies")]
    public int ControllerEvaluationRollouts { get; set; } = 16;

    /// <summary>
    /// CMA-ES's first standard deviation (0.1). The paper does not give one; this is this library's choice, small enough that a
    /// controller that starts at zero does not saturate its tanh outputs.
    /// </summary>
    public double ControllerInitialStepSize { get; set; } = 0.1;

    /// <summary>
    /// What is taken off a controller's return for each unit of its mean squared weight (0, off: the paper's fitness is the mean
    /// return alone).
    /// </summary>
    public double ControllerWeightPenalty { get; set; }

    /// <summary>
    /// Makes one optimizer for each of the encoder, the decoder and M; null means Adam with the rates above. The controller is evolved, not
    /// trained by gradients.
    /// </summary>
    public Func<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>>? OptimizerFactory { get; set; }
}
