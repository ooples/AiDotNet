using AiDotNet.Enums;
using System;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the WaveNet model adapted for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// WaveNet was originally developed by DeepMind for audio generation but has proven highly effective
/// for time series forecasting. It uses dilated causal convolutions with gated activations and
/// residual/skip connections.
/// </para>
/// <para><b>For Beginners:</b> WaveNet is similar to TCN but with some key differences:
///
/// <b>Gated Activation Units:</b>
/// Instead of simple ReLU activations, WaveNet uses gates:
/// - tanh(Wf * x) * sigmoid(Wg * x)
/// - The sigmoid acts as a "gate" controlling information flow
/// - This helps model complex patterns more effectively
///
/// <b>Skip Connections:</b>
/// WaveNet has TWO types of connections:
/// 1. <b>Residual:</b> Connect input to output of each block (like TCN)
/// 2. <b>Skip:</b> Each block also sends output directly to the final layers
///    - This allows the network to combine features from different time scales
///
/// <b>Stacked Dilations:</b>
/// WaveNet often repeats the dilation pattern multiple times:
/// - [1, 2, 4, 8, 16, 1, 2, 4, 8, 16, ...]
/// - This creates very deep networks with huge receptive fields
///
/// Originally designed for generating audio one sample at a time, WaveNet's architecture
/// is now used for many sequence prediction tasks including financial forecasting.
/// </para>
/// <para>
/// <b>Reference:</b> van den Oord et al., "WaveNet: A Generative Model for Raw Audio", 2016.
/// https://arxiv.org/abs/1609.03499
/// </para>
/// </remarks>
public class WaveNetOptions<T> : TimeSeriesRegressionOptions<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="WaveNetOptions{T}"/> class with default values.
    /// </summary>
    public WaveNetOptions()
    {
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public WaveNetOptions(WaveNetOptions<T> other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        Seed = other.Seed;
        LookbackWindow = other.LookbackWindow;
        ForecastHorizon = other.ForecastHorizon;
        ResidualChannels = other.ResidualChannels;
        SkipChannels = other.SkipChannels;
        DilationDepth = other.DilationDepth;
        NumStacks = other.NumStacks;
        KernelSize = other.KernelSize;
        UseGatedActivations = other.UseGatedActivations;
        DropoutRate = other.DropoutRate;
        LearningRate = other.LearningRate;
        Epochs = other.Epochs;
        BatchSize = other.BatchSize;
        MuLawLevels = other.MuLawLevels;
        NumSamples = other.NumSamples;
        MuLawScaling = other.MuLawScaling;
        MuLawScalingRange = other.MuLawScalingRange;
        Temperature = other.Temperature;
        NumKnownFutureFeatures = other.NumKnownFutureFeatures;
    }

    /// <summary>
    /// Gets or sets the lookback window size (input sequence length).
    /// </summary>
    /// <value>The lookback window, defaulting to 128.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many past time steps the model looks at.
    /// WaveNet can handle longer sequences efficiently due to its dilated structure.
    /// </para>
    /// </remarks>
    public int LookbackWindow { get; set; } = 128;

    /// <summary>
    /// Gets or sets the forecast horizon (prediction length).
    /// </summary>
    /// <value>The forecast horizon, defaulting to 24.</value>
    public int ForecastHorizon { get; set; } = 24;

    /// <summary>
    /// Gets or sets the number of residual channels.
    /// </summary>
    /// <value>The number of residual channels, defaulting to 24, as in GluonTS.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The dimensionality of the main processing pathway.
    /// This determines the capacity of each layer to represent features.
    /// </para>
    /// </remarks>
    public int ResidualChannels { get; set; } = 24;

    /// <summary>
    /// Gets or sets the number of skip channels.
    /// </summary>
    /// <value>The number of skip channels, defaulting to 32, as in GluonTS.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Skip connections collect information from all layers
    /// and combine them before the output. More skip channels mean richer combinations.
    /// </para>
    /// </remarks>
    public int SkipChannels { get; set; } = 32;

    /// <summary>
    /// Gets or sets the dilation depth (number of dilation doublings per stack).
    /// </summary>
    /// <value>The dilation depth, defaulting to 7, so one stack of kernel size 2 sees the default window of 128 steps.</value>
    /// <remarks>
    /// <para>
    /// With dilation depth d, each stack has layers with dilations:
    /// 1, 2, 4, 8, ..., 2^(d-1)
    ///
    /// The receptive field per stack is approximately 2^d.
    /// </para>
    /// <para><b>For Beginners:</b> Controls how far back each "stack" can see.
    /// With depth 8, dilations are [1, 2, 4, 8, 16, 32, 64, 128], giving receptive
    /// field of 255 time steps per stack.
    /// </para>
    /// </remarks>
    public int DilationDepth { get; set; } = 7;

    /// <summary>
    /// Gets or sets the number of stacks (repetitions of the dilation pattern).
    /// </summary>
    /// <value>The number of stacks, defaulting to 1, as in GluonTS.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> WaveNet repeats its dilation pattern multiple times.
    /// With 2 stacks and depth 8, you get:
    /// [1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128]
    /// This creates a very deep network with huge receptive field.
    /// </para>
    /// </remarks>
    public int NumStacks { get; set; } = 1;

    /// <summary>
    /// Gets or sets the kernel size for dilated convolutions.
    /// </summary>
    /// <value>The kernel size, defaulting to 2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> WaveNet typically uses kernel size 2, which means
    /// each convolution looks at the current and one previous (dilated) position.
    /// Larger kernels increase receptive field but add complexity.
    /// </para>
    /// </remarks>
    public int KernelSize { get; set; } = 2;

    /// <summary>
    /// Gets or sets whether to use gated activation units.
    /// </summary>
    /// <value>True to use gated activations, defaulting to true. False uses the tanh alone and builds no gate layers.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Gated activations are WaveNet's secret sauce:
    /// output = tanh(Wf * x) * sigmoid(Wg * x)
    ///
    /// The tanh provides the feature transformation, while the sigmoid "gate"
    /// controls how much of each feature passes through. This is similar to
    /// how LSTM gates work and helps model complex patterns.
    /// </para>
    /// </remarks>
    public bool UseGatedActivations { get; set; } = true;

    /// <summary>
    /// Gets or sets the dropout rate for regularization.
    /// </summary>
    /// <value>The dropout rate, defaulting to 0: neither the paper nor GluonTS uses dropout.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Dropout helps prevent overfitting.
    /// WaveNet often uses lower dropout than other architectures.
    /// </para>
    /// </remarks>
    public double DropoutRate { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets the learning rate for training.
    /// </summary>
    /// <value>The learning rate, defaulting to 0.01, as in GluonTS.</value>
    public double LearningRate { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the number of training epochs.
    /// </summary>
    /// <value>The number of epochs, defaulting to 100.</value>
    public int Epochs { get; set; } = 100;

    /// <summary>
    /// Gets or sets the batch size for training.
    /// </summary>
    /// <value>The batch size, defaulting to 32.</value>
    public int BatchSize { get; set; } = 32;

    /// <summary>
    /// Gets or sets the number of mu-law classes a value can fall into.
    /// </summary>
    /// <value>The number of classes, defaulting to 256 (van den Oord et al. 2016, Section 2.2).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> WaveNet does not output a number. It outputs a probability for each of these classes,
    /// and every class stands for a small range of values. More classes give finer forecasts but need more data to train.
    /// </para>
    /// </remarks>
    public int MuLawLevels { get; set; } = 256;

    /// <summary>
    /// Gets or sets the number of future paths sampled per series. The point forecast is their median, and quantiles are
    /// read from them.
    /// </summary>
    /// <value>The number of paths, defaulting to 100.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The model plays out the future this many times. More paths give steadier quantiles,
    /// above all extreme ones such as 0.01 and 0.99, and take longer.
    /// </para>
    /// </remarks>
    public int NumSamples { get; set; } = 100;

    /// <summary>
    /// Gets or sets how a series is brought into the [-1, 1] range that mu-law companding needs.
    /// </summary>
    /// <value>The scaling, defaulting to the mean and standard deviation of the input window.</value>
    /// <remarks>
    /// <para>The paper models audio, which already lies in [-1, 1], and gives no rule for other series.</para>
    /// </remarks>
    public MuLawScaling MuLawScaling { get; set; } = MuLawScaling.StandardDeviation;

    /// <summary>
    /// Gets or sets how far the [-1, 1] range reaches, in units of the scaling: standard deviations from the mean for
    /// <c>StandardDeviation</c>, multiples of the largest absolute value for <c>MaximumAbsolute</c>. Not used by
    /// <c>None</c>.
    /// </summary>
    /// <value>The range, defaulting to 10.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The model cannot forecast values outside this range. Make it larger for series that
    /// trend strongly. Mu-law keeps most of its precision near the center, so a wide range costs little.
    /// </para>
    /// </remarks>
    public double MuLawScalingRange { get; set; } = 10.0;

    /// <summary>
    /// Gets or sets the temperature of the sampled paths. The class scores are divided by it before a value is drawn.
    /// </summary>
    /// <value>The temperature, defaulting to 1, which draws from the learned distribution.</value>
    /// <remarks>
    /// <para>
    /// 0 always takes the most likely class. Any value but 1 makes the quantiles describe a narrower or wider
    /// distribution than the learned one.
    /// </para>
    /// <para><b>For Beginners:</b> Lower values make the sampled futures more alike, higher values more varied.
    /// </para>
    /// </remarks>
    public double Temperature { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the number of input columns whose future values are known, such as the day of the week or a planned
    /// price. They are the last columns of the input.
    /// </summary>
    /// <value>The number of known columns, defaulting to 0.</value>
    /// <remarks>
    /// <para>
    /// With a value above 0 the input also covers the horizon: [batch, LookbackWindow + ForecastHorizon, targets + known].
    /// The target columns of the future rows are ignored, so any value can stand there. The architecture's input size
    /// counts all columns. The known columns are used as given, so bring them to a range of about -1 to 1.
    /// </para>
    /// <para><b>For Beginners:</b> If tomorrow is a holiday, you know that today. Passing such facts to the model lets it
    /// use them in the forecast.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Widens the input by covariate columns and the horizon's rows, so it cannot vary on a fixed input; KnownFutureFeatureTests covers it.")]
    public int NumKnownFutureFeatures { get; set; } = 0;
}
