using System;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the DeepFactor model (Wang et al., "Deep Factors for Forecasting", ICML 2019).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The defaults are those of the paper's DF-RNN experiments and of its official code in GluonTS: ten global factors
/// from one LSTM layer of 50 units, a noise model of one LSTM layer of five units, and Adam at 1e-3.
/// </para>
/// <para><see cref="TimeSeriesRegressionOptions{T}.NumFeatures"/> counts all columns of a window, including
/// the series index for multiple series. Its default of one leaves the width to the architecture.
/// For a wider window, setting it explicitly also allows the architecture to specify the step count or total input size.</para>
/// <para><b>Reference:</b> Wang et al., <see href="https://proceedings.mlr.press/v97/wang19k.html">Deep Factors for Forecasting</see>, ICML 2019.</para>
/// <para><b>For Beginners:</b> A few patterns shared by all series (the factors) explain the forecast, and a small
/// second network says how uncertain it is. These options set the size of both parts and how they are trained.
/// </para>
/// </remarks>
public class DeepFactorOptions<T> : TimeSeriesRegressionOptions<T>
{
    /// <summary>Initializes the options with the paper's values.</summary>
    public DeepFactorOptions()
    {
    }

    /// <summary>Initializes the options as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    public DeepFactorOptions(DeepFactorOptions<T> other) : base(other)
    {
        NumFeatures = other.NumFeatures;
        LookbackWindow = other.LookbackWindow;
        ForecastHorizon = other.ForecastHorizon;
        NumFactors = other.NumFactors;
        FactorHiddenDimension = other.FactorHiddenDimension;
        LocalHiddenDimension = other.LocalHiddenDimension;
        NumFactorLayers = other.NumFactorLayers;
        NumLocalLayers = other.NumLocalLayers;
        CellType = other.CellType;
        NumSeries = other.NumSeries;
        SeriesEmbeddingDimension = other.SeriesEmbeddingDimension;
        ExponentialFixedEffect = other.ExponentialFixedEffect;
        MinimumNoiseScale = other.MinimumNoiseScale;
        DropoutRate = other.DropoutRate;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        MaxGradientValue = other.MaxGradientValue;
        Epochs = other.Epochs;
        BatchSize = other.BatchSize;
    }

    /// <summary>Gets or sets the number of past time steps in an input window.</summary>
    /// <value>Defaults to 168, one week of hourly data.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Choose how much recent history to show the model. With hourly measurements, 168 steps cover seven days.</para>
    /// </remarks>
    public int LookbackWindow { get; set; } = 168;

    /// <summary>Gets or sets the number of time steps to forecast.</summary>
    /// <value>Defaults to 24.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Choose how far ahead to predict. With hourly measurements, 24 steps cover the next day.</para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 24;

    /// <summary>Gets or sets the number of global factors.</summary>
    /// <value>Defaults to 10, the paper's value.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many shared patterns the model may use, such as the daily rhythm or a holiday effect.</para>
    /// </remarks>
    public int NumFactors { get; set; } = 10;

    /// <summary>Gets or sets the number of units per layer of the global factor network.</summary>
    /// <value>Defaults to 50, the paper's value.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> More units give the shared network more room to learn patterns that recur across series.</para>
    /// </remarks>
    public int FactorHiddenDimension { get; set; } = 50;

    /// <summary>Gets or sets the number of units per layer of the local noise network.</summary>
    /// <value>Defaults to 5, the paper's value.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> These units help estimate how much the observations of an individual series can vary around its forecast.</para>
    /// </remarks>
    public int LocalHiddenDimension { get; set; } = 5;

    /// <summary>Gets or sets the number of recurrent layers of the global factor network.</summary>
    /// <value>Defaults to 1, the paper's value.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each extra layer processes the patterns found by the preceding layer. Start with one shared layer.</para>
    /// </remarks>
    public int NumFactorLayers { get; set; } = 1;

    /// <summary>Gets or sets the number of recurrent layers of the local noise network.</summary>
    /// <value>Defaults to 1, the paper's value.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A second layer can model more complicated changes in uncertainty over time. It also adds training work.</para>
    /// </remarks>
    public int NumLocalLayers { get; set; } = 1;

    /// <summary>Gets or sets the recurrent cell of both networks.</summary>
    /// <value>Defaults to <see cref="RecurrentCellType.Lstm"/>, as in the paper.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both networks use this kind of memory to carry information between time steps. Choose LSTM to match the paper.</para>
    /// </remarks>
    public RecurrentCellType CellType { get; set; } = RecurrentCellType.Lstm;

    /// <summary>Gets or sets the number of different series the model is trained on.</summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para>
    /// Above 1, the last input feature holds the index of the series, from 0 to <c>NumSeries - 1</c>, the same at every
    /// step of a window. Each series then has an embedding of its own, which gives its factor loadings and is an input
    /// of its noise network.
    /// </para>
    /// <para><b>For Beginners:</b> Every shop, sensor or product reacts to the shared patterns with its own strength.
    /// To learn those strengths, the model has to know which series a window comes from.</para>
    /// </remarks>
    public int NumSeries { get; set; } = 1;

    /// <summary>Gets or sets the size of the learned vector that describes a series.</summary>
    /// <value>Defaults to 10, the value of the official code.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each series gets this many learned numbers. They describe how the series responds to the shared patterns.</para>
    /// </remarks>
    public int SeriesEmbeddingDimension { get; set; } = 10;

    /// <summary>Gets or sets whether the forecast is the exponential of the weighted factors.</summary>
    /// <value>Defaults to <c>false</c>: the fixed effect is the weighted sum of the factors, as in the paper.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The official code uses the exponential, which suits data that is always positive,
    /// such as sales. It can't forecast negative values.</para>
    /// </remarks>
    public bool ExponentialFixedEffect { get; set; }

    /// <summary>Gets or sets a value added to the noise scale of every step.</summary>
    /// <value>Defaults to 0, as in the official code.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> On data that can be forecast almost perfectly, the noise scale shrinks towards zero
    /// and the training loss can become unstable. A small value such as 1e-6 prevents that.</para>
    /// </remarks>
    public double MinimumNoiseScale { get; set; }

    /// <summary>Gets or sets the dropout rate after every recurrent layer.</summary>
    /// <value>Defaults to 0: neither the paper nor the official code uses dropout.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A rate of 0.1 randomly drops about one in ten recurrent outputs during training. Use zero to keep them all.</para>
    /// </remarks>
    public double DropoutRate { get; set; }

    /// <summary>Gets or sets the learning rate of the default Adam optimizer.</summary>
    /// <value>Defaults to 0.001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how far Adam moves the weights at each update. Try a smaller value if the loss keeps jumping.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>Gets or sets the weight decay of the default optimizer, added to the gradient as an L2 penalty.</summary>
    /// <value>Defaults to 1e-8, the value of the official code. 0 turns it off.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This penalty encourages smaller weights. Set it to zero to let only the training data drive the updates.</para>
    /// </remarks>
    public double WeightDecay { get; set; } = 1e-8;

    /// <summary>Gets or sets the largest absolute value of a single gradient entry in the default optimizer.</summary>
    /// <value>Defaults to 10, the value of the official code. 0 turns clipping off.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A limit of 10 keeps each gradient entry between -10 and 10. This helps contain unusually large updates.</para>
    /// </remarks>
    public double MaxGradientValue { get; set; } = 10.0;

    /// <summary>Gets or sets the number of passes through the dataset when the default optimizer drives a fit.
    /// A direct <c>Train</c> call always takes one step on the supplied batch.</summary>
    /// <value>Defaults to 100.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> One epoch visits the whole training set once. Monitor the error on held-out windows to decide when to stop.</para>
    /// </remarks>
    public int Epochs { get; set; } = 100;

    /// <summary>Gets or sets the windows per batch when the default optimizer partitions a training dataset.</summary>
    /// <value>Defaults to 32.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A batch of 32 combines 32 windows into one update. Smaller batches use less memory.</para>
    /// </remarks>
    public int BatchSize { get; set; } = 32;
}
