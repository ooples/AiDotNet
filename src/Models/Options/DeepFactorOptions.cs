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
    public DeepFactorOptions(DeepFactorOptions<T> other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        Seed = other.Seed;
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
    public int LookbackWindow { get; set; } = 168;

    /// <summary>Gets or sets the number of time steps to forecast.</summary>
    /// <value>Defaults to 24.</value>
    public int ForecastHorizon { get; set; } = 24;

    /// <summary>Gets or sets the number of global factors.</summary>
    /// <value>Defaults to 10, the paper's value.</value>
    /// <remarks><b>For Beginners:</b> How many shared patterns the model may use, such as the daily rhythm or a holiday effect.</remarks>
    public int NumFactors { get; set; } = 10;

    /// <summary>Gets or sets the number of units per layer of the global factor network.</summary>
    /// <value>Defaults to 50, the paper's value.</value>
    public int FactorHiddenDimension { get; set; } = 50;

    /// <summary>Gets or sets the number of units per layer of the local noise network.</summary>
    /// <value>Defaults to 5, the paper's value.</value>
    public int LocalHiddenDimension { get; set; } = 5;

    /// <summary>Gets or sets the number of recurrent layers of the global factor network.</summary>
    /// <value>Defaults to 1, the paper's value.</value>
    public int NumFactorLayers { get; set; } = 1;

    /// <summary>Gets or sets the number of recurrent layers of the local noise network.</summary>
    /// <value>Defaults to 1, the paper's value.</value>
    public int NumLocalLayers { get; set; } = 1;

    /// <summary>Gets or sets the recurrent cell of both networks.</summary>
    /// <value>Defaults to <see cref="RecurrentCellType.Lstm"/>, as in the paper.</value>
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
    [AiDotNet.Attributes.OptionBehaviourExempt("Above 1 the model needs an input feature with the index of the series, which the generated window of one feature lacks; DeepFactorReferenceTests trains with three series.")]
    public int NumSeries { get; set; } = 1;

    /// <summary>Gets or sets the size of the learned vector that describes a series.</summary>
    /// <value>Defaults to 10, the value of the official code.</value>
    public int SeriesEmbeddingDimension { get; set; } = 10;

    /// <summary>Gets or sets whether the forecast is the exponential of the weighted factors.</summary>
    /// <value>Defaults to <c>false</c>: the fixed effect is the weighted sum of the factors, as in the paper.</value>
    /// <remarks><b>For Beginners:</b> The official code uses the exponential, which suits data that is always positive,
    /// such as sales. It can't forecast negative values.</remarks>
    public bool ExponentialFixedEffect { get; set; }

    /// <summary>Gets or sets a value added to the noise scale of every step.</summary>
    /// <value>Defaults to 0, as in the official code.</value>
    /// <remarks><b>For Beginners:</b> On data that can be forecast almost perfectly, the noise scale shrinks towards zero
    /// and the training loss can become unstable. A small value such as 1e-6 prevents that.</remarks>
    public double MinimumNoiseScale { get; set; }

    /// <summary>Gets or sets the dropout rate after every recurrent layer.</summary>
    /// <value>Defaults to 0: neither the paper nor the official code uses dropout.</value>
    public double DropoutRate { get; set; }

    /// <summary>Gets or sets the learning rate of the default Adam optimizer.</summary>
    /// <value>Defaults to 0.001.</value>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>Gets or sets the weight decay of the default optimizer, added to the gradient as an L2 penalty.</summary>
    /// <value>Defaults to 1e-8, the value of the official code. 0 turns it off.</value>
    public double WeightDecay { get; set; } = 1e-8;

    /// <summary>Gets or sets the largest absolute value of a single gradient entry in the default optimizer.</summary>
    /// <value>Defaults to 10, the value of the official code. 0 turns clipping off.</value>
    public double MaxGradientValue { get; set; } = 10.0;

    /// <summary>Gets or sets the number of passes over the training data of the default optimizer.</summary>
    /// <value>Defaults to 100.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("Counts the passes of a training run by the builder; the generated test takes single steps. DeepFactorReferenceTests trains through the builder.")]
    public int Epochs { get; set; } = 100;

    /// <summary>Gets or sets the number of windows per training step of the default optimizer.</summary>
    /// <value>Defaults to 32.</value>
    [AiDotNet.Attributes.OptionBehaviourExempt("Splits the windows of a training run by the builder; the generated test takes single steps on one window. DeepFactorReferenceTests trains through the builder.")]
    public int BatchSize { get; set; } = 32;
}
