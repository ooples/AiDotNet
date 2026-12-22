using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for TS2Vec (Contrastive Learning of Universal Time Series Representations).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TS2Vec learns universal time series representations via hierarchical contrastive learning
/// across augmented context views, producing contextual representations at arbitrary granularities.
/// </para>
/// <para>
/// <b>Reference:</b> Yue et al., "TS2Vec: Towards Universal Representation of Time Series", AAAI 2022.
/// </para>
/// </remarks>
public class TS2VecOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>Creates options with the default values.</summary>
    public TS2VecOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>Creates a copy of another options instance.</summary>
    /// <param name="other">The options to copy.</param>
    public TS2VecOptions(TS2VecOptions<T> other) : base(other)
    {
        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        ContextLength = other.ContextLength; ForecastHorizon = other.ForecastHorizon;
        HiddenDimension = other.HiddenDimension; OutputDimension = other.OutputDimension;
        NumLayers = other.NumLayers;
        TemporalContrastiveWeight = other.TemporalContrastiveWeight;
        InstanceContrastiveWeight = other.InstanceContrastiveWeight;
        NumFeatures = other.NumFeatures;
    }

    /// <summary>Number of past time steps the model reads as context.</summary>
    public int ContextLength { get; set; } = 200;
    /// <summary>Number of future time steps to forecast.</summary>
    public int ForecastHorizon { get; set; } = 96;
    /// <summary>Width of the encoder's hidden representations.</summary>
    public int HiddenDimension { get; set; } = 64;
    /// <summary>Size of each time step's output representation.</summary>
    public int OutputDimension { get; set; } = 320;
    /// <summary>Number of hidden dilated convolution blocks of the encoder.</summary>
    /// <remarks>
    /// Block i looks 2^i steps apart. One more block follows and maps the hidden width to
    /// <see cref="OutputDimension"/>. At most 25.
    /// </remarks>
    public int NumLayers { get; set; } = 10;
    /// <summary>Weight of the temporal contrastive loss: a time step against the other steps of its series.</summary>
    /// <value>Defaults to 0.5, the published balance. 0 turns it off; negative values are refused.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Teaches the model to tell moments of one series apart. Raise it when what matters is
    /// how a series changes over time.</para>
    /// </remarks>
    public double TemporalContrastiveWeight { get; set; } = 0.5;
    /// <summary>Weight of the instance-wise contrastive loss: a series against the other series of the batch.</summary>
    /// <value>Defaults to 0.5, the published balance. 0 turns it off; negative values are refused.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Teaches the model to tell series apart. It needs at least two series in a training
    /// batch; with one it adds nothing. When both weights are 0 the encoder keeps its random start and only the forecast
    /// head learns.</para>
    /// </remarks>
    public double InstanceContrastiveWeight { get; set; } = 0.5;

    /// <summary>Gets or sets how many variables each time step has.</summary>
    /// <value>Defaults to 1. With more, series are [batch, time steps, variables] and so are the forecasts.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A single price history has 1 feature; open, high, low, close and volume together have
    /// 5. The model reads all of them at each step and forecasts all of them.</para>
    /// <para>The input projection of the paper reads every variable of a time step (Yue et al. 2022, Sec. 3.1).</para>
    /// </remarks>
    public int NumFeatures { get; set; } = 1;
}
