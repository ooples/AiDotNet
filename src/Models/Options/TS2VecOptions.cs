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
    }

    /// <summary>Number of past time steps the model reads as context.</summary>
    public int ContextLength { get; set; } = 200;
    /// <summary>Number of future time steps to forecast.</summary>
    public int ForecastHorizon { get; set; } = 96;
    /// <summary>Width of the encoder's hidden representations.</summary>
    public int HiddenDimension { get; set; } = 64;
    /// <summary>Size of each time step's output representation.</summary>
    public int OutputDimension { get; set; } = 320;
    /// <summary>Number of dilated residual blocks of the encoder, before the one that widens to
    /// <see cref="OutputDimension"/>. Block i has dilation 2^i.</summary>
    public int NumLayers { get; set; } = 10;
    /// <summary>Weight of the temporal contrastive loss: 0.5, as in hierarchical_contrastive_loss (alpha = 0.5) of the
    /// authors' models/losses.py.</summary>
    public double TemporalContrastiveWeight { get; set; } = 0.5;
    /// <summary>Weight of the instance-wise contrastive loss, 0.5 likewise. It needs two or more series in a batch.</summary>
    public double InstanceContrastiveWeight { get; set; } = 0.5;

    /// <inheritdoc/>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when a size is not positive, the context has fewer than two
    /// steps, the encoder has more than 29 blocks, a contrastive weight is negative or not finite, or the dropout rate is
    /// not in [0, 1).</exception>
    public override void Validate()
    {
        base.Validate();
        if (ContextLength < 2)
            throw new ArgumentOutOfRangeException(nameof(ContextLength), ContextLength, "TS2Vec contrasts steps, so it needs two or more.");
        Guard.Positive(ForecastHorizon, nameof(ForecastHorizon));
        Guard.Positive(HiddenDimension, nameof(HiddenDimension));
        Guard.Positive(OutputDimension, nameof(OutputDimension));
        if (NumLayers < 1 || NumLayers > 29)
            throw new ArgumentOutOfRangeException(nameof(NumLayers), NumLayers, "The dilation doubles with each block, so 1 to 29 blocks fit.");
        RequireWeight(TemporalContrastiveWeight, nameof(TemporalContrastiveWeight));
        RequireWeight(InstanceContrastiveWeight, nameof(InstanceContrastiveWeight));
    }

    private static void RequireWeight(double weight, string name)
    {
        if (weight < 0 || double.IsNaN(weight) || double.IsInfinity(weight))
            throw new ArgumentOutOfRangeException(name, weight, "A contrastive weight must be finite and non-negative.");
    }
}
