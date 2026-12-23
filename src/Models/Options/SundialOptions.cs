using System;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Sundial, a generative time series foundation model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// Sundial is a decoder-only transformer over patches of a series. A small flow-matching network turns the
/// representation of the last patch into sampled forecasts, so a forecast is a distribution, not one line. The defaults are
/// the released 128M-parameter base model.
/// </para>
/// <para><b>For Beginners:</b> Sundial draws several possible futures for a series. The middle one is the point forecast, and
/// their spread shows how certain the model is. Pick a published size with <see cref="ModelSize"/>, or set the dimensions
/// yourself for a smaller model.
/// </para>
/// <para>
/// <b>Reference:</b> Liu et al., "Sundial: A Family of Highly Capable Time Series Foundation Models", 2025.
/// https://arxiv.org/abs/2502.00816
/// </para>
/// </remarks>
[PaperDefault(nameof(DropoutRate), 0.1, Source = "Released configuration, dropout_rate")]
public class SundialOptions<T> : TimeSeriesFoundationModelOptions
{
    private FoundationModelSize _modelSize = FoundationModelSize.Base;
    private int? _hiddenDimension;
    private int? _numLayers;
    private int? _numHeads;
    private int? _intermediateSize;
    private int? _flowLossDepth;

    /// <summary>
    /// Initializes the options with the published base model's settings.
    /// </summary>
    public SundialOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>
    /// Initializes the options by copying another instance.
    /// </summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public SundialOptions(SundialOptions<T> other) : base(other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        _modelSize = other._modelSize;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _intermediateSize = other._intermediateSize;
        _flowLossDepth = other._flowLossDepth;
        ContextLength = other.ContextLength;
        ForecastHorizon = other.ForecastHorizon;
        PatchLength = other.PatchLength;
        PredictionLength = other.PredictionLength;
        NumSamples = other.NumSamples;
        NumSamplingSteps = other.NumSamplingSteps;
        FlowLossDimension = other.FlowLossDimension;
        FlowBatchMultiplier = other.FlowBatchMultiplier;
        FlowPrediction = other.FlowPrediction;
        UseExactFlowVelocity = other.UseExactFlowVelocity;
        UseStepWeights = other.UseStepWeights;
    }

    /// <summary>
    /// Gets or sets the published model size, which supplies every dimension that is not set explicitly.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Base"/>. Sundial is published as Small, Base and Large.</value>
    /// <remarks>
    /// It decides <see cref="HiddenDimension"/>, <see cref="NumLayers"/>, <see cref="NumHeads"/>,
    /// <see cref="IntermediateSize"/> and <see cref="FlowLossDepth"/>. A dimension you set yourself is kept, whichever is
    /// set first.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown for a size Sundial is not published in.</exception>
    [OptionBehaviourExempt("It only supplies dimensions left unset; a quick test sets them all, because the smallest published size has 32 million parameters.")]
    public FoundationModelSize ModelSize
    {
        get => _modelSize;
        set
        {
            if (value is not (FoundationModelSize.Small or FoundationModelSize.Base or FoundationModelSize.Large))
                throw new ArgumentOutOfRangeException(nameof(value), value, "Sundial is published as Small, Base and Large.");
            _modelSize = value;
        }
    }

    private int Published(int small, int middle, int large) => _modelSize switch
    {
        FoundationModelSize.Small => small,
        FoundationModelSize.Large => large,
        _ => middle,
    };

    /// <summary>
    /// Gets or sets the context length: the past values the model reads.
    /// </summary>
    /// <value>Defaults to 2880. A longer history is cut to its last values and a shorter one is accepted.</value>
    [PaperDefault(2880, Source = "Table 5, T")]
    public int ContextLength { get; set; } = 2880;

    /// <summary>
    /// Gets or sets the forecast horizon: the future values a forecast returns.
    /// </summary>
    /// <value>Defaults to 96. The model is not tied to it; see <see cref="PredictionLength"/>.</value>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the patch length: the consecutive values that form one token.
    /// </summary>
    /// <value>Defaults to 16.</value>
    [PaperDefault(16, Source = "Table 5, P")]
    public int PatchLength { get; set; } = 16;

    /// <summary>
    /// Gets or sets how many future values one token predicts at once.
    /// </summary>
    /// <value>Defaults to 720.</value>
    /// <remarks>
    /// A shorter <see cref="ForecastHorizon"/> cuts the forecast. A longer one feeds the median forecast back as context and
    /// predicts again.
    /// </remarks>
    [PaperDefault(720, Source = "Table 5, F")]
    public int PredictionLength { get; set; } = 720;

    /// <summary>
    /// Gets or sets the transformer's width.
    /// </summary>
    /// <value>Defaults to the published width of <see cref="ModelSize"/>, 768 for Base.</value>
    [PaperDefault(768, Source = "Table 5, D, Base")]
    public int HiddenDimension
    {
        get => _hiddenDimension ?? Published(512, 768, 1024);
        set => _hiddenDimension = value;
    }

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>Defaults to the published depth of <see cref="ModelSize"/>, 12 for Base.</value>
    [PaperDefault(12, Source = "Table 5, L, Base")]
    public int NumLayers
    {
        get => _numLayers ?? Published(6, 12, 24);
        set => _numLayers = value;
    }

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>Defaults to the published count of <see cref="ModelSize"/>, 12 for Base.</value>
    [PaperDefault(12, Source = "Table 5, H, Base")]
    public int NumHeads
    {
        get => _numHeads ?? Published(8, 12, 16);
        set => _numHeads = value;
    }

    /// <summary>
    /// Gets or sets the inner width of the feed-forward networks and of the patch embedding.
    /// </summary>
    /// <value>Defaults to the published width of <see cref="ModelSize"/>, 3072 for Base.</value>
    [PaperDefault(3072, Source = "Table 5, D_ff, Base")]
    public int IntermediateSize
    {
        get => _intermediateSize ?? Published(2048, 3072, 4096);
        set => _intermediateSize = value;
    }

    /// <summary>
    /// Gets or sets the number of residual blocks in the flow-matching network.
    /// </summary>
    /// <value>Defaults to the published depth of <see cref="ModelSize"/>: 3 for Small and Base, 6 for Large.</value>
    [PaperDefault(3, Source = "Table 5, L_tf, Base")]
    public int FlowLossDepth
    {
        get => _flowLossDepth ?? Published(3, 3, 6);
        set => _flowLossDepth = value;
    }

    /// <summary>
    /// Gets or sets the width of the flow-matching network.
    /// </summary>
    /// <value>Defaults to null, which uses <see cref="HiddenDimension"/> as every published size does.</value>
    public int? FlowLossDimension { get; set; }

    /// <summary>
    /// Gets or sets how many future paths a forecast samples.
    /// </summary>
    /// <value>Defaults to 20.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The point forecast is the median of these paths and the quantiles are read from them. More
    /// paths give steadier quantiles and take longer.</para>
    /// </remarks>
    [PaperDefault(20, Source = "Appendix B: 20 samples on FEV, 100 on GIFT-Eval")]
    public int NumSamples { get; set; } = 20;

    /// <summary>
    /// Gets or sets the number of steps from noise to forecast.
    /// </summary>
    /// <value>Defaults to 50.</value>
    [PaperDefault(50, Source = "Appendix B, K")]
    public int NumSamplingSteps { get; set; } = 50;

    /// <summary>
    /// Gets or sets how many noise draws each token is trained on per step.
    /// </summary>
    /// <value>Defaults to 4, the released code's value.</value>
    public int FlowBatchMultiplier { get; set; } = 4;

    /// <summary>
    /// Gets or sets what the flow-matching network predicts.
    /// </summary>
    /// <value>Defaults to <see cref="FlowPredictionTarget.Sample"/>, which the released weights need.</value>
    /// <remarks>
    /// The paper's equation 8 predicts the velocity; the released code predicts the forecast itself and subtracts the
    /// starting noise while sampling.
    /// </remarks>
    public FlowPredictionTarget FlowPrediction { get; set; } = FlowPredictionTarget.Sample;

    /// <summary>
    /// Gets or sets whether sampling follows the exact velocity of the flow instead of the released code's.
    /// </summary>
    /// <value>Defaults to false, the released sampler.</value>
    /// <remarks>
    /// <para>
    /// A network that predicts the forecast itself (<see cref="FlowPredictionTarget.Sample"/>) gives the velocity
    /// (prediction - current value) / (1 - time). The released sampler uses prediction - starting noise instead, which makes
    /// the sampled paths too alike: its prediction intervals are too narrow. Calculated for the ideal case of independent
    /// normal values and a perfect network, its 80 percent interval covers 45 percent of new values at 20 steps and 46
    /// percent at 50; with the exact velocity it covers 77 and 79 percent.
    /// </para>
    /// <para>
    /// The released weights show the same on real series (24 windows of the 7 columns of each data set, 50 steps): the 80
    /// percent interval covers 47 percent of the true values on both ETTh1 and ETTm1, and 77 and 75 percent with the exact
    /// velocity. The mean absolute error stays within 0.002, and the quantile loss falls from 0.164 to 0.152 and from 0.182
    /// to 0.169.
    /// </para>
    /// <para>
    /// Set this to true for the exact velocity. It works with the released weights, needs no retraining, and changes nothing
    /// when the network predicts velocities.
    /// </para>
    /// <para><b>For Beginners:</b> Turn this on when you need the forecast ranges to be honest about uncertainty; leave it off
    /// to get the same numbers as the published model.</para>
    /// </remarks>
    public bool UseExactFlowVelocity { get; set; }

    /// <summary>
    /// Gets or sets whether the training loss weights the k-th predicted step by 1 / k.
    /// </summary>
    /// <value>Defaults to true, as in the released code. The paper's equation 8 has no weights.</value>
    public bool UseStepWeights { get; set; } = true;

    /// <inheritdoc/>
    /// <exception cref="ArgumentException">Thrown when the heads do not divide the width into even parts.</exception>
    public override void Validate()
    {
        base.Validate();
        RequirePositive(ContextLength, nameof(ContextLength));
        RequirePositive(ForecastHorizon, nameof(ForecastHorizon));
        RequirePositive(PatchLength, nameof(PatchLength));
        RequirePositive(PredictionLength, nameof(PredictionLength));
        RequirePositive(HiddenDimension, nameof(HiddenDimension));
        RequirePositive(NumLayers, nameof(NumLayers));
        RequirePositive(NumHeads, nameof(NumHeads));
        RequirePositive(IntermediateSize, nameof(IntermediateSize));
        RequirePositive(FlowLossDepth, nameof(FlowLossDepth));
        RequirePositive(FlowLossDimension ?? HiddenDimension, nameof(FlowLossDimension));
        RequirePositive(NumSamples, nameof(NumSamples));
        RequirePositive(NumSamplingSteps, nameof(NumSamplingSteps));
        RequirePositive(FlowBatchMultiplier, nameof(FlowBatchMultiplier));
        if (FlowPrediction is not (FlowPredictionTarget.Sample or FlowPredictionTarget.Velocity))
            throw new ArgumentOutOfRangeException(nameof(FlowPrediction), FlowPrediction, "Unknown flow prediction target.");
        if (HiddenDimension % NumHeads != 0 || HiddenDimension / NumHeads % 2 != 0)
            throw new ArgumentException(
                $"HiddenDimension ({HiddenDimension}) divided by NumHeads ({NumHeads}) must be a whole, even number.", nameof(NumHeads));
        if (PatchLength > PredictionLength)
            throw new ArgumentException(
                $"PatchLength ({PatchLength}) must not exceed PredictionLength ({PredictionLength}): consecutive tokens would skip values.",
                nameof(PatchLength));
    }

    private static void RequirePositive(int value, string name)
    {
        if (value <= 0) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
    }
}
