using System;
using AiDotNet.TimeSeries;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for <c>Finance.Forecasting.Foundation.Chronos</c>, the tensor-API Chronos-T5 (Ansari et al.
/// 2024). It shares its network, and so its <see cref="T5"/> settings, with
/// <see cref="AiDotNet.TimeSeries.ChronosFoundationModel{T}"/>. The defaults are Chronos-T5 (Small) and the paper's
/// training recipe.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
public class ChronosFinanceOptions<T> : TimeSeriesFoundationModelOptions
{
    private ChronosT5Settings _t5 = new();

    /// <summary>Initializes the options with the defaults, the released configurations' dropout rate of 0.1
    /// included.</summary>
    public ChronosFinanceOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>Copies <paramref name="other"/>, its <see cref="T5"/> settings included.</summary>
    public ChronosFinanceOptions(ChronosFinanceOptions<T> other)
        : base(other)
    {
        _t5 = new ChronosT5Settings(other.T5);
        Trend = other.Trend;
    }

    /// <summary>Takes the <see cref="ChronosOptions{T}.T5"/> settings, dropout rate and seed of
    /// <paramref name="other"/>, such as options read by <see cref="ChronosOptions{T}.FromPretrainedConfig"/>.</summary>
    public ChronosFinanceOptions(ChronosOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        _t5 = new ChronosT5Settings(other.T5);
        Seed = other.Seed;
        DropoutRate = other.DropoutRate;
    }

    /// <summary>The network's sizes and its tokenizer, decoding and training settings.</summary>
    /// <value>A non-null configuration with the Chronos-T5 Small defaults.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use these settings to choose how much history to read, how many steps
    /// to predict, and how large a network to train. Each model copies these settings when constructed.
    /// Later edits apply only to models you build after those edits.</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when set to null.</exception>
    public ChronosT5Settings T5
    {
        get => _t5;
        set => _t5 = value ?? throw new ArgumentNullException(nameof(value));
    }

    /// <summary>
    /// The trend taken out of each context before it is tokenized and put back into its forecast.
    /// </summary>
    /// <value>Defaults to <see cref="AiDotNet.Enums.AutoRegressiveTrend.None"/>: the published model, which reads the
    /// values as they are.</value>
    /// <remarks>
    /// <para>The slope is fitted to the context alone (to its observed values), in training as in forecasting.
    /// <see cref="AiDotNet.Enums.AutoRegressiveTrend.ConstantAndLinear"/> always removes a line,
    /// <see cref="AiDotNet.Enums.AutoRegressiveTrend.Auto"/> only where the data support one, and
    /// <see cref="AiDotNet.Enums.AutoRegressiveTrend.Constant"/> removes nothing here, since the tokenizer already scales
    /// the level.</para>
    /// <para><b>For Beginners:</b> Chronos can only repeat values from a fixed range. For a series that keeps rising,
    /// removing the rise first and adding it back afterwards lets the forecast continue past that range.</para>
    /// </remarks>
    public AiDotNet.Enums.AutoRegressiveTrend Trend { get; set; } = AiDotNet.Enums.AutoRegressiveTrend.None;

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        T5.Validate();
    }
}
