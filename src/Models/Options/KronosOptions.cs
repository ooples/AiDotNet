using System;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Kronos, a foundation model for candlestick (K-line) series.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// Kronos has two parts. A tokenizer turns each candle into a coarse and a fine code, and a decoder-only transformer
/// forecasts the next codes and draws from them. The defaults are the released base model with the paper's tokenizer.
/// </para>
/// <para><b>For Beginners:</b> Kronos reads candles much as a language model reads words. The tokenizer writes the
/// "words", and the forecaster samples several possible continuations. Pick a published size with <see cref="ModelSize"/>,
/// or set the dimensions yourself for a smaller model.
/// </para>
/// <para>
/// <b>Reference:</b> Shi et al., "Kronos: A Foundation Model for the Language of Financial Markets", 2025.
/// https://arxiv.org/abs/2508.02739
/// </para>
/// </remarks>
[PaperDefault(nameof(DropoutRate), 0.2, Source = "Table 5, feed-forward and residual dropout, base")]
public class KronosOptions<T> : TimeSeriesFoundationModelOptions
{
    private FoundationModelSize _modelSize = FoundationModelSize.Base;
    private int? _contextLength;
    private int? _hiddenDimension;
    private int? _numLayers;
    private int? _numHeads;
    private int? _intermediateSize;
    private double? _attentionDropoutRate;
    private double? _tokenDropoutRate;

    /// <summary>
    /// Initializes the options with the published base model's settings.
    /// </summary>
    public KronosOptions()
    {
    }

    private protected override double PublishedDropoutRate => Published(0.2, 0.25, 0.2);

    /// <summary>
    /// Initializes the options by copying another instance.
    /// </summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public KronosOptions(KronosOptions<T> other) : base(other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        _modelSize = other._modelSize;
        _contextLength = other._contextLength;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _intermediateSize = other._intermediateSize;
        ForecastHorizon = other.ForecastHorizon;
        ContextStride = other.ContextStride;
        NumCandlestickFeatures = other.NumCandlestickFeatures;
        NumSamples = other.NumSamples;
        Temperature = other.Temperature;
        TopP = other.TopP;
        TopK = other.TopK;
        InputClip = other.InputClip;
        CoarseBits = other.CoarseBits;
        FineBits = other.FineBits;
        TokenizerHiddenDimension = other.TokenizerHiddenDimension;
        TokenizerIntermediateSize = other.TokenizerIntermediateSize;
        TokenizerNumHeads = other.TokenizerNumHeads;
        TokenizerEncoderLayers = other.TokenizerEncoderLayers;
        TokenizerDecoderLayers = other.TokenizerDecoderLayers;
        CommitmentWeight = other.CommitmentWeight;
        SampleEntropyWeight = other.SampleEntropyWeight;
        CodebookEntropyWeight = other.CodebookEntropyWeight;
        EntropyScale = other.EntropyScale;
        _attentionDropoutRate = other._attentionDropoutRate;
        _tokenDropoutRate = other._tokenDropoutRate;
        UseTimeFeatures = other.UseTimeFeatures;
        TokenizerTrainingSteps = other.TokenizerTrainingSteps;
        UseTeacherForcing = other.UseTeacherForcing;
    }

    /// <summary>
    /// Gets or sets the published model size, which supplies every dimension that is not set explicitly.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Base"/>. Kronos is released as Mini, Small and Base.</value>
    /// <remarks>
    /// It decides <see cref="ContextLength"/>, <see cref="HiddenDimension"/>, <see cref="NumLayers"/>,
    /// <see cref="NumHeads"/> and <see cref="IntermediateSize"/>. A value you set yourself is kept, whichever is set first.
    /// The dropout rates and the default optimizer's learning rate and weight decay follow it too.
    /// The paper publishes no training settings for Mini: its learning rate and weight decay are those of Small, the nearest
    /// size, and its dropout rates come from its released configuration.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown for a size Kronos is not released in.</exception>
    [OptionBehaviourExempt("It only supplies dimensions left unset; a quick test sets them all, because the released sizes have millions of parameters.")]
    public FoundationModelSize ModelSize
    {
        get => _modelSize;
        set
        {
            if (value is not (FoundationModelSize.Mini or FoundationModelSize.Small or FoundationModelSize.Base))
                throw new ArgumentOutOfRangeException(nameof(value), value, "Kronos is released as Mini, Small and Base.");
            _modelSize = value;
        }
    }

    private TValue Published<TValue>(TValue mini, TValue small, TValue middle) => _modelSize switch
    {
        FoundationModelSize.Mini => mini,
        FoundationModelSize.Small => small,
        _ => middle,
    };

    /// <summary>
    /// Gets or sets the context length: the most candles the forecaster reads at once.
    /// </summary>
    /// <value>Defaults to the released value of <see cref="ModelSize"/>: 512, or 2048 for Mini.</value>
    /// <remarks>Generated candles count too, so the window slides when history and forecast together are longer.</remarks>
    public int ContextLength
    {
        get => _contextLength ?? Published(2048, 512, 512);
        set => _contextLength = value;
    }

    /// <summary>
    /// Gets or sets how many of the oldest candles are dropped at once when the context is full.
    /// </summary>
    /// <value>
    /// Defaults to 1, as in the released code. It must be smaller than <see cref="ContextLength"/>, or 1.
    /// </value>
    /// <remarks>
    /// <para>
    /// Forecasting reads its own forecasts back, so a long horizon fills the context. Each drop makes the model read the whole
    /// context again; the steps between two drops reuse the work of the step before. At a value of k one step in k reads it
    /// again, and a step may see up to k - 1 fewer candles.
    /// </para>
    /// <para><b>For Beginners:</b> Raise it when long forecasts are slow, for example to 64. The forecast changes slightly,
    /// because the model sees a little less history at some steps. It makes no difference while the history and the forecast
    /// together fit in the context.</para>
    /// </remarks>
    public int ContextStride { get; set; } = 1;

    /// <summary>
    /// Gets or sets the forecast horizon: the candles a forecast returns.
    /// </summary>
    /// <value>Defaults to 96.</value>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the forecaster's width.
    /// </summary>
    /// <value>Defaults to the released width of <see cref="ModelSize"/>, 832 for Base.</value>
    public int HiddenDimension
    {
        get => _hiddenDimension ?? Published(256, 512, 832);
        set => _hiddenDimension = value;
    }

    /// <summary>
    /// Gets or sets the number of transformer layers in the forecaster.
    /// </summary>
    /// <value>Defaults to the released depth of <see cref="ModelSize"/>, 12 for Base.</value>
    public int NumLayers
    {
        get => _numLayers ?? Published(4, 8, 12);
        set => _numLayers = value;
    }

    /// <summary>
    /// Gets or sets the number of attention heads in the forecaster's transformer.
    /// </summary>
    /// <value>Defaults to the released count of <see cref="ModelSize"/>, 16 for Base.</value>
    public int NumHeads
    {
        get => _numHeads ?? Published(4, 8, 16);
        set => _numHeads = value;
    }

    /// <summary>
    /// Gets or sets the inner width of the forecaster's feed-forward networks.
    /// </summary>
    /// <value>Defaults to the released width of <see cref="ModelSize"/>, 2048 for Base.</value>
    public int IntermediateSize
    {
        get => _intermediateSize ?? Published(512, 1024, 2048);
        set => _intermediateSize = value;
    }

    /// <summary>
    /// Gets or sets the number of values per candle.
    /// </summary>
    /// <value>Defaults to 6: open, high, low, close, volume and amount.</value>
    [PaperDefault(6, Source = "Appendix C: open, high, low, close, volume and amount")]
    public int NumCandlestickFeatures { get; set; } = 6;

    /// <summary>
    /// Gets or sets how many future paths a forecast samples.
    /// </summary>
    /// <value>Defaults to 10.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The point forecast is the average of these paths, as in the released code. Quantiles are
    /// read from the same paths. More paths give steadier results and take longer.</para>
    /// </remarks>
    [PaperDefault(10, Source = "Table 6, N, price forecasting")]
    public int NumSamples { get; set; } = 10;

    /// <summary>
    /// Gets or sets the sampling temperature.
    /// </summary>
    /// <value>Defaults to 0.6. Lower values stay closer to the most likely path.</value>
    [PaperDefault(0.6, Source = "Table 6, T, price forecasting")]
    public double Temperature { get; set; } = 0.6;

    /// <summary>
    /// Gets or sets the probability mass nucleus sampling keeps.
    /// </summary>
    /// <value>Defaults to 0.9. 1 keeps every token.</value>
    [PaperDefault(0.9, Source = "Table 6, top-p, price forecasting")]
    public double TopP { get; set; } = 0.9;

    /// <summary>
    /// Gets or sets how many of the most likely tokens sampling keeps.
    /// </summary>
    /// <value>Defaults to 0, which turns it off. When set, it replaces <see cref="TopP"/>, as in the released code.</value>
    public int TopK { get; set; }

    /// <summary>
    /// Gets or sets the limit on normalized values: larger ones are cut to it.
    /// </summary>
    /// <value>Defaults to 5.</value>
    [PaperDefault(5.0, Source = "Appendix C: clipped to [-5, 5]")]
    public double InputClip { get; set; } = 5.0;

    /// <summary>
    /// Gets or sets the number of bits in a candle's coarse code.
    /// </summary>
    /// <value>Defaults to 10, a vocabulary of 1024.</value>
    [PaperDefault(10, Source = "Sec. 3.1, k1")]
    public int CoarseBits { get; set; } = 10;

    /// <summary>
    /// Gets or sets the number of bits in a candle's fine code.
    /// </summary>
    /// <value>Defaults to 10, a vocabulary of 1024.</value>
    [PaperDefault(10, Source = "Sec. 3.1, k2")]
    public int FineBits { get; set; } = 10;

    /// <summary>
    /// Gets or sets the tokenizer's width.
    /// </summary>
    /// <value>Defaults to 256.</value>
    [PaperDefault(256, Source = "Appendix C")]
    public int TokenizerHiddenDimension { get; set; } = 256;

    /// <summary>
    /// Gets or sets the inner width of the tokenizer's feed-forward networks.
    /// </summary>
    /// <value>Defaults to 512.</value>
    [PaperDefault(512, Source = "Appendix C")]
    public int TokenizerIntermediateSize { get; set; } = 512;

    /// <summary>
    /// Gets or sets the number of attention heads in the tokenizer.
    /// </summary>
    /// <value>Defaults to 4.</value>
    [PaperDefault(4, Source = "Appendix C")]
    public int TokenizerNumHeads { get; set; } = 4;

    /// <summary>
    /// Gets or sets the number of transformer layers in the tokenizer's encoder.
    /// </summary>
    /// <value>Defaults to 3. The released configuration says 4, but its code builds one fewer.</value>
    [PaperDefault(3, Source = "Appendix C")]
    public int TokenizerEncoderLayers { get; set; } = 3;

    /// <summary>
    /// Gets or sets the number of transformer layers in the tokenizer's decoder.
    /// </summary>
    /// <value>Defaults to 3. The released configuration says 4, but its code builds one fewer.</value>
    [PaperDefault(3, Source = "Appendix C")]
    public int TokenizerDecoderLayers { get; set; } = 3;

    /// <summary>
    /// Gets or sets the weight that pulls the tokenizer's latent values toward their codes.
    /// </summary>
    /// <value>Defaults to 0.05.</value>
    [PaperDefault(0.05, Source = "Appendix C, beta")]
    public double CommitmentWeight { get; set; } = 0.05;

    /// <summary>
    /// Gets or sets the weight of the entropy of each candle's code, which makes the tokenizer decide clearly.
    /// </summary>
    /// <value>Defaults to 1.</value>
    [PaperDefault(1.0, Source = "Appendix C, gamma0")]
    public double SampleEntropyWeight { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the weight of the entropy over all candles, which makes the tokenizer use every code.
    /// </summary>
    /// <value>Defaults to 1.1.</value>
    [PaperDefault(1.1, Source = "Appendix C, gamma")]
    public double CodebookEntropyWeight { get; set; } = 1.1;

    /// <summary>
    /// Gets or sets the scale of both entropy terms together.
    /// </summary>
    /// <value>Defaults to 0.05.</value>
    [PaperDefault(0.05, Source = "Appendix C, zeta")]
    public double EntropyScale { get; set; } = 0.05;

    /// <summary>
    /// Gets or sets the dropout rate on the forecaster's attention weights.
    /// </summary>
    /// <value>Defaults to 0.1 for the small size and to 0 for the others. <c>DropoutRate</c> covers the feed-forward and residual
    /// dropout; it defaults to 0.25 for the small size and to 0.2 for the others.</value>
    [PaperDefault(0.0, Source = "Table 5, base")]
    public double AttentionDropoutRate
    {
        get => _attentionDropoutRate ?? Published(0.0, 0.1, 0.0);
        set => _attentionDropoutRate = value;
    }

    /// <summary>
    /// Gets or sets the dropout rate on the token embeddings.
    /// </summary>
    /// <value>Defaults to 0.1 for the small size and to 0 for the others.</value>
    [PaperDefault(0.0, Source = "Table 5, base")]
    public double TokenDropoutRate
    {
        get => _tokenDropoutRate ?? Published(0.0, 0.1, 0.0);
        set => _tokenDropoutRate = value;
    }

    /// <summary>
    /// Gets or sets whether the forecaster has embeddings for the minute, hour, weekday, day and month.
    /// </summary>
    /// <value>Defaults to true.</value>
    /// <remarks>
    /// They are used when the input carries the five calendar columns; see <c>Kronos.CalendarFeatures</c>. Input without
    /// them is still accepted.
    /// </remarks>
    [PaperDefault(true, Source = "Appendix C, temporal embeddings")]
    public bool UseTimeFeatures { get; set; } = true;

    /// <summary>
    /// Gets or sets how many of the first training steps train the tokenizer, before it is frozen and the forecaster trains.
    /// </summary>
    /// <value>
    /// Defaults to 1000. Zero keeps the tokenizer as it is, which suits a loaded one. Null trains both in every step.
    /// </value>
    /// <remarks>
    /// <para>
    /// The paper trains the tokenizer first but does not state for how long, so the number is this library's choice. Training
    /// both in every step is not in the paper. The count includes steps from earlier training runs of the same model.
    /// </para>
    /// <para><b>For Beginners:</b> The forecaster can only learn once the tokenizer is ready. A training run that ends during
    /// these first steps leaves the forecaster untrained, and forecasting then throws an error.</para>
    /// </remarks>
    public int? TokenizerTrainingSteps { get; set; } = 1000;

    /// <summary>
    /// Gets or sets whether training teaches the fine code next to the true coarse code instead of one drawn from the model.
    /// </summary>
    /// <value>Defaults to false, the published training.</value>
    /// <remarks>
    /// <para>
    /// The fine code is predicted from the coarse code of the same candle. The paper and the released training draw that coarse
    /// code from the model, so training meets the same mistakes as sampling. When the next candle is hard to predict, the drawn
    /// code is mostly wrong and says little about the true fine code. The model then learns only weakly which fine code belongs
    /// to which coarse code, the sampled paths vary too little, and prediction intervals are too narrow.
    /// </para>
    /// <para>
    /// Set this to true for intervals that match the uncertainty better. The released model has the same switch
    /// (<c>use_teacher_forcing</c>), but the released training leaves it off. It acts only while training: weights that are
    /// already trained forecast the same either way. <see cref="Temperature"/> below 1 and <see cref="TopP"/> below 1 narrow
    /// the intervals as well; set both to 1 to sample from the learned distribution itself.
    /// </para>
    /// <para>
    /// Measured with a small model on independent normal values, sampling with both at 1, over four seeds: the 80 percent
    /// interval covers 57 to 66 percent of new values with the published training, and 72 to 87 percent with this set.
    /// </para>
    /// <para><b>For Beginners:</b> Turn this on when you train the model yourself and need honest forecast ranges.</para>
    /// </remarks>
    public bool UseTeacherForcing { get; set; }

    /// <inheritdoc/>
    /// <exception cref="ArgumentException">Thrown when the heads do not divide a width into even parts.</exception>
    public override void Validate()
    {
        base.Validate();
        RequirePositive(ContextLength, nameof(ContextLength));
        RequirePositive(ForecastHorizon, nameof(ForecastHorizon));
        RequirePositive(HiddenDimension, nameof(HiddenDimension));
        RequirePositive(NumLayers, nameof(NumLayers));
        RequirePositive(NumHeads, nameof(NumHeads));
        RequirePositive(IntermediateSize, nameof(IntermediateSize));
        RequirePositive(NumCandlestickFeatures, nameof(NumCandlestickFeatures));
        RequirePositive(NumSamples, nameof(NumSamples));
        RequirePositive(TokenizerHiddenDimension, nameof(TokenizerHiddenDimension));
        RequirePositive(TokenizerIntermediateSize, nameof(TokenizerIntermediateSize));
        RequirePositive(TokenizerNumHeads, nameof(TokenizerNumHeads));
        RequirePositive(TokenizerEncoderLayers, nameof(TokenizerEncoderLayers));
        RequirePositive(TokenizerDecoderLayers, nameof(TokenizerDecoderLayers));
        RequireRange(CoarseBits, 1, 16, nameof(CoarseBits));
        RequireRange(FineBits, 1, 16, nameof(FineBits));
        if (ContextStride < 1 || (ContextStride > 1 && ContextStride >= ContextLength))
            throw new ArgumentOutOfRangeException(
                nameof(ContextStride), ContextStride, $"ContextStride must be at least 1 and smaller than ContextLength ({ContextLength}).");
        if (TopK < 0) throw new ArgumentOutOfRangeException(nameof(TopK), TopK, "TopK must be zero (off) or positive.");
        if (!(Temperature > 0.0) || double.IsInfinity(Temperature))
            throw new ArgumentOutOfRangeException(nameof(Temperature), Temperature, "The temperature must be positive and finite.");
        if (!(TopP > 0.0 && TopP <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(TopP), TopP, "TopP must be in (0, 1].");
        if (!(InputClip > 0.0))
            throw new ArgumentOutOfRangeException(nameof(InputClip), InputClip, "The clip limit must be positive.");
        RequireWeight(CommitmentWeight, nameof(CommitmentWeight));
        RequireWeight(SampleEntropyWeight, nameof(SampleEntropyWeight));
        RequireWeight(CodebookEntropyWeight, nameof(CodebookEntropyWeight));
        RequireWeight(EntropyScale, nameof(EntropyScale));
        RequireRate(AttentionDropoutRate, nameof(AttentionDropoutRate));
        RequireRate(TokenDropoutRate, nameof(TokenDropoutRate));
        if (TokenizerTrainingSteps < 0)
            throw new ArgumentOutOfRangeException(
                nameof(TokenizerTrainingSteps), TokenizerTrainingSteps, "The tokenizer's training steps must be zero, positive or null.");
        RequireEvenHeads(HiddenDimension, NumHeads, nameof(HiddenDimension), nameof(NumHeads));
        RequireEvenHeads(TokenizerHiddenDimension, TokenizerNumHeads, nameof(TokenizerHiddenDimension), nameof(TokenizerNumHeads));
        if (HiddenDimension % 8 != 0)
            throw new ArgumentException(
                $"HiddenDimension ({HiddenDimension}) must be a multiple of 8: the layer that links the fine code to the coarse one has 4 heads.",
                nameof(HiddenDimension));
    }

    private static void RequirePositive(int value, string name)
    {
        if (value <= 0) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
    }

    private static void RequireRange(int value, int least, int most, string name)
    {
        if (value < least || value > most)
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be from {least} to {most}.");
    }

    private static void RequireWeight(double value, string name)
    {
        if (!(value >= 0.0) || double.IsInfinity(value))
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be finite and not negative.");
    }

    private static void RequireRate(double value, string name)
    {
        if (!(value >= 0.0 && value < 1.0))
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be in [0, 1).");
    }

    private static void RequireEvenHeads(int width, int heads, string widthName, string headsName)
    {
        if (width % heads != 0 || width / heads % 2 != 0)
            throw new ArgumentException($"{widthName} ({width}) divided by {headsName} ({heads}) must be a whole, even number.", headsName);
    }
}
