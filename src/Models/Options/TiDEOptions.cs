using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Options for <see cref="AiDotNet.TimeSeries.TiDEModel{T}"/> — Time-series Dense Encoder (Das et al.,
/// "Long-term Forecasting with TiDE: Time-series Dense Encoder", TMLR 2023). A pure-MLP encoder/decoder
/// with a linear residual; on long-horizon benchmarks it matches or beats transformers at a fraction of
/// the cost: a dense residual encoder and decoder, a temporal decoder applied to every horizon step, and a
/// global linear residual from the lookback window to the horizon.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., <see cref="float"/> or <see cref="double"/>).</typeparam>
/// <remarks>
/// <para>
/// TiDE encodes the lookback window with a residual MLP block (Dense-ReLU-Dense-Dropout plus a linear skip) into a
/// latent vector of size <see cref="HiddenSize"/>, decodes it with a second residual block into
/// <see cref="DecoderOutputDim"/> values for each of the <see cref="ForecastHorizon"/> steps, maps each step's
/// vector to its forecast with a shared temporal-decoder residual block of width
/// <see cref="TemporalDecoderHiddenSize"/>, and adds a linear residual from the window to the whole horizon.
/// The defaults are those of the Darts reference implementation (one encoder and one decoder block, no layer
/// norm), trained with Adam on the mean squared error of every horizon step. Being an MLP, it captures non-linear structure that the purely-linear
/// DLinear/NLinear cannot, while remaining far cheaper than attention-based models.
/// </para>
/// <para><b>For Beginners:</b> this model squeezes the recent history through a small neural network
/// ("encoder") to a compact summary, expands that summary into the forecast ("decoder"), and also adds a
/// simple straight-line shortcut from the input so it never does worse than a linear model. The
/// <see cref="HiddenSize"/> knob sets how big that compact summary is.
/// </para>
/// <para>
/// Typical sizes: <see cref="LookbackWindow"/> 24–720, <see cref="HiddenSize"/> 128–1024,
/// <see cref="ForecastHorizon"/> the number of steps forecast directly at once.
/// </para>
/// <para><b>Reference:</b> Abhimanyu Das, Weihao Kong, Andrew Leach, Shaan Mathur, Rajat Sen, Rose Yu.
/// "Long-term Forecasting with TiDE: Time-series Dense Encoder." TMLR 2023. https://arxiv.org/abs/2304.08424
/// </para>
/// </remarks>
public class TiDEOptions<T> : TimeSeriesRegressionOptions<T>
{
    /// <summary>History length the encoder sees (input window).</summary>
    /// <value>Number of past time steps fed to the model. Default is 720, the look-back of the paper.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> how many recent observations the model looks at. Larger windows
    /// capture longer patterns but need more data. A shorter series is extended to the left by its first value.</para>
    /// </remarks>
    [PaperDefault(720, Source = "Das et al. 2023, Sec. 5: a look-back of 720 for all horizons; train.py: hist_len=720")]
    public int LookbackWindow { get; set; } = 720;

    /// <summary>Forecast horizon H: the number of steps the decoder emits at once.</summary>
    /// <value>Number of future time steps the model predicts at once. Default is 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> how far ahead to forecast in one pass. 1 predicts the next step; higher values
    /// train and predict several steps at once. Trained on a series (a one-column time index), each window learns
    /// the H values after it; trained on a matrix of windows with one target per row, only the first step has a
    /// target. A longer <c>Forecast</c> continues with the model's own forecasts, H steps at a time.</para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 1;

    /// <summary>Latent dimension of the MLP encoder (and decoder hidden width).</summary>
    /// <value>Number of hidden units in the encoder/decoder. Default is 256 (the authors' <c>hidden_size</c>).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> the size of the compact summary the encoder produces — the model's
    /// capacity knob. Larger values let it learn more complex patterns but increase parameters and the
    /// risk of overfitting on small datasets.</para>
    /// </remarks>
    [PaperDefault(256, Source = "Das et al. 2023, authors' google-research/tide/train.py: hidden_size=256")]
    public int HiddenSize { get; set; } = 256;

    /// <summary>Width p of the decoder's output for each horizon step, the temporal decoder's input.</summary>
    /// <value>Default is 4 (the authors' <c>decoder_output_dim</c>).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> the decoder writes a small vector of this size for every future step, and a
    /// shared small network turns each vector into that step's forecast.</para>
    /// </remarks>
    [PaperDefault(4, Source = "Das et al. 2023, authors' google-research/tide/train.py: decoder_output_dim=4")]
    public int DecoderOutputDim { get; set; } = 4;

    /// <summary>Hidden width of the temporal decoder, the residual block applied to every horizon step.</summary>
    /// <value>Default is 64 (the authors' <c>final_decoder_hidden</c>).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> After the decoder produces a small vector for each future step, one shared network
    /// turns each vector into that step's forecast. This is the width of its hidden layer: wider can model more
    /// complex step-to-forecast mappings, at the cost of more weights. The same network is reused for every step.</para>
    /// </remarks>
    [PaperDefault(64, Source = "Das et al. 2023, authors' google-research/tide/train.py: final_decoder_hidden=64")]
    public int TemporalDecoderHiddenSize { get; set; } = 64;

    /// <summary>Dropout probability after the second dense layer of each residual block, during training.</summary>
    /// <value>Default is 0 (the authors' <c>dropout_rate</c>).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> randomly zeroes this fraction of activations while training, which helps the
    /// model generalize; prediction never drops anything.</para>
    /// </remarks>
    [PaperDefault(0.0, Source = "Das et al. 2023, authors' google-research/tide/train.py: dropout_rate=0.0")]
    public double DropoutRate { get; set; } = 0.0;

    /// <summary>Adam's learning rate.</summary>
    /// <value>Default is 1e-4 (the authors' <c>learning_rate</c>).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> how big a step the model takes when updating its weights. Smaller is
    /// slower but more stable; larger trains faster but can overshoot.</para>
    /// <para>The authors tune the rate per data set, from 1e-5 to 1e-2.</para>
    /// </remarks>
    [PaperDefault(0.0001, Source = "Das et al. 2023, authors' google-research/tide/train.py: learning_rate=1e-4")]
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Number of full passes over the training data.</summary>
    /// <value>Default is 50.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> how many times the model sees the whole training set. Too many can
    /// lead to overfitting.</para>
    /// <para>The authors tune the rate per data set, from 1e-5 to 1e-2.</para>
    /// </remarks>
    [PaperDefault(100, Source = "Das et al. 2023, authors' google-research/tide/train.py: train_epochs=100")]
    public int Epochs { get; set; } = 100;

    /// <summary>Number of training samples processed per gradient update.</summary>
    /// <value>Default is 32.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> how many examples are averaged before each weight update. Larger
    /// batches are steadier; smaller batches update more often.</para>
    /// <para>The authors tune the rate per data set, from 1e-5 to 1e-2.</para>
    /// </remarks>
    [PaperDefault(512, Source = "Das et al. 2023, App. B.3: batchSize is fixed to 512")]
    public int BatchSize { get; set; } = 512;

    /// <summary>Creates a new <see cref="TiDEOptions{T}"/> with default values.</summary>
    public TiDEOptions() { }

    /// <summary>Creates a deep copy of an existing <see cref="TiDEOptions{T}"/>.</summary>
    /// <param name="other">The options instance to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public TiDEOptions(TiDEOptions<T> other)
    {
        if (other == null) { throw new ArgumentNullException(nameof(other)); }

        // Inherited properties — TimeSeriesRegressionOptions<T> has no copy constructor, so copy every
        // inherited setting explicitly; otherwise cloning silently resets them to their defaults.
        LagOrder = other.LagOrder;
        IncludeTrend = other.IncludeTrend;
        SeasonalPeriod = other.SeasonalPeriod;
        AutocorrelationCorrection = other.AutocorrelationCorrection;
        ModelType = other.ModelType;
        LossFunction = other.LossFunction;
        MaxPredictionAbsValue = other.MaxPredictionAbsValue;
        MaxTrainingTimeSeconds = other.MaxTrainingTimeSeconds;
        DecompositionMethod = other.DecompositionMethod;
        UseIntercept = other.UseIntercept;
        Seed = other.Seed;

        // TiDE-specific properties.
        LookbackWindow = other.LookbackWindow;
        ForecastHorizon = other.ForecastHorizon;
        HiddenSize = other.HiddenSize;
        DecoderOutputDim = other.DecoderOutputDim;
        TemporalDecoderHiddenSize = other.TemporalDecoderHiddenSize;
        DropoutRate = other.DropoutRate;
        LearningRate = other.LearningRate;
        Epochs = other.Epochs;
        BatchSize = other.BatchSize;
    }
}
