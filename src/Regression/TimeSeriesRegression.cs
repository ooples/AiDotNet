using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Represents a time series regression model that incorporates temporal dependencies, trends, and seasonality.
/// </summary>
/// <remarks>
/// <para>
/// The TimeSeriesRegression class extends basic regression by accounting for the temporal structure of the data.
/// It can model autoregressive components (past values affecting future values), trend components (long-term
/// directional movement), and seasonal components (recurring patterns at fixed intervals).
/// </para>
/// <para>
/// When the configured time series model is univariate (ARIMA, the default, SARIMA, ARMA, AR, MA and the exponential
/// smoothing models read only the target), the model is a regression with time series errors:
/// <c>y[t] = β·d[t] + η[t]</c>, where <c>d[t]</c> is the design row (the features, their lags, the lagged targets,
/// the trend and the seasonal indicators) and the time series model describes the errors <c>η</c>. For ARIMA and
/// SARIMA, <c>β</c> is estimated jointly with the error model by exact maximum likelihood, as statsmodels'
/// <c>SARIMAX(exog=...)</c> and R's <c>Arima(xreg=...)</c> do; for the others it is the least squares fit. A model that
/// reads its regressors itself (ARIMAX, dynamic regression and the like) is given the design rows directly.
/// </para>
/// <para>
/// <see cref="TimeSeriesRegressionOptions{T}.Trend"/> sets the deterministic part: None fits neither a level nor a
/// linear trend (the inner model built from these options gets no constant), Constant a level only, ConstantAndLinear a
/// level and a linear trend column, and Auto leaves the trend column to
/// <see cref="TimeSeriesRegressionOptions{T}.IncludeTrend"/>. <see cref="TimeSeriesRegressionOptions{T}.MaxPredictionAbsValue"/>
/// caps every forecast in magnitude, before it is fed back as a lagged target. The inner model receives the loss and
/// early-stopping settings; the univariate inner models are estimated by maximum likelihood or least squares, with no
/// training loss to choose or epochs to stop, so a non-MSE loss or early stopping is rejected for them rather than
/// ignored. The number of features comes from the training matrix; a <see cref="TimeSeriesRegressionOptions{T}.NumFeatures"/>
/// set above its default of 1 must match it.
/// </para>
/// <para><b>For Beginners:</b> This class helps predict future values based on patterns in time-based data.
///
/// Think of it like weather forecasting:
/// - It looks at past weather patterns to predict future weather
/// - It can recognize long-term trends (like gradual warming)
/// - It can detect seasonal patterns (like winter being colder than summer)
/// - It accounts for how recent weather affects tomorrow's weather
///
/// This is useful for any data that changes over time, such as stock prices, website traffic,
/// energy consumption, or sales figures.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create time series regression with autoregressive and seasonal components
/// var options = new TimeSeriesRegressionOptions&lt;double&gt;();
/// var regularization = new L2Regularization&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;();
///
/// // Prepare historical data with temporal features
/// var features = new Matrix&lt;double&gt;(24, 3); // 24 observations, 3 features
/// var targets = new Vector&lt;double&gt;(new double[] { 112, 118, 132, 129, 121, 135,
///     148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140 });
///
/// // Train the model to capture trends, seasonality, and autoregressive patterns
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new TimeSeriesRegression&lt;double&gt;(options, regularization))
///     .Build(features, targets);
///
/// // Predict future values
/// var newFeatures = new Matrix&lt;double&gt;(1, 3);
/// var forecast = result.Predict(newFeatures);
/// // Result is available in the returned value
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control", "https://doi.org/10.1002/9781118619193")]
[CustomSerializationFormat]
public partial class TimeSeriesRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// The options that configure this time series regression model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field stores the configuration settings for the time series model, including lag order,
    /// seasonality settings, trend inclusion, and autocorrelation correction preferences.
    /// </para>
    /// <para><b>For Beginners:</b> This stores the settings that control how the model works:
    ///
    /// - How far back in time to look for patterns
    /// - Whether to look for long-term trends
    /// - Whether to account for seasonal patterns
    /// - How to handle special time-based relationships in the data
    ///
    /// These settings shape how the model analyzes and learns from your data.
    /// </para>
    /// </remarks>
    private readonly TimeSeriesRegressionOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// The underlying time series model that handles the core prediction logic.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field holds the specific time series model implementation (such as ARIMA, AR, MA) that
    /// is responsible for the core prediction functionality.
    /// </para>
    /// <para><b>For Beginners:</b> This is the actual prediction engine inside the regression model.
    /// 
    /// Different prediction engines work better for different types of data:
    /// - Some are good at data with short-term patterns
    /// - Others excel with long-term trends
    /// - Some balance both
    /// 
    /// The type of engine is determined by the options you provide when creating the model.
    /// </para>
    /// </remarks>
    private ITimeSeriesModel<T> _timeSeriesModel;

    /// <summary>
    /// The last <c>LagOrder</c> target values seen during training, oldest first.
    /// </summary>
    /// <remarks>
    /// The design matrix uses lagged targets as features, which are unknown when predicting on new
    /// data. These seed the recursive forecast so the first predicted rows have real history behind
    /// them rather than zeros.
    /// </remarks>
    private List<T> _trainingTargetTail = [];

    /// <summary>
    /// Number of prepared training rows, used to continue trend and seasonal clocks at prediction.
    /// </summary>
    private int _trainingRowCount;

    /// <summary>
    /// The autocorrelation the Cochrane-Orcutt correction removed, or zero when none was applied. The inner model is
    /// then fitted on <c>y[t] - rho * y[t - 1]</c> and <c>x[t] - rho * x[t - 1]</c>, and a prediction is turned back
    /// into a target with <c>rho</c> times the target before it.
    /// </summary>
    private T _quasiDifferenceRho;

    /// <summary>
    /// The last row of the training design matrix: what the first prediction row is quasi-differenced against.
    /// </summary>
    private Vector<T> _lastTrainingDesignRow = Vector<T>.Empty();

    // The regression coefficients over the design columns when the inner model is a univariate error model (see the
    // class remarks); empty when the inner model reads the design rows itself.
    private Vector<T> _regressionCoefficients = Vector<T>.Empty();

    // The last LagOrder rows of the training features, oldest first: the lagged features of the first forecast rows.
    private Matrix<T> _trainingFeatureTail = new(0, 0);

    /// <summary>
    /// Initializes a new instance of the TimeSeriesRegression class with specified options and optional regularization.
    /// </summary>
    /// <param name="options">Configuration options for the time series regression model.</param>
    /// <param name="regularization">Optional regularization method to prevent overfitting. If not provided, no regularization is applied.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new TimeSeriesRegression model with the specified options and regularization.
    /// It initializes the time series model according to the model type specified in the options.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up your time series prediction model with your chosen settings.
    /// 
    /// When creating a time series model:
    /// - The options parameter determines how the model will look for patterns in your data
    /// - The regularization parameter (optional) helps prevent the model from becoming too specialized to your training data
    /// 
    /// Think of it like configuring a new prediction tool before you start using it. The settings
    /// you choose will affect how well it works for your specific type of data.
    /// </para>
    /// </remarks>
    public TimeSeriesRegression()
        : this(new TimeSeriesRegressionOptions<T>())
    {
    }

    public TimeSeriesRegression(TimeSeriesRegressionOptions<T> options, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options;
        _timeSeriesModel = CreateErrorModel(options);
        _quasiDifferenceRho = NumOps.Zero;
    }

    /// <summary>
    /// The inner error model. MaxPredictionAbsValue bounds the combined forecast (error component plus regression
    /// part), which Predict clamps; the component itself keeps only its own numerical guard, so a large error
    /// component is not shrunk before it meets a regression term of the opposite sign.
    /// </summary>
    private static ITimeSeriesModel<T> CreateErrorModel(TimeSeriesRegressionOptions<T> options)
    {
        // The design already holds the linear trend. An error model with a trend of its own would fit it twice, so it gets
        // what Trend = Auto with IncludeTrend gives it.
        if (options.Trend == AutoRegressiveTrend.ConstantAndLinear)
        {
            options = TimeSeriesRegressionOptions<T>.CopyForModel(options);
            options.Trend = AutoRegressiveTrend.Auto;
            options.IncludeTrend = true;
        }

        var model = TimeSeriesModelFactory<T, Matrix<T>, Vector<T>>.CreateModel(options.ModelType, options);
        if (model is AiDotNet.TimeSeries.TimeSeriesModelBase<T> component) component.IsCombinedComponent = true;
        return model;
    }

    /// <summary>
    /// Trains the time series regression model on the provided data.
    /// </summary>
    /// <param name="x">Input feature matrix where each row is an observation and each column is a feature.</param>
    /// <param name="y">Target vector containing the values to predict.</param>
    /// <remarks>
    /// <para>
    /// This method prepares the input data by adding lagged features, trend, and seasonal components as specified
    /// in the options. It then trains the time series model on this prepared data and applies regularization
    /// and autocorrelation correction if configured.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model to recognize patterns in your data.
    /// 
    /// During training:
    /// - The data is prepared by adding time-related features
    /// - The model learns which patterns are most important for making predictions
    /// - Regularization may be applied to prevent the model from memorizing noise
    /// - Special corrections may be made for time-based patterns in the prediction errors
    /// 
    /// After training is complete, the model is ready to make predictions on new data.
    /// </para>
    /// </remarks>
    /// <summary>TimeSeriesRegression doesn't benefit from optimizer parameter injection.</summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector and anything pairing the two by
    /// length saw parameters the model claimed not to have.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        ValidateTrainingOptions(x);
        TrainingFeatureCount = x.Columns;

        _quasiDifferenceRho = NumOps.Zero;
        _lastTrainingDesignRow = Vector<T>.Empty();

        // Remember the tail of the training targets so prediction can seed its lag buffer with real
        // history instead of zeros.
        int tailStart = Math.Max(0, y.Length - Math.Max(_options.LagOrder, 1));
        _trainingTargetTail = [.. y.GetSubVector(tailStart, y.Length - tailStart)];
        int featureTailRows = Math.Min(Math.Max(_options.LagOrder, 0), x.Rows);
        _trainingFeatureTail = x.GetSubMatrix(x.Rows - featureTailRows, 0, featureTailRows, x.Columns);

        // Prepare the data
        Matrix<T> preparedX = PrepareInputData(x, y);
        _trainingRowCount = preparedX.Rows;
        Vector<T> preparedY = PrepareTargetData(y);

        // Train the time series model
        FitDesign(preparedX, preparedY, clockStart: 0);

        // Extract coefficients and apply regularization
        ExtractCoefficients();
        ApplyRegularization();

        if (_options.AutocorrelationCorrection)
        {
            ApplyAutocorrelationCorrection(preparedX, preparedY);
        }
    }

    /// <summary>
    /// Applies regularization to the model coefficients.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method applies the configured regularization technique to the model coefficients to prevent overfitting.
    /// Regularization helps the model generalize better to new, unseen data.
    /// </para>
    /// <para><b>For Beginners:</b> This method helps keep the model's predictions reasonable.
    /// 
    /// Regularization:
    /// - Prevents the model from relying too heavily on any single feature
    /// - Reduces the risk of the model becoming too specialized to your training data
    /// - Makes the model more robust when facing new data
    /// 
    /// It's similar to encouraging a student to solve problems using general principles 
    /// rather than memorizing specific answers.
    /// </para>
    /// </remarks>
    private void ApplyRegularization()
    {
        if (Coefficients != null && Regularization != null)
        {
            Coefficients = Regularization.Regularize(Coefficients);
        }
    }

    /// <summary>
    /// Applies autocorrelation correction to improve the model's handling of time-dependent error patterns.
    /// </summary>
    /// <param name="x">The prepared input feature matrix.</param>
    /// <param name="y">The prepared target vector.</param>
    /// <remarks>
    /// <para>
    /// This method implements the Cochrane-Orcutt procedure to correct for autocorrelation in the residuals.
    /// It iteratively estimates the autocorrelation coefficient and transforms the data accordingly until
    /// convergence or a maximum number of iterations is reached.
    /// </para>
    /// <para><b>For Beginners:</b> This method improves predictions by accounting for patterns in the prediction errors.
    /// 
    /// In time series data:
    /// - If today's prediction is too high, tomorrow's might also tend to be too high
    /// - This creates a pattern in the errors that can be corrected
    /// 
    /// This method:
    /// - Looks for patterns in how the predictions are wrong
    /// - Adjusts the model to account for these patterns
    /// - Repeats the process until the adjustments stop making significant improvements
    /// 
    /// It's like learning not just from the data itself, but also from your mistakes in predicting it.
    /// </para>
    /// </remarks>
    private void ApplyAutocorrelationCorrection(Matrix<T> x, Vector<T> y)
    {
        _quasiDifferenceRho = NumOps.Zero;
        _lastTrainingDesignRow = Vector<T>.Empty();
        if (x.Rows < 3)
        {
            return;
        }

        // The two-step Cochrane-Orcutt estimator: the serial correlation of the first fit's residuals, then one
        // refit on the quasi-differenced data. The loop this replaces refitted the inner model on quasi-differenced
        // targets and then measured residuals of the original targets against it, comparing values on two
        // different scales, and prediction returned the inner model's quasi-differenced output as if it were the
        // target: a series shifted by a constant c came back shifted by (1 - rho) * c.
        Vector<T> residuals = y.Subtract(PredictDesign(x, clockStart: 0));
        T rho = CalculateAutocorrelation(residuals);

        // A unit or explosive root is not serial correlation to remove: quasi-differencing with it would difference
        // the level away, and turning predictions back would compound without bound.
        T limit = NumOps.FromDouble(MaxQuasiDifferenceRho);
        if (NumOps.GreaterThan(rho, limit)) rho = limit;
        if (NumOps.LessThan(rho, NumOps.Negate(limit))) rho = NumOps.Negate(limit);
        if (MathHelper.AlmostEqual(rho, NumOps.Zero))
        {
            return;
        }

        var (correctedX, correctedY) = QuasiDifference(x, y, rho);
        FitDesign(correctedX, correctedY, clockStart: 1);
        _quasiDifferenceRho = rho;
        _lastTrainingDesignRow = x.GetRow(x.Rows - 1);
    }

    /// <summary>
    /// Whether the design has a linear trend column: <see cref="TimeSeriesRegressionOptions{T}.Trend"/> decides, and
    /// on Auto <see cref="TimeSeriesRegressionOptions{T}.IncludeTrend"/> does.
    /// </summary>
    // Written after ModelType to introduce the Trend field (see Serialize).
    private const int TrendFieldMarker = -2;

    private bool UsesTrendColumn => _options.Trend switch
    {
        AutoRegressiveTrend.None or AutoRegressiveTrend.Constant => false,
        AutoRegressiveTrend.ConstantAndLinear => true,
        _ => _options.IncludeTrend,
    };

    /// <summary>
    /// Rejects the settings this model cannot honor for the data it is given (see the class remarks).
    /// </summary>
    private void ValidateTrainingOptions(Matrix<T> x)
    {
        if (_options.NumFeatures > 1 && _options.NumFeatures != x.Columns)
        {
            throw new ArgumentException(
                $"NumFeatures is {_options.NumFeatures} but the training matrix has {x.Columns} feature columns.", nameof(x));
        }

        if (InnerModelIsUnivariate)
        {
            if (_options.UseEarlyStopping)
            {
                throw new ArgumentException(
                    $"UseEarlyStopping cannot apply: the {_options.ModelType} model and the regression around it are "
                    + "estimated in closed form or by maximum likelihood, with no training epochs to stop.");
            }

            if (_options.LossFunction is not null && _options.LossFunction is not AiDotNet.LossFunctions.MeanSquaredErrorLoss<T>)
            {
                throw new ArgumentException(
                    $"LossFunction {_options.LossFunction.GetType().Name} cannot apply: the {_options.ModelType} model and "
                    + "the regression around it are estimated by Gaussian maximum likelihood or least squares, which is "
                    + "the squared-error loss.");
            }
        }

        if (_options.MaxPredictionAbsValue is double cap && (double.IsNaN(cap) || cap <= 0))
        {
            throw new ArgumentException($"MaxPredictionAbsValue must be positive, but was {cap}.");
        }
    }

    /// <summary>
    /// Whether the configured time series model reads only the target, so the design rows reach the prediction only
    /// through the regression this class fits around it.
    /// </summary>
    private bool InnerModelIsUnivariate => _options.ModelType is TimeSeriesModelType.ARIMA or TimeSeriesModelType.SARIMA
        or TimeSeriesModelType.ARMA or TimeSeriesModelType.AutoRegressive or TimeSeriesModelType.MA
        or TimeSeriesModelType.ExponentialSmoothing or TimeSeriesModelType.SimpleExponentialSmoothing
        or TimeSeriesModelType.DoubleExponentialSmoothing or TimeSeriesModelType.TripleExponentialSmoothing;

    /// <summary>
    /// Fits the design: with a univariate inner model, the regression <c>y = Xβ + η</c> with the inner model as the
    /// error process (jointly by maximum likelihood when the inner model supports it, otherwise least squares), then
    /// the inner model on the errors; with any other, the inner model on the design and targets.
    /// </summary>
    private void FitDesign(Matrix<T> x, Vector<T> y, int clockStart)
    {
        _regressionCoefficients = Vector<T>.Empty();
        if (InnerModelIsUnivariate && x.Columns > 0 && x.Rows > 0)
        {
            var columns = new double[x.Columns][];
            for (int j = 0; j < x.Columns; j++)
            {
                columns[j] = AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(x.GetColumn(j));
            }

            double[] target = AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(y);
            double[] beta = _timeSeriesModel is AiDotNet.TimeSeries.IRegressionErrorModel errorModel
                ? errorModel.EstimateRegression(columns, target)
                : AiDotNet.TimeSeries.ArimaMaximumLikelihood.LeastSquares(
                    AiDotNet.TimeSeries.ArimaMaximumLikelihood.WithOnes(columns, true, target.Length), target, null).Skip(1).ToArray();
            _regressionCoefficients = AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(beta);
            y = Engine.Subtract(y, x * _regressionCoefficients);
        }

        _timeSeriesModel.Train(InnerModelInput(x, clockStart), y);
    }

    /// <summary>
    /// What the inner model reads for the design rows starting at 0-based position <paramref name="clockStart"/>: a
    /// univariate model gets only the forecast clock (1-based positions, continuing past the training rows when
    /// forecasting), kept apart from the regression columns so the clock exists whether or not the design has a
    /// trend regressor, and a user feature is never taken for the time index. Any other model gets the design.
    /// </summary>
    private Matrix<T> InnerModelInput(Matrix<T> design, int clockStart)
        => InnerModelIsUnivariate ? TrendColumn(design.Rows, clockStart).ToMatrix() : design;

    /// <summary>The fitted design's predictions for the rows of <paramref name="x"/>: the inner model's, plus the
    /// regression part when there is one.</summary>
    private Vector<T> PredictDesign(Matrix<T> x, int clockStart)
    {
        var predicted = _timeSeriesModel.Predict(InnerModelInput(x, clockStart));
        if (_regressionCoefficients.Length == 0 || _regressionCoefficients.Length != x.Columns)
        {
            return predicted;
        }

        return Engine.Add(predicted, x * _regressionCoefficients);
    }

    /// <summary>The bytes <see cref="Serialize"/> appends for the regression coefficients and the training-feature
    /// tail, after the correction state.</summary>
    internal int SerializedRegressionStateLength => sizeof(int) + _regressionCoefficients.Length * sizeof(double)
        + 3 * sizeof(int) + _trainingFeatureTail.Rows * _trainingFeatureTail.Columns * sizeof(double);

    private static void WriteDoubles(BinaryWriter writer, double[] values)
    {
        writer.Write(values.Length);
        var bytes = new byte[values.Length * sizeof(double)];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        writer.Write(bytes);
    }

    private static int ReadCount(BinaryReader reader, MemoryStream stream, string what)
    {
        if (stream.Length - stream.Position < sizeof(int))
        {
            throw new InvalidDataException(
                $"The serialized {what} is missing or truncated. Only the current TimeSeriesRegression format can be "
                + "loaded; retrain the model and save it again.");
        }

        int count = reader.ReadInt32();
        if (count < 0)
        {
            throw new InvalidDataException($"The serialized {what} has a negative length ({count}).");
        }

        return count;
    }

    private static double[] ReadDoubles(BinaryReader reader, MemoryStream stream, string what)
    {
        int count = ReadCount(reader, stream, what);
        if ((long)count * sizeof(double) > stream.Length - stream.Position)
        {
            throw new InvalidDataException($"The serialized {what} are invalid ({count} values).");
        }

        var values = new double[count];
        Buffer.BlockCopy(reader.ReadBytes(count * sizeof(double)), 0, values, 0, count * sizeof(double));
        return values;
    }

    /// <summary>
    /// The bytes <see cref="Serialize"/> appends for the correction state (rho, a column count, the last design row),
    /// after everything earlier versions wrote.
    /// </summary>
    internal int SerializedCorrectionStateLength => sizeof(double) + sizeof(int) + _lastTrainingDesignRow.Length * sizeof(double);

    /// <summary>The largest serial correlation, in size, the correction removes.</summary>
    private const double MaxQuasiDifferenceRho = 0.99;

    /// <summary>
    /// Cochrane-Orcutt quasi-differences: x[i] - rho * x[i - 1] and y[i] - rho * y[i - 1] for i >= 1.
    /// </summary>
    private (Matrix<T> X, Vector<T> Y) QuasiDifference(Matrix<T> x, Vector<T> y, T rho)
    {
        int rows = x.Rows - 1;
        var currentX = x.GetSubMatrix(1, 0, rows, x.Columns);
        var previousX = x.GetSubMatrix(0, 0, rows, x.Columns);
        var differencedX = Engine.MatrixSubtract(currentX, Engine.MatrixMultiplyScalar(previousX, rho));
        int length = y.Length - 1;
        var differencedY = Engine.Subtract(
            RegressionEngineOps2.Slice(y, 1, length), Engine.Multiply(y.GetSubVector(0, length), rho));
        return (differencedX, differencedY);
    }

    /// <summary>
    /// The trend column: start + 1, start + 2, ..., start + rows.
    /// </summary>
    private Tensor<T> TrendColumn(int rows, int start)
    {
        return Engine.Reshape(Engine.TensorArange<T>(start + 1, start + rows + 1, 1), new[] { rows, 1 });
    }

    /// <summary>
    /// Seasonal indicator columns s = 1 .. period - 1: row i holds 1 in column s - 1 when
    /// (i + phaseOffset) % period == s, else 0 (season 0 is the all-zero baseline).
    /// </summary>
    private Tensor<T> SeasonalColumns(int rows, int phaseOffset, int period)
    {
        // One row per phase: phase 0 is all zeros, phase s is the unit vector e_(s-1).
        var pattern = Engine.TensorConcatenate(
            new[] { new Tensor<T>(new[] { 1, period - 1 }), Engine.TensorEye<T>(period - 1) }, 0);
        int start = phaseOffset % period;
        int repeats = (start + rows + period - 1) / period;
        var tiled = Engine.TensorTile(pattern, new[] { Math.Max(repeats, 1), 1 });
        return Engine.TensorSlice(tiled, new[] { start, 0 }, new[] { rows, period - 1 });
    }

    /// <summary>
    /// Prepares the input data by adding lagged features, trend, and seasonal components.
    /// </summary>
    /// <param name="x">The original input feature matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <returns>A transformed matrix with additional time-based features.</returns>
    /// <remarks>
    /// <para>
    /// This method transforms the input data to include lagged values of both the features and target,
    /// as well as trend and seasonal components as specified in the options. This enriched feature set
    /// allows the model to capture temporal dependencies and patterns.
    /// </para>
    /// <para><b>For Beginners:</b> This method enriches your data with time-related information.
    /// 
    /// It adds new features to your data that help the model recognize time patterns:
    /// - Past values (lags) that help find patterns like "today's value often depends on yesterday's"
    /// - Trend features that help identify long-term increases or decreases
    /// - Seasonal features that help capture repeating patterns (daily, weekly, monthly, etc.)
    /// 
    /// For example, if predicting store sales:
    /// - Lag features might show that sales typically drop the day after a big sale
    /// - Trend features might capture that sales are growing 5% each month
    /// - Seasonal features might show that sales always spike on weekends
    /// 
    /// These additional features make the model much better at predicting time-based data.
    /// </para>
    /// </remarks>
    private Matrix<T> PrepareInputData(Matrix<T> x, Vector<T> y)
    {
        int n = y.Length;
        int laggedFeatures = _options.LagOrder * (x.Columns + 1); // +1 for lagged y
        int trendFeatures = UsesTrendColumn ? 1 : 0;
        int seasonalFeatures = _options.SeasonalPeriod > 0 ? _options.SeasonalPeriod - 1 : 0;
        int totalFeatures = x.Columns + laggedFeatures + trendFeatures + seasonalFeatures;

        int lagOrder = _options.LagOrder;
        int rows = n - lagOrder;
        Matrix<T> preparedX = new(rows, totalFeatures);

        if (rows > 0 && totalFeatures > 0)
        {
            // Column blocks in order: the trend column, then the original features, then per lag the lagged X block
            // and the lagged y column, then the seasonal indicators. The trend leads because a univariate inner model
            // reads the first column as its time index: with it there, each forecast row asks for its own horizon.
            var blocks = new List<Tensor<T>>();
            if (UsesTrendColumn)
            {
                blocks.Add(TrendColumn(rows, 0));
            }

            if (x.Columns > 0)
            {
                blocks.Add(Tensor<T>.FromMatrix(x.GetSubMatrix(lagOrder, 0, rows, x.Columns)));
            }

            for (int lag = 1; lag <= lagOrder; lag++)
            {
                if (x.Columns > 0)
                {
                    blocks.Add(Tensor<T>.FromMatrix(x.GetSubMatrix(lagOrder - lag, 0, rows, x.Columns)));
                }

                blocks.Add(Engine.Reshape(y.GetSubVector(lagOrder - lag, rows).AsTensor(), new[] { rows, 1 }));
            }

            if (seasonalFeatures > 0)
            {
                blocks.Add(SeasonalColumns(rows, lagOrder, _options.SeasonalPeriod));
            }

            preparedX = blocks.Count == 1 ? blocks[0].ToMatrix() : Engine.TensorConcatenate(blocks.ToArray(), 1).ToMatrix();
        }

        // The design is not passed through the regularization: IRegularization.Regularize(Matrix) is the penalty's
        // contribution to the normal equations (zero for NoRegularization), not a transform of the data, and applying
        // it here zeroed every regressor.
        return preparedX;
    }

    /// <summary>
    /// Prepares the target data by adjusting for the lag order.
    /// </summary>
    /// <param name="y">The original target vector.</param>
    /// <returns>A transformed target vector aligned with the prepared input data.</returns>
    /// <remarks>
    /// <para>
    /// This method adjusts the target vector to account for the lag order specified in the options,
    /// ensuring that the targets are properly aligned with the prepared input features.
    /// </para>
    /// <para><b>For Beginners:</b> This method prepares the values you want to predict.
    /// 
    /// When working with time series data and lags:
    /// - We need to align the target values with the input features
    /// - If we're using past values to predict future ones, we need to adjust when those future values occur
    /// 
    /// This ensures that when we ask "what happens next?" the model properly understands what "next" means
    /// in relation to the time points in our data.
    /// </para>
    /// </remarks>
    private Vector<T> PrepareTargetData(Vector<T> y)
    {
        return new Vector<T>([.. y.Skip(_options.LagOrder)]);
    }

    /// <summary>
    /// Extracts the relevant coefficients from the model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method extracts the main feature coefficients from the model, excluding the trend and seasonal
    /// coefficients which are handled separately.
    /// </para>
    /// <para><b>For Beginners:</b> This method organizes the model's learned patterns.
    /// 
    /// After training:
    /// - The model has learned what features are most important for predictions
    /// - This method separates the regular feature importance from trend and seasonal patterns
    /// - This separation makes the model easier to interpret and use
    /// 
    /// Think of it like organizing your tools after a project - putting the core tools in one box
    /// and the specialized tools in separate containers.
    /// </para>
    /// </remarks>
    private void ExtractCoefficients()
    {
        // The number of original features is known directly: it was recorded when training began.
        //
        // This previously computed
        //     originalFeatures = Coefficients.Length - (LagOrder * (Coefficients.Length + 1) + ...)
        // which is self-referential — Coefficients.Length appears on both sides — and is negative
        // for any LagOrder >= 1. Take(negative) yields an empty sequence, so the model ended
        // training with NO coefficients at all, which is why it reported no active features. The
        // expression also read the base Coefficients property, which is never assigned from the
        // fitted inner model, so there was nothing meaningful to trim in the first place.
        //
        // Prediction delegates to the inner time series model, so these coefficients are reporting
        // surface (feature importance, active-feature queries) rather than the prediction path.
        int originalFeatures = Math.Max(0, TrainingFeatureCount);
        // Not every time series model exposes trainable parameters — ARIMA, for instance,
        // implements IFullModel but not IParameterizable — so this tests for the capability rather
        // than demanding it. Coefficients stay empty for such models, which is honest: there are no
        // per-feature coefficients to report.
        // With a univariate inner model the design's regression coefficients are the per-feature coefficients: the
        // original features are the design's first columns.
        var fitted = _regressionCoefficients.Length > 0
            ? _regressionCoefficients
            : _timeSeriesModel is IParameterizable<T, Matrix<T>, Vector<T>> parameterized
                ? parameterized.GetParameters()
                : Vector<T>.Empty();

        // The design's original features follow its trend column.
        int offset = _regressionCoefficients.Length > 0 && UsesTrendColumn ? 1 : 0;
        int copied = Math.Max(0, Math.Min(originalFeatures, fitted.Length - offset));
        Coefficients = Vector<T>.Concatenate(
            fitted.GetSubVector(offset, copied), Engine.FillZero<T>(originalFeatures - copied));
    }

    /// <summary>
    /// Reports every input feature as active.
    /// </summary>
    /// <remarks>
    /// Every input column is fed into the prepared design matrix — directly, and again as lagged
    /// copies — so the model genuinely consumes all of them. Deriving activity from
    /// <see cref="Coefficients"/> instead would report none whenever the configured inner model does
    /// not expose per-feature parameters (ARIMA, for instance), which would misrepresent a model
    /// that is using every feature it was given.
    /// </remarks>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        return Enumerable.Range(0, Math.Max(0, TrainingFeatureCount));
    }

    /// <summary>
    /// Calculates the first-order autocorrelation coefficient for the given residuals.
    /// </summary>
    /// <param name="residuals">The prediction errors (residuals) from the model.</param>
    /// <returns>The first-order autocorrelation coefficient.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the first-order autocorrelation coefficient, which measures the correlation
    /// between consecutive error terms. A high positive value indicates that errors tend to be followed by
    /// errors of the same sign, while a high negative value indicates alternating error patterns.
    /// </para>
    /// <para><b>For Beginners:</b> This method measures how much today's prediction error relates to yesterday's error.
    /// 
    /// In time series predictions:
    /// - If you tend to predict too high today when you predicted too high yesterday, that's positive autocorrelation
    /// - If you tend to predict too high today when you predicted too low yesterday, that's negative autocorrelation
    /// - A value near zero means today's errors don't follow a pattern related to yesterday's errors
    /// 
    /// Finding this pattern helps improve predictions by adjusting for these systematic errors.
    /// </para>
    /// </remarks>
    private T CalculateAutocorrelation(Vector<T> residuals)
    {
        T numerator = NumOps.Zero;
        T denominator = NumOps.Zero;

        if (residuals.Length > 1)
        {
            int length = residuals.Length - 1;
            var current = RegressionEngineOps2.Slice(residuals, 1, length);
            var previous = residuals.GetSubVector(0, length);
            numerator = Engine.DotProduct(current, previous);
            denominator = Engine.DotProduct(previous, previous);
        }

        // All-zero residuals (an exact in-sample fit) carry no serial correlation: rho is 0 and the Cochrane-Orcutt
        // loop has converged. Dividing gave 0/0 = NaN, which quasi-differenced the data into NaN.
        if (NumOps.Equals(denominator, NumOps.Zero))
        {
            return NumOps.Zero;
        }

        return NumOps.Divide(numerator, denominator);
    }

    /// <summary>
    /// Extracts the trend coefficients from the model if trend was included in the options.
    /// </summary>
    /// <returns>A vector containing the trend coefficients, or an empty vector if trend was not included.</returns>
    /// <remarks>
    /// <para>
    /// This method extracts the trend coefficients from the model, which capture the long-term directional
    /// movement in the data. These coefficients are separate from the main feature coefficients.
    /// </para>
    /// <para><b>For Beginners:</b> This method gets the part of the model that measures steady increases or decreases over time.
    /// 
    /// The trend component:
    /// - Captures gradual, consistent changes in your data over time
    /// - For example, a steady 2% increase in sales each month or a gradual decline in temperature
    /// - Helps make predictions that account for these ongoing changes
    /// 
    /// If you didn't include trend in your model options, this returns an empty result.
    /// </para>
    /// </remarks>
    private Vector<T> ExtractTrendCoefficients()
    {
        if (UsesTrendColumn)
        {
            int trendIndex = Coefficients.Length - 1;
            if (_options.SeasonalPeriod > 0)
            {
                trendIndex -= _options.SeasonalPeriod - 1;
            }

            return new Vector<T>([Coefficients[trendIndex]]);
        }

        return new Vector<T>(0);
    }

    /// <summary>
    /// Extracts the seasonal coefficients from the model if seasonality was included in the options.
    /// </summary>
    /// <returns>A vector containing the seasonal coefficients, or an empty vector if seasonality was not included.</returns>
    /// <remarks>
    /// <para>
    /// This method extracts the seasonal coefficients from the model, which capture recurring patterns
    /// at fixed intervals in the data. These coefficients are separate from the main feature coefficients.
    /// </para>
    /// <para><b>For Beginners:</b> This method gets the part of the model that captures repeating patterns.
    /// 
    /// The seasonal component:
    /// - Identifies patterns that repeat at regular intervals
    /// - Examples include daily patterns (busier in mornings/evenings), weekly patterns (busier on weekends), 
    ///   or yearly patterns (higher sales during holidays)
    /// - Helps make predictions that account for these cyclical changes
    /// 
    /// If you didn't include seasonality in your model options, this returns an empty result.
    /// </para>
    /// </remarks>
    private Vector<T> ExtractSeasonalCoefficients()
    {
        if (_options.SeasonalPeriod > 0)
        {
            return new Vector<T>(Coefficients.Skip(Coefficients.Length - (_options.SeasonalPeriod - 1)).ToArray());
        }

        return new Vector<T>(0);
    }

    /// <summary>
    /// Predicts target values for the given input features.
    /// </summary>
    /// <param name="input">Input feature matrix for which predictions should be made.</param>
    /// <returns>A vector containing the predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method generates predictions for the given input features by first preparing the input data
    /// with lagged features, trend, and seasonal components, and then applying the trained model.
    /// The trend and seasonal components are added to the base predictions to produce the final result.
    /// </para>
    /// <para><b>For Beginners:</b> This method makes predictions based on new data.
    /// 
    /// When making predictions:
    /// - The new data is prepared the same way as during training
    /// - The model applies what it learned to generate base predictions
    /// - Trend and seasonal effects are added to improve accuracy
    /// - The final predictions account for all time-related patterns the model found
    /// 
    /// For example, predicting store sales might combine:
    /// - Base prediction using features like promotion and price
    /// - Plus the ongoing trend of 5% growth per month
    /// - Plus the seasonal effect of higher weekend sales
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        // The design matrix this model is fitted on includes LAGGED TARGET values as features (see
        // PrepareInputData). Those are unknown at prediction time, and the previous implementation
        // passed a dummy all-zero y vector — so every lagged-target column the model had learned to
        // rely on arrived as zero, and the predictions were produced from a feature vector unlike
        // anything seen in training. That mismatch, not the estimator, is what drove R-squared
        // negative.
        //
        // The correct treatment is recursive (chained one-step-ahead) forecasting: seed the lag
        // buffer with the tail of the training targets, predict one row at a time, and feed each
        // prediction back in as the lagged target for the rows that follow. This is what a time
        // series model does when asked to forecast beyond its training data.
        var predictions = new Vector<T>(input.Rows);
        if (input.Rows == 0) return predictions;

        int lagOrder = _options.LagOrder;

        // Seed from the end of the training targets when available, oldest first; missing
        // history is zero.
        int available = Math.Min(lagOrder, _trainingTargetTail.Count);
        var seededTail = new Vector<T>(_trainingTargetTail.GetRange(_trainingTargetTail.Count - available, available));
        var recentTargets = Vector<T>.Concatenate(Engine.FillZero<T>(lagOrder - available), seededTail);

        // Everything except the lagged targets is known up front; the lagged targets are the
        // recursive part and are written into their columns row by row.
        var (baseRows, lagTargetColumns) = BuildPredictionRows(input);
        var lagTargetIndex = new Tensor<int>(lagTargetColumns, new[] { lagTargetColumns.Length });
        var outputs = new List<Vector<T>>(input.Rows);
        bool capped = _options.MaxPredictionAbsValue is double maxAbs && maxAbs > 0;
        T capBound = NumOps.FromDouble(capped ? _options.MaxPredictionAbsValue.GetValueOrDefault() : 0.0);

        // After a Cochrane-Orcutt correction the inner model works on quasi-differences: each row goes in less rho
        // times the row before it, and comes back plus rho times the target before it.
        bool corrected = !MathHelper.AlmostEqual(_quasiDifferenceRho, NumOps.Zero)
            && _lastTrainingDesignRow.Length == baseRows.Columns && _trainingTargetTail.Count > 0;
        Vector<T> previousFeatures = corrected ? _lastTrainingDesignRow : Vector<T>.Empty();
        Vector<T> previousTarget = corrected
            ? new Vector<T>(_trainingTargetTail.GetRange(_trainingTargetTail.Count - 1, 1))
            : Vector<T>.Empty();

        for (int row = 0; row < input.Rows; row++)
        {
            var features = baseRows.GetRow(row);
            if (lagOrder > 0)
            {
                // recentTargets is oldest-first, so lag 1 is the last entry.
                var lagValues = Engine.TensorFlip(recentTargets.AsTensor(), new[] { 0 });
                features = Engine.TensorIndexCopy(features.AsTensor(), 0, lagTargetIndex, lagValues).ToVector();
            }

            var modelFeatures = corrected
                ? Engine.Subtract(features, Engine.Multiply(previousFeatures, _quasiDifferenceRho))
                : features;
            var predicted = PredictDesign(RegressionEngineOps2.AsRowMatrix(modelFeatures), clockStart: _trainingRowCount + row);
            var next = predicted.Length > 0 ? predicted.GetSubVector(0, 1) : Engine.FillZero<T>(1);
            if (corrected)
            {
                next = Engine.Add(next, Engine.Multiply(previousTarget, _quasiDifferenceRho));

                // Undoing the quasi-difference is part of forming the combined forecast, not a lagged-target feature:
                // it carries the uncapped forecast, so the cap below is applied once to each combined forecast and a
                // capped row does not shift the rows after it.
                previousFeatures = features;
                previousTarget = next;
            }

            // The cap applies to the forecast itself, so a capped value is also what later rows see as their lag.
            if (capped)
            {
                next = Engine.TensorClamp(next.AsTensor(), NumOps.Negate(capBound), capBound).ToVector();
            }

            outputs.Add(next);

            if (lagOrder > 0)
            {
                recentTargets = Vector<T>.Concatenate(RegressionEngineOps2.Slice(recentTargets, 1, lagOrder - 1), next);
            }
        }

        return Vector<T>.Concatenate(outputs);
    }

    /// <summary>
    /// Builds one prediction-time feature row in exactly the column order
    /// <see cref="PrepareInputData"/> produces, taking lagged targets from the rolling buffer.
    /// </summary>
    /// <param name="input">The full input matrix.</param>
    /// <param name="row">The row being predicted.</param>
    /// <param name="recentTargets">The most recent target values, oldest first.</param>
    private (Matrix<T> Rows, int[] LagTargetColumns) BuildPredictionRows(Matrix<T> input)
    {
        int lagOrder = _options.LagOrder;
        int rows = input.Rows;
        int seasonalFeatures = _options.SeasonalPeriod > 0 ? _options.SeasonalPeriod - 1 : 0;

        var blocks = new List<Tensor<T>>();
        var lagTargetColumns = new int[lagOrder];
        int column = 0;
        if (UsesTrendColumn)
        {
            blocks.Add(TrendColumn(rows, _trainingRowCount));
            column++;
        }

        if (input.Columns > 0)
        {
            blocks.Add(Tensor<T>.FromMatrix(input));
            column += input.Columns;
        }

        // The forecast rows continue the training rows, so a lag reaching before the first input row reads the last
        // training rows. Without them (no lag reaches before training) the first input row is repeated.
        Matrix<T> history = input;
        int historyRows = 0;
        if (_trainingFeatureTail.Rows > 0 && _trainingFeatureTail.Columns == input.Columns)
        {
            history = Engine.TensorConcatenate(
                new[] { Tensor<T>.FromMatrix(_trainingFeatureTail), Tensor<T>.FromMatrix(input) }, 0).ToMatrix();
            historyRows = _trainingFeatureTail.Rows;
        }

        var zeroColumn = new Tensor<T>(new[] { rows, 1 });
        for (int lag = 1; lag <= lagOrder; lag++)
        {
            if (input.Columns > 0)
            {
                var sourceRows = Enumerable.Range(0, rows).Select(r => Math.Max(0, historyRows + r - lag)).ToArray();
                blocks.Add(Tensor<T>.FromMatrix(RegressionEngineOps2.GatherRows(history, sourceRows)));
                column += input.Columns;
            }

            // The lagged target is filled in during the recursive forecast.
            blocks.Add(zeroColumn);
            lagTargetColumns[lag - 1] = column;
            column++;
        }

        if (seasonalFeatures > 0)
        {
            blocks.Add(SeasonalColumns(rows, _trainingRowCount + lagOrder, _options.SeasonalPeriod));
        }

        if (blocks.Count == 0)
        {
            return (new Matrix<T>(rows, 0), lagTargetColumns);
        }

        var matrix = blocks.Count == 1 ? blocks[0].ToMatrix() : Engine.TensorConcatenate(blocks.ToArray(), 1).ToMatrix();
        return (matrix, lagTargetColumns);
    }

    /// <summary>
    /// Returns the type of this regression model.
    /// </summary>
    /// <returns>Always returns ModelType.TimeSeriesRegression.</returns>
    /// <remarks>
    /// <para>
    /// This method identifies the type of this regression model as a time series regression, which
    /// helps with model type checking and serialization.
    /// </para>
    /// <para><b>For Beginners:</b> This method simply identifies what kind of model this is.
    /// 
    /// It's like a name tag for the model that helps the system distinguish between different types
    /// of models (like time series regression vs. linear regression). This is useful when saving or
    /// loading models, or when deciding how to process them.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Converts the model into a byte array that can be stored or transmitted.
    /// </summary>
    /// <returns>A byte array representation of the model.</returns>
    /// <remarks>
    /// <para>
    /// This method serializes the time series regression model, including its base class data and
    /// specific configuration options, into a byte array. This allows the model to be saved to disk,
    /// transmitted over a network, or otherwise persisted.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves your trained model to a format that can be stored or shared.
    ///
    /// Serialization:
    /// - Converts your trained model into simple bytes that can be saved
    /// - Preserves all the patterns and relationships the model has learned
    /// - Includes all settings and configuration options
    ///
    /// It's like taking a snapshot of the model that can be saved to a file or database.
    /// Later, you can use Deserialize to recreate the exact same model without retraining.
    /// </para>
    /// </remarks>
    public override byte[] Serialize()
    {
        using (MemoryStream ms = new MemoryStream())
        using (BinaryWriter writer = new BinaryWriter(ms))
        {
            // Serialize base class data
            byte[] baseData = base.Serialize();
            writer.Write(baseData.Length);
            writer.Write(baseData);

            // Serialize TimeSeriesRegression specific data
            writer.Write(_options.LagOrder);
            writer.Write(_options.IncludeTrend);
            writer.Write(_options.SeasonalPeriod);
            writer.Write(_options.AutocorrelationCorrection);
            writer.Write((int)_options.ModelType);
            // The marker (an inner-model byte count is never negative) introduces the Trend field, so a payload
            // written before Trend existed -- the inner model's byte count right after ModelType -- still loads.
            writer.Write(TrendFieldMarker);
            writer.Write((int)_options.Trend);

            // Serialize the time series model
            byte[] modelData = _timeSeriesModel.Serialize();
            writer.Write(modelData.Length);
            writer.Write(modelData);

            // Recursive forecasting requires the final observed targets as its initial lag state.
            writer.Write(_trainingTargetTail.Count);
            foreach (T value in _trainingTargetTail)
            {
                writer.Write(NumOps.ToDouble(value));
            }
            writer.Write(_trainingRowCount);

            // The Cochrane-Orcutt state prediction needs to turn the inner model's output back into targets.
            writer.Write(NumOps.ToDouble(_quasiDifferenceRho));
            double[] lastRow = AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(_lastTrainingDesignRow);
            writer.Write(lastRow.Length);
            byte[] lastRowBytes = new byte[lastRow.Length * sizeof(double)];
            Buffer.BlockCopy(lastRow, 0, lastRowBytes, 0, lastRowBytes.Length);
            writer.Write(lastRowBytes);

            // The regression around a univariate inner model, whose errors the inner model was trained on, and the
            // last training rows of the features, which seed the lagged-feature columns of the first forecast rows.
            WriteDoubles(writer, AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(_regressionCoefficients));
            writer.Write(_trainingFeatureTail.Rows);
            writer.Write(_trainingFeatureTail.Columns);
            WriteDoubles(writer, AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(
                new Vector<T>(Tensor<T>.FromMatrix(_trainingFeatureTail).ToArray())));

            return ms.ToArray();
        }
    }

    /// <summary>
    /// Restores the model state from a byte array previously created by the Serialize method.
    /// </summary>
    /// <param name="modelData">The byte array containing the serialized model.</param>
    /// <remarks>
    /// <para>
    /// This method deserializes a time series regression model from a byte array, reconstructing the
    /// base class data, configuration options, and time series model. This allows a previously saved
    /// model to be restored without retraining.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads a previously saved model.
    ///
    /// Deserialization:
    /// - Takes the bytes created by Serialize and converts them back into a working model
    /// - Restores all the learned patterns and relationships
    /// - Recreates the exact same model configuration
    ///
    /// It's like restoring a snapshot of the model, allowing you to use a trained model
    /// without having to retrain it each time. This saves time and ensures consistent predictions.
    /// </para>
    /// </remarks>
    public override void Deserialize(byte[] modelData)
    {
        using (MemoryStream ms = new MemoryStream(modelData))
        using (BinaryReader reader = new BinaryReader(ms))
        {
            int baseDataLength = reader.ReadInt32();
            byte[] baseData = reader.ReadBytes(baseDataLength);

            // Deserialize TimeSeriesRegression specific data
            _options.LagOrder = reader.ReadInt32();
            _options.IncludeTrend = reader.ReadBoolean();
            _options.SeasonalPeriod = reader.ReadInt32();
            _options.AutocorrelationCorrection = reader.ReadBoolean();
            _options.ModelType = (TimeSeriesModelType)reader.ReadInt32();
            int afterModelType = reader.ReadInt32();
            int? legacyModelDataLength = null;
            if (afterModelType == TrendFieldMarker)
            {
                int trend = reader.ReadInt32();
                if (!Enum.IsDefined(typeof(AutoRegressiveTrend), trend))
                {
                    throw new InvalidDataException($"The serialized trend setting ({trend}) is not a valid AutoRegressiveTrend.");
                }

                _options.Trend = (AutoRegressiveTrend)trend;
            }
            else if (afterModelType >= 0)
            {
                // The layout before Trend: this is the inner model's byte count, and the design followed
                // IncludeTrend, which is what Trend = Auto does.
                _options.Trend = AutoRegressiveTrend.Auto;
                legacyModelDataLength = afterModelType;
                RefuseEarlierLayout(modelData, baseData, ms.Position + afterModelType);
            }
            else
            {
                throw new InvalidDataException(
                    $"Unrecognized TimeSeriesRegression payload: {afterModelType} follows the model type.");
            }

            // Build the inner model of the SAVED type before the base payload is restored: the base payload's declared
            // state restores this child in place, so the child must already be the type that wrote it. Restoring an
            // AutoRegressive payload into the ARIMA model a default-constructed instance holds is refused by ARIMA's
            // state-format check (and would otherwise read another model's bytes).
            _timeSeriesModel = CreateErrorModel(_options);
            base.Deserialize(baseData);

            // Deserialize the time series model
            int modelDataLength = legacyModelDataLength ?? reader.ReadInt32();
            byte[] timeSeriesModelData = reader.ReadBytes(modelDataLength);
            _timeSeriesModel.Deserialize(timeSeriesModelData);

            // Only the current layout is read: the recursive-forecasting state, the autocorrelation-correction state
            // and the regression state all follow the inner model. A payload that ends early is refused.
            int targetTailCount = ReadCount(reader, ms, "training-target tail");
            if (targetTailCount > Math.Max(_options.LagOrder, 1)
                || (long)targetTailCount * sizeof(double) + sizeof(int) > ms.Length - ms.Position)
            {
                throw new InvalidDataException(
                    $"The serialized training-target tail is invalid or truncated ({targetTailCount} values).");
            }

            _trainingTargetTail = new List<T>(targetTailCount);
            for (int i = 0; i < targetTailCount; i++)
            {
                _trainingTargetTail.Add(NumOps.FromDouble(reader.ReadDouble()));
            }
            _trainingRowCount = reader.ReadInt32();
            if (_trainingRowCount < 0)
            {
                throw new InvalidDataException(
                    $"Serialized training-row count cannot be negative, but was {_trainingRowCount}.");
            }

            if (ms.Length - ms.Position < sizeof(double) + sizeof(int))
            {
                throw new InvalidDataException(
                    "The serialized autocorrelation-correction state is missing or truncated. Only the current "
                    + "TimeSeriesRegression format can be loaded; retrain the model and save it again.");
            }

            double rho = reader.ReadDouble();
            int lastRowLength = reader.ReadInt32();
            if (double.IsNaN(rho) || Math.Abs(rho) > MaxQuasiDifferenceRho
                || lastRowLength < 0 || (long)lastRowLength * sizeof(double) > ms.Length - ms.Position)
            {
                throw new InvalidDataException(
                    $"The serialized autocorrelation-correction state is invalid (rho {rho}, {lastRowLength} design columns).");
            }

            var lastRow = new double[lastRowLength];
            Buffer.BlockCopy(reader.ReadBytes(lastRowLength * sizeof(double)), 0, lastRow, 0, lastRowLength * sizeof(double));
            _quasiDifferenceRho = NumOps.FromDouble(rho);
            _lastTrainingDesignRow = AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(lastRow);

            double[] coefficients = ReadDoubles(reader, ms, "regression coefficients");
            if (ms.Length - ms.Position < 2 * sizeof(int))
            {
                throw new InvalidDataException("The serialized training-feature tail is truncated.");
            }

            int tailRows = reader.ReadInt32();
            int tailColumns = reader.ReadInt32();
            double[] tail = ReadDoubles(reader, ms, "training-feature tail");
            if (tailRows < 0 || tailColumns < 0 || (long)tailRows * tailColumns != tail.Length
                || tailRows > Math.Max(_options.LagOrder, 0) || ms.Position != ms.Length)
            {
                throw new InvalidDataException(
                    $"The serialized training-feature tail is invalid ({tailRows} x {tailColumns}, {tail.Length} values).");
            }

            _regressionCoefficients = AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(coefficients);
            _trainingFeatureTail = new Tensor<T>(
                AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(tail).ToArray(), new[] { tailRows, tailColumns }).ToMatrix();
        }
    }

    // After the inner model, 0.237.1 and earlier wrote one byte (whether the fit was plain least squares) and then, except
    // in their oldest files, a count, that many 8-byte targets and another count. No later layout has such a length.
    private void RefuseEarlierLayout(byte[] file, byte[] baseData, long afterInnerModel)
    {
        if (afterInnerModel >= file.Length || (file.Length - afterInnerModel) % sizeof(double) != 1) return;

        string reason = file[afterInnerModel] != 0
            ? "It holds a plain least-squares fit without lags, trend or seasons, which is not the model TimeSeriesRegression is now."
            : ReasonFromRegularization(baseData);
        throw new InvalidDataException(
            $"This {GetType().Name} was saved by AiDotNet 0.237.1 or earlier. {reason} Train the model again and save it.");
    }

    private string ReasonFromRegularization(byte[] baseData)
    {
        string layout = "this version no longer reads that file layout" + (_options.LagOrder > 0
            ? ", and the file lacks the last training inputs, which the first forecasts need."
            : ".");

        byte[] model = Newtonsoft.Json.Linq.JObject.Parse(System.Text.Encoding.UTF8.GetString(baseData))["ModelData"]?.ToObject<byte[]>()
            ?? Array.Empty<byte>();
        RegularizationOptions? regularization = model.Length == 0
            ? null
            : Newtonsoft.Json.Linq.JObject.Parse(System.Text.Encoding.UTF8.GetString(model))["RegularizationOptions"]?.ToObject<RegularizationOptions>();
        if (regularization is null) throw new InvalidDataException("The file does not hold the regularization options.");

        if (regularization.Strength != 0.0)
        {
            return "The model was trained on inputs that its regularization had changed but predicted from the unchanged ones.";
        }

        if (regularization.Type != RegularizationType.None) return "With a regularization strength of 0, " + layout;

        // An L1 or L2 regularization whose options leave Type unset is saved exactly as no regularization is.
        return "Without regularization, the model was trained on inputs set to zero but predicted from the real ones. " +
            $"With a regularization strength of 0, {layout}";
    }

}
