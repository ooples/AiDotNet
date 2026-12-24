using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.TimeSeries;

/// <summary>
/// The Prophet forecasting model: a trend that changes its slope, plus repeating patterns, holidays and other known influences.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input type of the options.</typeparam>
/// <typeparam name="TOutput">The output type of the options.</typeparam>
/// <remarks>
/// <para>
/// The model, its defaults and its priors are those of the Python package prophet 1.6.0, and training finds the maximum of
/// the same posterior density. prophet's optimiser stops slightly before that maximum, so its forecasts differ by a small
/// part of the noise. Rows whose value is NaN are left out of the training data.
/// </para>
/// <para><b>For Beginners:</b> Prophet draws a smooth line through the series, adds the ups and downs that repeat every
/// year, week or day, and adds the bumps on holidays. It works on days: give it dates converted by
/// <c>DateTime.ToOADate()</c> in the first column.</para>
/// </remarks>
/// <example>
/// <code>
/// // Three years of daily sales that grow and dip at weekends
/// var days = new Matrix&lt;double&gt;(1095, 1);
/// var sales = new Vector&lt;double&gt;(1095);
/// for (int t = 0; t &lt; 1095; t++)
/// {
///     DateTime day = new DateTime(2021, 1, 1).AddDays(t);
///     days[t, 0] = day.ToOADate();
///     sales[t] = 100 + 0.05 * t + (day.DayOfWeek == DayOfWeek.Sunday ? -20 : 0);
/// }
///
/// var model = new ProphetModel&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;(
///     new ProphetOptions&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt; { CountryHolidays = "US" });
/// model.Train(days, sales);
///
/// var next = new Matrix&lt;double&gt;(new double[,] { { new DateTime(2024, 1, 1).ToOADate() } });
/// var (forecast, lower, upper) = model.PredictWithIntervals(next);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Forecasting at Scale", "https://doi.org/10.1080/00031305.2017.1380080", Year = 2018, Authors = "Sean J. Taylor, Benjamin Letham")]
public partial class ProphetModel<T, TInput, TOutput> : TimeSeriesModelBase<T>
{
    private readonly ProphetOptions<T, TInput, TOutput> _prophetOptions;

    /// <summary>The growth rate at the first time, on the scale of the fit (time from 0 to 1, the series divided by its scale).</summary>
    [FittedParameter]
    private T _k;

    /// <summary>The offset of the trend, on the scale of the fit.</summary>
    [FittedParameter]
    private T _m;

    /// <summary>The changes of the growth rate at the changepoints.</summary>
    [FittedParameter]
    private Vector<T> _delta = Vector<T>.Empty();

    /// <summary>The coefficients of the seasonalities (sine, cosine per pair), the holidays and the regressors.</summary>
    [FittedParameter]
    private Vector<T> _seasonalComponents = Vector<T>.Empty();

    // With McmcSamples, one row per draw: the coefficients above in that order, then the noise.
    [FittedParameter(InputSized = true)]
    private Matrix<T> _draws = new(0, 0);

    // The coefficients training ended with. The draws speak for the model only while it still has them.
    private double[] _trainedCoefficients = Array.Empty<double>();

    // The standard deviation of the noise, on the scale of the fit.
    private double _noise;

    // How precisely training determined the coefficients above (ProphetFit.Curvature); empty when it was not asked for.
    private double[] _curvature = Array.Empty<double>();

    // What training learned about the data (scales, changepoints, feature columns); saved by SerializeCore.
    [Scratch]
    private ProphetDesign? _design;

    private T _anomalyThreshold;
    private bool _hasAnomalyThreshold;

    // Files written before the flag existed carry only the threshold, which was zero without a calibration.
    private bool HasAnomalyThreshold => _hasAnomalyThreshold || !NumOps.Equals(_anomalyThreshold, NumOps.Zero);
    private T _residualStdDev;
    private T _residualMean;

    // Format 3 records the first input time separately from the first observation. Format 2 only recorded
    // the first observation. Unmarked payloads belong to an earlier model with a different curve.
    internal const int StateFormatMarker = 0x50525048; // "PRPH"
    internal const int CurrentStateFormat = 3;

    /// <summary>
    /// Initializes a new instance of the model.
    /// </summary>
    /// <param name="options">The settings; prophet's defaults when omitted.</param>
    public ProphetModel(ProphetOptions<T, TInput, TOutput>? options = null)
        : base(options ??= new ProphetOptions<T, TInput, TOutput>())
    {
        _prophetOptions = options;
        _k = NumOps.Zero;
        _m = NumOps.Zero;
        _anomalyThreshold = NumOps.Zero;
        _residualStdDev = NumOps.Zero;
        _residualMean = NumOps.Zero;
    }

    private int RandomSeed => _prophetOptions.Seed ?? 0;

    private ProphetSettings Settings() => new()
    {
        Growth = _prophetOptions.Growth,
        Capacity = _prophetOptions.Capacity,
        Floor = _prophetOptions.Floor,
        CapacityColumn = _prophetOptions.CapacityColumn,
        FloorColumn = _prophetOptions.FloorColumn,
        Scaling = _prophetOptions.Scaling,
        Changepoints = _prophetOptions.Changepoints.Select(NumOps.ToDouble).ToArray(),
        ChangepointCount = _prophetOptions.ChangepointCount,
        ChangepointRange = _prophetOptions.ChangepointRange,
        ChangepointPriorScale = _prophetOptions.ChangePointPriorScale,
        SeasonalityPriorScale = _prophetOptions.SeasonalityPriorScale,
        HolidayPriorScale = _prophetOptions.HolidayPriorScale,
        Yearly = _prophetOptions.YearlySeasonality,
        Weekly = _prophetOptions.WeeklySeasonality,
        Daily = _prophetOptions.DailySeasonality,
        YearlyOrder = _prophetOptions.YearlyFourierOrder,
        WeeklyOrder = _prophetOptions.WeeklyFourierOrder,
        DailyOrder = _prophetOptions.DailyFourierOrder,
        SeasonalityMode = _prophetOptions.SeasonalityMode,
        HolidaysMode = _prophetOptions.HolidaysMode,
        Seasonalities = _prophetOptions.Seasonalities,
        Holidays = _prophetOptions.Holidays,
        Regressors = _prophetOptions.Regressors,
        CountryHolidays = _prophetOptions.CountryHolidays,
        CurveUncertainty = CurveUncertainty(),
    };

    private bool CurveUncertainty()
    {
        if (_prophetOptions.MatchProphetPredictions && _prophetOptions.IncludeCurveUncertainty == true)
        {
            throw new ArgumentException(
                "IncludeCurveUncertainty and MatchProphetPredictions cannot both be true: prophet's intervals leave the uncertainty " +
                "of the curve out.");
        }

        return _prophetOptions.IncludeCurveUncertainty ?? !_prophetOptions.MatchProphetPredictions;
    }

    /// <summary>
    /// Fits the model: finds the most likely coefficients and, with <c>McmcSamples</c>, draws from their distribution.
    /// </summary>
    /// <param name="x">The time in days in the first column, then the regressors and the other columns the options name.</param>
    /// <param name="y">The series; NaN where a value is missing.</param>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        if (_prophetOptions.McmcSamples < 0 || _prophetOptions.McmcSamples == 1)
        {
            throw new ArgumentException("McmcSamples must be 0, or at least 2: half of the steps are a warm-up.");
        }

        ProphetFit fit = ProphetFit.Create(
            Settings(), Columns(x), ArimaEstimation.ToDoubles(y), _prophetOptions.McmcSamples, RandomSeed, TrainingCancellationToken);

        _design = fit.Design;
        int changes = fit.Design.Changepoints.Length;
        _k = NumOps.FromDouble(fit.Coefficients[ProphetPosterior.Rate]);
        _m = NumOps.FromDouble(fit.Coefficients[ProphetPosterior.Offset]);
        _delta = ArimaEstimation.ToVector<T>(fit.Coefficients.Skip(ProphetPosterior.FirstChange).Take(changes).ToArray());
        _seasonalComponents = ArimaEstimation.ToVector<T>(fit.Coefficients.Skip(ProphetPosterior.FirstChange + changes).ToArray());
        _noise = fit.Noise;
        _curvature = fit.Curvature;
        _trainedCoefficients = CurrentCoefficients();
        _draws = new Matrix<T>(0, 0);
        if (fit.Draws is { } draws)
        {
            _draws = new Matrix<T>(draws.Length, draws[0].Length);
            for (int row = 0; row < draws.Length; row++) _draws.SetRow(row, ArimaEstimation.ToVector<T>(draws[row]));
        }

        // A threshold from an earlier training does not belong to this fit.
        ClearAnomalyStatistics();
        if (_prophetOptions.EnableAnomalyDetection) ComputeAnomalyThresholdFromTraining(x, y);
    }

    private double[] CurrentCoefficients()
        => new[] { NumOps.ToDouble(_k), NumOps.ToDouble(_m) }
            .Concat(ArimaEstimation.ToDoubles(_delta)).Concat(ArimaEstimation.ToDoubles(_seasonalComponents)).ToArray();

    private static double[][] Columns(Matrix<T> input)
        => Enumerable.Range(0, input.Columns).Select(column => ArimaEstimation.ToDoubles(input.GetColumn(column))).ToArray();

    private ProphetDesign Design() => _design
        ?? throw new InvalidOperationException("The model must be trained before it can predict. Call Train first.");

    private ProphetForecaster Forecaster(ProphetDesign design)
    {
        double[] coefficients = CurrentCoefficients();
        bool asProphet = _prophetOptions.MatchProphetPredictions, asTrained = coefficients.SequenceEqual(_trainedCoefficients);
        if (_draws.Rows > 0 && asTrained)
        {
            return new ProphetForecaster(
                design, Enumerable.Range(0, _draws.Rows).Select(row => ArimaEstimation.ToDoubles(_draws.GetRow(row))).ToArray(), asProphet);
        }

        return new ProphetForecaster(
            design, new[] { coefficients.Concat(new[] { _noise }).ToArray() }, asProphet, CurveUncertainty() && asTrained ? _curvature : null);
    }

    private Vector<T> Guarded(double[] values)
    {
        if (values.Length == 0) return Vector<T>.Empty();
        if (Array.Exists(values, value => double.IsNaN(value) || double.IsInfinity(value)))
        {
            throw new InvalidOperationException("The model's coefficients give a prediction that is not a finite number.");
        }

        return GuardPredictions(Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(values)));
    }

    /// <summary>
    /// Predicts the series at the times the rows of the input ask for, inside the training data or after it.
    /// </summary>
    /// <param name="input">The time in days in the first column, then the same columns as in training.</param>
    /// <returns>One prediction per row.</returns>
    /// <exception cref="InvalidOperationException">The model is not trained.</exception>
    /// <exception cref="ArgumentException">The input lacks a column the model needs, or holds a value it cannot use.</exception>
    public override Vector<T> Predict(Matrix<T> input)
    {
        ProphetDesign design = Design();
        if (input is null) throw new ArgumentNullException(nameof(input));
        return Guarded(Forecaster(design).Predict(design.Prepare(Columns(input))).Value);
    }

    /// <summary>
    /// Predicts the rows of the input with the range each value should fall in.
    /// </summary>
    /// <param name="x">The input, as for <see cref="Predict"/>.</param>
    /// <returns>
    /// The predictions and the lower and upper end of each range, which holds the share <c>PredictionIntervalWidth</c> of
    /// <c>UncertaintySamples</c> simulated values.
    /// </returns>
    /// <remarks>
    /// <para>
    /// Every simulation adds noise, and lets the trend go on changing after the training data as often and as strongly as it
    /// did within it. The inherited <c>Seed</c> chooses the random numbers; the same model gives the same ranges every time.
    /// </para>
    /// <para><b>For Beginners:</b> With the default of 0.8, about 8 of 10 future values should fall inside the range. It
    /// widens the further ahead you look.</para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The model is not trained, or <c>UncertaintySamples</c> is 0.</exception>
    public (Vector<T> Predictions, Vector<T> LowerBound, Vector<T> UpperBound) PredictWithIntervals(Matrix<T> x)
    {
        ProphetDesign design = Design();
        if (x is null) throw new ArgumentNullException(nameof(x));
        int samples = _prophetOptions.UncertaintySamples;
        double width = _prophetOptions.PredictionIntervalWidth;
        if (samples <= 0) throw new InvalidOperationException("Prediction intervals are simulated: set UncertaintySamples above 0.");
        if (!(width > 0.0 && width < 1.0)) throw new InvalidOperationException("PredictionIntervalWidth must be between 0 and 1.");

        ProphetForecaster forecaster = Forecaster(design);
        ProphetDesign.Rows rows = design.Prepare(Columns(x));
        (double[] lower, double[] upper) = forecaster.Intervals(rows, width, samples, RandomSeed);
        return (Guarded(forecaster.Predict(rows).Value), Guarded(lower), Guarded(upper));
    }

    /// <summary>
    /// Predicts one row.
    /// </summary>
    /// <param name="input">The time in days, then the same columns as in training.</param>
    /// <returns>The prediction.</returns>
    public override T PredictSingle(Vector<T> input)
    {
        ProphetDesign design = Design();
        if (input is null) throw new ArgumentNullException(nameof(input));
        double[][] columns = Array.ConvertAll(ArimaEstimation.ToDoubles(input), value => new[] { value });
        return Guarded(Forecaster(design).Predict(design.Prepare(columns)).Value)[0];
    }

    // PredictSingle takes a time, not past values, so the generic recursion over a window is not this model's forecast.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Forecasts the values that follow a history which began with the training series.
    /// </summary>
    /// <param name="history">The history, whose length says where the forecast starts; its values are not used.</param>
    /// <param name="steps">The number of values to forecast.</param>
    /// <returns>The forecasts at the times after the history, spaced as the training rows usually were.</returns>
    /// <remarks>
    /// <para>For calendar months, which differ in length, call <see cref="Predict"/> with the dates instead.</para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The model is not trained, or needs more than the time to predict.</exception>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        ProphetDesign design = Design();
        if (history is null) throw new ArgumentNullException(nameof(history), "History cannot be null.");
        if (steps <= 0) throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        if (design.NeededInputs() is { } needed)
        {
            throw new InvalidOperationException(
                $"This model needs the future values of its other inputs ({needed}), which a history does not give: call Predict with the time and those columns.");
        }

        double[] times = Enumerable.Range(history.Length, steps)
            .Select(step => HasTimeAxis ? TimeAxisValueAt(step) : design.Origin + design.Spacing * step).ToArray();
        return Guarded(Forecaster(design).Predict(design.Prepare(new[] { times })).Value);
    }

    /// <summary>
    /// Measures the predictions for test data.
    /// </summary>
    /// <param name="xTest">The input, as for <see cref="Predict"/>.</param>
    /// <param name="yTest">The values that occurred.</param>
    /// <returns>The mean absolute error (MAE), the mean squared error (MSE), its root (RMSE) and R² (R2).</returns>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        return new Dictionary<string, T>
        {
            ["MAE"] = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions),
            ["MSE"] = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions),
            ["RMSE"] = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, predictions),
            ["R2"] = StatisticsHelper<T>.CalculateR2(yTest, predictions),
        };
    }

    // The threshold is the mean absolute error of the training rows plus the chosen number of its standard deviations.
    private void ComputeAnomalyThresholdFromTraining(Matrix<T> x, Vector<T> y)
    {
        double[] targets = ArimaEstimation.ToDoubles(y);
        int[] kept = Enumerable.Range(0, targets.Length).Where(i => !double.IsNaN(targets[i])).ToArray();
        var observed = kept.Length == x.Rows ? x : x.GetRows(kept);
        double[] predictions = ArimaEstimation.ToDoubles(Predict(observed));
        double[] residuals = kept.Select((row, i) => targets[row] - predictions[i]).ToArray();
        (_residualMean, _residualStdDev) = AbsoluteResidualStatistics(ArimaEstimation.ToVector<T>(residuals));
        _anomalyThreshold = NumOps.Add(
            _residualMean, NumOps.Multiply(NumOps.FromDouble(_prophetOptions.AnomalyThresholdSigma), _residualStdDev));
        _hasAnomalyThreshold = true;
    }

    /// <summary>
    /// Marks the rows whose value is further from its prediction than <see cref="GetAnomalyThreshold"/>.
    /// </summary>
    /// <param name="x">The input, as for <see cref="Predict"/>.</param>
    /// <param name="y">The values that occurred; NaN is never an anomaly.</param>
    /// <returns>For every row, whether it is an anomaly.</returns>
    /// <exception cref="InvalidOperationException">The model is not trained, or was trained without <c>EnableAnomalyDetection</c>.</exception>
    public bool[] DetectAnomalies(Matrix<T> x, Vector<T> y)
        => TimeSeriesEngineOps<T>.GreaterThan(ComputeAnomalyScores(x, y), GetAnomalyThreshold());

    /// <summary>
    /// Returns the distance between every value and its prediction.
    /// </summary>
    /// <param name="x">The input, as for <see cref="Predict"/>.</param>
    /// <param name="y">The values that occurred.</param>
    /// <returns>The absolute differences.</returns>
    /// <exception cref="ArgumentException">The input and the values differ in length.</exception>
    public Vector<T> ComputeAnomalyScores(Matrix<T> x, Vector<T> y) => Scores(x, y).Scores;

    private (Vector<T> Predictions, Vector<T> Scores) Scores(Matrix<T> x, Vector<T> y)
    {
        Design();
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (x.Rows != y.Length) throw new ArgumentException($"Input rows ({x.Rows}) must match target length ({y.Length}).");
        Vector<T> predictions = Predict(x);
        return (predictions, Engine.Abs(Engine.Subtract(y, predictions)));
    }

    /// <summary>
    /// Lists the anomalies with their predictions.
    /// </summary>
    /// <param name="x">The input, as for <see cref="Predict"/>.</param>
    /// <param name="y">The values that occurred.</param>
    /// <returns>For every anomaly its row, value, prediction and distance.</returns>
    /// <exception cref="InvalidOperationException">The model is not trained, or was trained without <c>EnableAnomalyDetection</c>.</exception>
    public List<(int Index, T Actual, T Predicted, T Score)> DetectAnomaliesDetailed(Matrix<T> x, Vector<T> y)
    {
        (Vector<T> predictions, Vector<T> scores) = Scores(x, y);
        return TimeSeriesEngineOps<T>.SelectFlagged(
            y, predictions, scores, TimeSeriesEngineOps<T>.GreaterThan(scores, GetAnomalyThreshold()), 0);
    }

    /// <summary>
    /// Gets the distance from the prediction above which a value counts as an anomaly.
    /// </summary>
    /// <exception cref="InvalidOperationException"><c>EnableAnomalyDetection</c> is off, or the model is not trained.</exception>
    public T GetAnomalyThreshold()
    {
        if (!_prophetOptions.EnableAnomalyDetection || !HasAnomalyThreshold)
        {
            throw new InvalidOperationException("Anomaly detection was not enabled. Set EnableAnomalyDetection = true in ProphetOptions and train the model.");
        }

        Design();
        return _anomalyThreshold;
    }

    /// <summary>
    /// Sets the distance from the prediction above which a value counts as an anomaly, in place of the learned one.
    /// </summary>
    /// <param name="threshold">The distance, in the units of the series.</param>
    public void SetAnomalyThreshold(T threshold)
    {
        _anomalyThreshold = threshold;
        _hasAnomalyThreshold = true;
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // A file saved before the flag existed must not inherit a previous fit's threshold.
        state.ResetWhenAbsent("ProphetModel._hasAnomalyThreshold", () =>
        {
            _hasAnomalyThreshold = false;
            _anomalyThreshold = NumOps.Zero;
        });
    }

    /// <inheritdoc/>
    public override void Reset()
    {
        base.Reset();
        _k = NumOps.Zero;
        _m = NumOps.Zero;
        _delta = Vector<T>.Empty();
        _seasonalComponents = Vector<T>.Empty();
        _draws = new Matrix<T>(0, 0);
        _trainedCoefficients = Array.Empty<double>();
        _noise = 0.0;
        _curvature = Array.Empty<double>();
        _design = null;
        ClearAnomalyStatistics();
    }

    private void ClearAnomalyStatistics()
    {
        _hasAnomalyThreshold = false;
        _anomalyThreshold = NumOps.Zero;
        _residualStdDev = NumOps.Zero;
        _residualMean = NumOps.Zero;
    }

    /// <summary>Writes the settings that are lists and what training learned about the data.</summary>
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(StateFormatMarker);
        writer.Write(CurrentStateFormat);

        writer.Write(_prophetOptions.Changepoints.Count);
        foreach (double changepoint in ArimaEstimation.ToDoubles(new Vector<T>(_prophetOptions.Changepoints.ToArray()))) writer.Write(changepoint);
        writer.Write(_prophetOptions.Seasonalities.Count);
        foreach (ProphetSeasonality seasonality in _prophetOptions.Seasonalities)
        {
            writer.Write(seasonality.Name);
            writer.Write(seasonality.Period);
            writer.Write(seasonality.FourierOrder);
            WriteOptional(writer, seasonality.PriorScale);
            WriteOptional(writer, (double?)(int?)seasonality.Mode);
            WriteOptional(writer, seasonality.ConditionColumn);
        }

        writer.Write(_prophetOptions.Holidays.Count);
        foreach (ProphetHoliday holiday in _prophetOptions.Holidays)
        {
            writer.Write(holiday.Name);
            writer.Write(holiday.Date.Ticks);
            writer.Write(holiday.LowerWindow);
            writer.Write(holiday.UpperWindow);
            WriteOptional(writer, holiday.PriorScale);
        }

        writer.Write(_prophetOptions.Regressors.Count);
        foreach (ProphetRegressor regressor in _prophetOptions.Regressors)
        {
            WriteOptional(writer, regressor.PriorScale);
            WriteOptional(writer, regressor.Standardize is { } standardize ? (standardize ? 1.0 : 0.0) : null);
            WriteOptional(writer, (double?)(int?)regressor.Mode);
        }

        writer.Write(_design is not null);
        _design?.Write(writer);
    }

    /// <summary>
    /// Reads the current design and the unambiguous format-2 design. Earlier formats used a different curve.
    /// </summary>
    /// <exception cref="InvalidDataException">The saved design is invalid, ambiguous, or from an unsupported format.</exception>
    protected override void DeserializeCore(BinaryReader reader)
    {
        int format = 0;
        if (reader.BaseStream.Length - reader.BaseStream.Position >= 2 * sizeof(int) && reader.ReadInt32() == StateFormatMarker)
        {
            format = reader.ReadInt32();
        }

        if (format != 2 && format != CurrentStateFormat)
        {
            throw new InvalidDataException(
                $"This {GetType().Name} was saved in state format {format}. Only formats 2 and {CurrentStateFormat} can be loaded. " +
                "The fitted curve and the design layout have changed. Train the model and save it again.");
        }

        var changepoints = new double[ProphetDesign.ReadCount(reader)];
        for (int i = 0; i < changepoints.Length; i++) changepoints[i] = reader.ReadDouble();
        var seasonalities = new List<ProphetSeasonality>();
        for (int i = ProphetDesign.ReadCount(reader); i > 0; i--)
        {
            seasonalities.Add(new ProphetSeasonality
            {
                Name = reader.ReadString(),
                Period = reader.ReadDouble(),
                FourierOrder = reader.ReadInt32(),
                PriorScale = ReadOptional(reader),
                Mode = (ProphetComponentMode?)(int?)ReadOptional(reader),
                ConditionColumn = (int?)ReadOptional(reader),
            });
        }

        var holidays = new List<ProphetHoliday>();
        for (int i = ProphetDesign.ReadCount(reader); i > 0; i--)
        {
            holidays.Add(new ProphetHoliday
            {
                Name = reader.ReadString(),
                Date = new DateTime(reader.ReadInt64()),
                LowerWindow = reader.ReadInt32(),
                UpperWindow = reader.ReadInt32(),
                PriorScale = ReadOptional(reader),
            });
        }

        var regressors = new List<ProphetRegressor>();
        for (int i = ProphetDesign.ReadCount(reader); i > 0; i--)
        {
            regressors.Add(new ProphetRegressor
            {
                PriorScale = ReadOptional(reader),
                Standardize = ReadOptional(reader) is { } standardize ? standardize != 0.0 : null,
                Mode = (ProphetComponentMode?)(int?)ReadOptional(reader),
            });
        }

        _design = reader.ReadBoolean() ? ProphetDesign.Read(reader, includesOrigin: format >= 3) : null;
        if (_design is null && reader.BaseStream.Position != reader.BaseStream.Length)
        {
            throw new InvalidDataException("The saved Prophet state contains unexpected trailing data.");
        }
        _prophetOptions.Changepoints = new List<T>(ArimaEstimation.ToVector<T>(changepoints));
        _prophetOptions.Seasonalities = seasonalities;
        _prophetOptions.Holidays = holidays;
        _prophetOptions.Regressors = regressors;
    }

    private static void WriteOptional(BinaryWriter writer, double? value)
    {
        writer.Write(value.HasValue);
        if (value is { } number) writer.Write(number);
    }

    private static double? ReadOptional(BinaryReader reader) => reader.ReadBoolean() ? reader.ReadDouble() : null;

    /// <summary>
    /// Gets a description of the model: its settings and what training found.
    /// </summary>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var info = new Dictionary<string, object>
        {
            ["ModelName"] = "Prophet Time Series Model",
            ["Growth"] = _prophetOptions.Growth.ToString(),
            ["SeasonalityMode"] = _prophetOptions.SeasonalityMode.ToString(),
            ["McmcSamples"] = _prophetOptions.McmcSamples,
        };
        if (_design is { } design)
        {
            info["TrendRate"] = NumOps.ToDouble(_k);
            info["TrendOffset"] = NumOps.ToDouble(_m);
            info["Scale"] = design.Scale;
            info["NoiseStandardDeviation"] = _noise * design.Scale;
            info["ChangepointCount"] = design.NoChangepoints ? 0 : design.Changepoints.Length;
            info["Changepoints"] = design.NoChangepoints
                ? Array.Empty<double>()
                : Array.ConvertAll(design.Changepoints, value => design.Start + value * design.Span);
            info["Seasonalities"] = design.Seasonalities.Select(season => $"{season.Name} ({season.Order})").ToArray();
            info["HolidayColumnCount"] = design.HolidayColumnCount;
            info["RegressorCount"] = design.RegressorCount;
        }

        var metadata = new ModelMetadata<T> { AdditionalInfo = info };
        metadata.SetModelDataProvider(() => SerializeForMetadata());
        return metadata;
    }

    /// <summary>Creates an untrained model with a copy of the options.</summary>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
        => new ProphetModel<T, TInput, TOutput>(new ProphetOptions<T, TInput, TOutput>(_prophetOptions));
}
