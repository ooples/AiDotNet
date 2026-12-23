using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Parameters;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements a Vector Autoregressive Moving Average (VARMA) model for multivariate time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The VARMA model extends the Vector Autoregressive (VAR) model by incorporating Moving Average (MA) terms,
/// allowing it to capture more complex dynamics in multivariate time series data. It models the relationships
/// between multiple time series variables and their past values, as well as past error terms.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// A VARMA model helps you forecast multiple related time series at once, accounting for:
/// 
/// - How each variable depends on its own past values
/// - How each variable depends on other variables' past values
/// - How past prediction errors affect current values
/// 
/// For example, if you're analyzing economic data, a VARMA model could simultaneously forecast:
/// - GDP growth
/// - Unemployment rate
/// - Inflation rate
/// 
/// While accounting for how these variables affect each other and incorporating information
/// from past prediction errors to improve accuracy.
/// 
/// Think of it as a sophisticated forecasting system that recognizes both the interconnections
/// between different variables and learns from its own mistakes.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var multivariateMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var targetVector = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a VARMA model for multivariate time series (e.g., GDP + unemployment)
/// var options = new VARMAModelOptions&lt;double&gt; { LagOrder = 1};
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new VARMAModel&lt;double&gt;(options))
///     .Build(multivariateMatrix, targetVector);
/// Vector&lt;double&gt; forecast = result.Predict(inputMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Multiple Time Series", "https://doi.org/10.1002/0471667196", Year = 2005, Authors = "Helmut Lütkepohl")]
public partial class VARMAModel<T> : VectorAutoRegressionModel<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public VARMAModel()
        : this(new VARMAModelOptions<T>())
    {
    }

    /// <summary>
    /// Configuration options specific to the VARMA model.
    /// </summary>
    private readonly VARMAModelOptions<T> _varmaOptions;

    /// <summary>
    /// Matrix of Moving Average (MA) coefficients that capture the dependency on past error terms.
    /// </summary>
    [FittedParameter]
    private Matrix<T> _maCoefficients;

    /// <summary>
    /// Matrix of residuals (errors) from the model fit.
    /// </summary>
    // Fitted from the training rows: saved with the model, but no part of the parameter vector, so nothing that sets
    // parameters can overwrite it.
    [FittedParameter(InputSized = true)]
    private Matrix<T> _residuals;

    /// <summary>
    /// The covariance of the innovations, estimated with the coefficients by exact maximum likelihood; empty when the
    /// model was fitted without a moving-average part or the likelihood fit failed.
    /// </summary>
    // A statistic of the residuals (statsmodels' sigma_u), kept out of the parameter vector like them: predictions
    // filter with it, so overwriting it would change the forecasts of unchanged coefficients.
    [FittedParameter(InputSized = true)]
    private Matrix<T> _innovationCovariance = Matrix<T>.Empty();

    /// <summary>
    /// Initializes a new instance of the VARMAModel class with the specified options.
    /// </summary>
    /// <param name="options">The configuration options for the VARMA model.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// When you create a VARMA model, you need to specify several options:
    /// 
    /// - Output Dimension: How many different time series you're modeling together
    /// - AR Lag: How many past time periods to consider for the autoregressive part
    /// - MA Lag: How many past time periods to consider for the moving average part
    /// 
    /// For example, if you're modeling quarterly economic indicators with:
    /// - 3 variables (GDP, unemployment, inflation)
    /// - AR Lag of 4 (consider the past year of data)
    /// - MA Lag of 2 (consider prediction errors from the past two quarters)
    /// 
    /// The constructor initializes the model structure based on these specifications.
    /// The MA coefficients matrix will have dimensions based on the output dimension and MA lag.
    /// </para>
    /// </remarks>
    public VARMAModel(VARMAModelOptions<T> options) : base(options)
    {
        _varmaOptions = options;
        _maCoefficients = new Matrix<T>(options.OutputDimension, options.OutputDimension * options.MaLag);
        _residuals = Matrix<T>.Empty();
    }

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new VARMAModel<T>(new VARMAModelOptions<T>
        {
            Lag = _varmaOptions.Lag,
            OutputDimension = _varmaOptions.OutputDimension,
            DecompositionType = _varmaOptions.DecompositionType,
            MaLag = _varmaOptions.MaLag,
            LagOrder = _varmaOptions.LagOrder,
            IncludeTrend = _varmaOptions.IncludeTrend,
            SeasonalPeriod = _varmaOptions.SeasonalPeriod,
            AutocorrelationCorrection = _varmaOptions.AutocorrelationCorrection,
            ModelType = _varmaOptions.ModelType,
            LossFunction = _varmaOptions.LossFunction,
            MaxPredictionAbsValue = _varmaOptions.MaxPredictionAbsValue,
            MaxTrainingTimeSeconds = _varmaOptions.MaxTrainingTimeSeconds,
            UseEarlyStopping = _varmaOptions.UseEarlyStopping,
            EarlyStoppingPatience = _varmaOptions.EarlyStoppingPatience,
            EarlyStoppingMinDelta = _varmaOptions.EarlyStoppingMinDelta,
            DecompositionMethod = _varmaOptions.DecompositionMethod,
            UseIntercept = _varmaOptions.UseIntercept,
            Seed = _varmaOptions.Seed
        });
    }

    /// <summary>
    /// Generates forecasts using the trained VARMA model.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <returns>A vector of forecasted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// When making predictions with a VARMA model, two components are combined:
    /// 
    /// 1. The AR (autoregressive) prediction:
    ///    - This comes from the VAR part of the model
    ///    - It's based on past values of all variables
    /// 
    /// 2. The MA (moving average) prediction:
    ///    - This is based on past prediction errors
    ///    - It helps correct for systematic errors the AR part might make
    /// 
    /// The final prediction is the sum of these two components.
    /// 
    /// For example, if the AR part predicts economic growth of 2.5%, but the model has
    /// consistently underestimated growth by about 0.3% recently, the MA part might
    /// add that 0.3% correction, resulting in a final prediction of 2.8% growth.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Fits the VAR part, then the MA part on its residuals.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This override did not exist, which is why the model was a VAR. Every piece of the moving
    /// average was written -- EstimateMACoefficients, PrepareLaggedResiduals, PredictMA,
    /// CalculateResiduals -- and each had exactly ONE reference in the file: its own definition.
    /// Nothing called any of them. _residuals never left Matrix&lt;T&gt;.Empty() and
    /// _maCoefficients stayed zero, and both were serialized anyway.
    /// </para>
    /// <para>
    /// VARMA is a VAR plus a moving average of its own errors. Fitting one and not the other gives
    /// a model that is not wrong so much as not the model asked for: the AR part predicts, and the
    /// systematic error the MA part exists to correct is left in.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        base.TrainCore(x, y);

        double[][] rows = TrainedRows();
        int n = rows.Length;
        int m = n == 0 ? 0 : rows[0].Length;
        int p = AutoregressiveOrder;
        int q = Math.Max(0, _varmaOptions.MaLag);
        _maCoefficients = new Matrix<T>(m, m * q);
        _residuals = Matrix<T>.Empty();

        // Cleared before any early return: a short retrain must not pair the new VAR coefficients with the previous
        // fit's covariance (which would route predictions through the exact filter of a model never fitted).
        _innovationCovariance = Matrix<T>.Empty();

        // Hannan and Rissanen: a long autoregression stands in for the errors nobody observes, and each series is
        // then regressed on its lags and on the lagged errors together. (The moving-average part was a
        // regression of the autoregression's residuals on themselves, added to every prediction in a cycle.)
        int longOrder = p + q;
        int start = longOrder + q;
        int regressors = 1 + m * (p + q);
        if (q == 0 || n - start < regressors + 2)
        {
            return;
        }

        var errors = new double[n][];
        for (int t = 0; t < n; t++) errors[t] = new double[m];
        for (int i = 0; i < m; i++)
        {
            double[] beta = ArimaEstimation.LeastSquares(Design(rows, null, longOrder, 0, longOrder, n), Column(rows, i, longOrder, n));
            for (int t = longOrder; t < n; t++) errors[t][i] = rows[t][i] - Fitted(beta, rows, null, longOrder, 0, t);
        }

        var intercepts = new double[m];
        var autoregressive = new double[m][];
        var movingAverage = new double[m][];
        double[][] design = Design(rows, errors, p, q, start, n);
        for (int i = 0; i < m; i++)
        {
            double[] beta = ArimaEstimation.LeastSquares(design, Column(rows, i, start, n));
            intercepts[i] = beta[0];
            autoregressive[i] = beta.Skip(1).Take(m * p).ToArray();
            movingAverage[i] = beta.Skip(1 + m * p).Take(m * q).ToArray();
        }

        // Exact maximum likelihood from the Hannan-Rissanen estimate and from the autoregression alone (no moving
        // average), keeping the higher likelihood: the estimate statsmodels' VARMAX makes. Hannan-Rissanen is only
        // its starting point; on its own it is a consistent but inefficient estimate, and its forecasts differ.
        // The MA coefficients and covariance are staged until the fit is committed. Above the exact fit's budget
        // (VarmaMaximumLikelihood.WithinExactBudget) the estimate is null and Hannan-Rissanen stands.
        var hannanRissanen = new VarmaMaximumLikelihood.Fit
        {
            Intercepts = intercepts,
            Ar = autoregressive,
            Ma = movingAverage,
            Covariance = ResidualCovariance(rows, design, intercepts, autoregressive, movingAverage, start, m),
        };
        var autoregression = new VarmaMaximumLikelihood.Fit
        {
            Intercepts = ArimaEstimation.ToDoubles(FittedIntercepts),
            Ar = RowsOf(Coefficients),
            Ma = Enumerable.Range(0, m).Select(_ => new double[m * q]).ToArray(),
            Covariance = hannanRissanen.Covariance,
        };
        var exact = VarmaMaximumLikelihood.Estimate(
            rows, p, q, new[] { hannanRissanen, autoregression }, ArmaFitMaxIterations, ArmaFitTolerance, TrainingCancellationToken);

        // Cancelled (deadline or caller): keep the coherent VAR fit base.TrainCore made, with no moving average,
        // rather than committing a partial search or starting another pass over the history.
        if (TrainingCancellationToken.IsCancellationRequested)
        {
            return;
        }

        Matrix<T> covariance = Matrix<T>.Empty();
        if (exact is not null)
        {
            intercepts = exact.Intercepts;
            autoregressive = exact.Ar;
            movingAverage = exact.Ma;
            covariance = new Matrix<T>(m, m);
            for (int i = 0; i < m; i++)
            {
                covariance.SetRow(i, ArimaEstimation.ToVector<T>(Enumerable.Range(0, m).Select(j => exact.Covariance[i, j]).ToArray()));
            }
        }

        for (int i = 0; i < m; i++) _maCoefficients.SetRow(i, ArimaEstimation.ToVector<T>(movingAverage[i]));
        _innovationCovariance = covariance;

        // The residuals of the fitted model itself, each from the residuals before it.
        SetFit(intercepts, autoregressive, Array.Empty<double[]>());
        double[][] predicted = PredictRows(rows, 0);
        var residuals = new double[Math.Max(n - p, 0)][];
        for (int t = p; t < n; t++)
        {
            residuals[t - p] = new double[m];
            for (int i = 0; i < m; i++) residuals[t - p][i] = rows[t][i] - predicted[t][i];
        }

        SetFit(intercepts, autoregressive, residuals);
        _residuals = new Matrix<T>(residuals.Length, m);
        for (int t = 0; t < residuals.Length; t++) _residuals.SetRow(t, ArimaEstimation.ToVector<T>(residuals[t]));
    }

    /// <summary>
    /// Clears the fitted state, including the moving-average coefficients and the innovation covariance, so a
    /// retrain never pairs new coefficients with the previous fit's covariance.
    /// </summary>
    public override void Reset()
    {
        base.Reset();
        _maCoefficients = new Matrix<T>(_varmaOptions.OutputDimension, _varmaOptions.OutputDimension * Math.Max(0, _varmaOptions.MaLag));
        _residuals = Matrix<T>.Empty();
        _innovationCovariance = Matrix<T>.Empty();
    }

    /// <summary>
    /// Clears the innovation covariance before a checkpoint is restored, so a checkpoint that does not carry it (saved
    /// before it existed) leaves it empty, as it does in a fresh model, instead of keeping an already fitted model's
    /// covariance; a checkpoint that names it restores it.
    /// </summary>
    private protected override void ClearStateBeforeRestore()
    {
        _innovationCovariance = Matrix<T>.Empty();
    }

    private protected override int MovingAverageOrder =>
        _maCoefficients.Rows == 0 ? 0 : _maCoefficients.Columns / _maCoefficients.Rows;

    private protected override Matrix<T> MovingAverageCoefficients(int lag)
    {
        int m = _maCoefficients.Rows;
        var block = new Matrix<T>(m, m);
        for (int i = 0; i < m; i++)
        {
            _maCoefficients.AsSpan().Slice((i * _maCoefficients.Columns) + ((lag - 1) * m), m).CopyTo(block.AsWritableSpan().Slice(i * m, m));
        }

        return block;
    }

    // The maximum likelihood estimate of the innovations' covariance when there is one, as in statsmodels' VARMAX.
    private protected override Matrix<T> EstimateResidualCovariance() =>
        _innovationCovariance.Rows > 0 ? _innovationCovariance : base.EstimateResidualCovariance();

    // The errors of the lagged values are not given, so they are filtered from those values alone, the oldest first.
    private protected override T NextValue(Vector<T> lagged, int variable)
    {
        int p = AutoregressiveOrder;
        if (MovingAverageOrder == 0 || p == 0) return base.NextValue(lagged, variable);

        int m = lagged.Length / p;
        var history = new double[p][];
        for (int row = 0; row < p; row++)
        {
            history[row] = ArimaEstimation.ToDoubles(lagged.Slice((p - 1 - row) * m, m));
        }

        return NumOps.FromDouble(PredictRows(history, 1)[p][variable]);
    }

    private protected override string EstimatorName =>
        _innovationCovariance.Rows > 0 ? "exact maximum likelihood"
        : _residuals.Rows > 0 ? "Hannan-Rissanen regression"
        : "least squares without a moving average";

    // The covariance of the Hannan-Rissanen regression's residuals, the likelihood search's starting covariance.
    private static double[,] ResidualCovariance(double[][] rows, double[][] design, double[] intercepts, double[][] ar, double[][] ma, int start, int m)
    {
        var covariance = new double[m, m];
        int count = rows.Length - start;
        var residuals = new double[m][];
        for (int i = 0; i < m; i++)
        {
            double[] beta = new[] { intercepts[i] }.Concat(ar[i]).Concat(ma[i]).ToArray();
            residuals[i] = new double[count];
            for (int t = 0; t < count; t++)
            {
                double fitted = 0.0;
                for (int c = 0; c < beta.Length; c++) fitted += beta[c] * design[c][t];
                residuals[i][t] = rows[start + t][i] - fitted;
            }
        }

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < m; j++)
            {
                double sum = 0.0;
                for (int t = 0; t < count; t++) sum += residuals[i][t] * residuals[j][t];
                covariance[i, j] = count > 0 ? sum / count : (i == j ? 1.0 : 0.0);
            }
        }

        return covariance;
    }

    // The regressors of rows `from` to `to`: a constant, the `p` rows before each (newest first), and the `q`
    // rows of errors before each.
    private static double[][] Design(double[][] rows, double[][]? errors, int p, int q, int from, int to)
    {
        int m = rows[0].Length;
        int count = Math.Max(to - from, 0);
        var columns = new double[1 + m * (p + (errors is null ? 0 : q))][];
        for (int c = 0; c < columns.Length; c++) columns[c] = new double[count];
        for (int t = from; t < to; t++)
        {
            columns[0][t - from] = 1.0;
            for (int lag = 1; lag <= p; lag++)
            {
                for (int j = 0; j < m; j++) columns[1 + (lag - 1) * m + j][t - from] = rows[t - lag][j];
            }

            if (errors is null) continue;
            for (int lag = 1; lag <= q; lag++)
            {
                for (int j = 0; j < m; j++) columns[1 + m * p + (lag - 1) * m + j][t - from] = errors[t - lag][j];
            }
        }

        return columns;
    }

    private static double[] Column(double[][] rows, int index, int from, int to)
    {
        var column = new double[Math.Max(to - from, 0)];
        for (int t = from; t < to; t++) column[t - from] = rows[t][index];
        return column;
    }

    private static double Fitted(double[] beta, double[][] rows, double[][]? errors, int p, int q, int time)
    {
        int m = rows[0].Length;
        double value = beta[0];
        for (int lag = 1; lag <= p; lag++)
        {
            for (int j = 0; j < m; j++) value += beta[1 + (lag - 1) * m + j] * rows[time - lag][j];
        }

        if (errors is null) return value;
        for (int lag = 1; lag <= q; lag++)
        {
            for (int j = 0; j < m; j++) value += beta[1 + m * p + (lag - 1) * m + j] * errors[time - lag][j];
        }

        return value;
    }

    // The autoregressive step plus the moving-average coefficients times the errors of the steps before: inside
    // the history an error is the observation less its prediction, and past it there is none.
    private protected override double[][] PredictRows(double[][] observed, int steps)
    {
        int n = observed.Length;
        int p = AutoregressiveOrder;
        int q = _maCoefficients.Rows == 0 ? 0 : Math.Max(0, _varmaOptions.MaLag);
        if (q == 0 || _maCoefficients.Columns == 0)
        {
            return base.PredictRows(observed, steps);
        }

        if (n < p || n == 0)
        {
            throw new ArgumentException($"The history must contain at least {Math.Max(p, 1)} observation(s). Found {n}.", nameof(observed));
        }

        int m = observed[0].Length;
        double[] intercepts = ArimaEstimation.ToDoubles(FittedIntercepts);
        double[][] coefficients = RowsOf(Coefficients);
        double[][] movingAverage = RowsOf(_maCoefficients);
        if (_innovationCovariance.Rows == m && _innovationCovariance.Columns == m)
        {
            // The exact Kalman-filter predictions of the fitted model.
            var fit = new VarmaMaximumLikelihood.Fit
            {
                Intercepts = intercepts,
                Ar = coefficients,
                Ma = movingAverage,
                Covariance = new double[m, m],
            };
            double[][] covarianceRows = RowsOf(_innovationCovariance);
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < m; j++) fit.Covariance[i, j] = covarianceRows[i][j];
            }

            double[][]? exactRows = VarmaMaximumLikelihood.Predict(fit, observed, steps);
            if (exactRows is not null) return exactRows;
        }

        var rows = new List<double[]>(observed);
        var errors = new double[n + steps][];
        var predicted = new double[n + steps][];
        for (int t = 0; t < n + steps; t++)
        {
            errors[t] = new double[m];
            if (t < p)
            {
                predicted[t] = (double[])observed[Math.Max(t - 1, 0)].Clone();
                continue;
            }

            double[] prediction = AutoregressiveStep(rows, t, intercepts, coefficients);
            for (int i = 0; i < m; i++)
            {
                for (int lag = 1; lag <= q && t - lag >= 0; lag++)
                {
                    for (int j = 0; j < m; j++) prediction[i] += movingAverage[i][(lag - 1) * m + j] * errors[t - lag][j];
                }
            }

            predicted[t] = prediction;
            if (t < n)
            {
                for (int i = 0; i < m; i++) errors[t][i] = observed[t][i] - prediction[i];
            }
            else
            {
                rows.Add(prediction);
            }
        }

        return predicted;
    }

    /// <summary>
    /// Serializes the model's core parameters to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Serialization is the process of converting the model's state into a format that can be saved to disk.
    /// This allows you to save a trained model and load it later without having to retrain it.
    /// 
    /// This method:
    /// 1. First calls the base class's serialization method to save the VAR part of the model
    /// 2. Then saves the VARMA-specific options (like the MA lag)
    /// 3. Finally saves the MA coefficients matrix
    /// 
    /// The MA coefficients are saved row by row, column by column, as double values.
    /// This ensures that when the model is loaded later, it will make exactly the same
    /// predictions as it did before being saved.
    /// 
    /// Serialization is particularly useful for:
    /// - Deploying models to production environments
    /// - Sharing models between different applications
    /// - Saving computation time by not having to retrain complex models
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes the model's core parameters from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Deserialization is the process of loading a previously saved model from disk.
    /// This method reads the model's parameters from a file and reconstructs the model
    /// exactly as it was when it was saved.
    /// 
    /// This method:
    /// 1. First calls the base class's deserialization method to load the VAR part of the model
    /// 2. Then loads the VARMA-specific options (like the MA lag)
    /// 3. Finally loads the MA coefficients matrix
    /// 
    /// The MA coefficients are read in the same order they were written: row by row, column by column.
    /// 
    /// After deserialization, the model is ready to make predictions without needing to be retrained.
    /// This is particularly useful when:
    /// - You have a complex model that took a long time to train
    /// - You want to ensure consistent predictions across different runs or applications
    /// - You're deploying a model to a production environment where training isn't feasible
    /// </para>
    /// </remarks>

}
