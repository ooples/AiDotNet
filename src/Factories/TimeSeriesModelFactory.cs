global using AiDotNet.TimeSeries;

namespace AiDotNet.Factories;

/// <summary>
/// A factory class that creates time series models for forecasting and analysis.
/// </summary>
/// <typeparam name="T">The data type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Time series models are specialized algorithms that analyze data collected over time 
/// (like daily temperatures, monthly sales, or yearly population) to identify patterns and make predictions 
/// about future values.
/// </para>
/// <para>
/// This factory helps you create different types of time series models without needing to know their 
/// internal implementation details. Think of it like ordering a specific tool from a catalog - you just 
/// specify what you need, and the factory provides it.
/// </para>
/// </remarks>
public class TimeSeriesModelFactory<T, TInput, TOutput>
{
    /// <summary>
    /// Creates a time series model of the specified type with custom options.
    /// </summary>
    /// <param name="modelType">The type of time series model to create.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <returns>An implementation of ITimeSeriesModel&lt;T> for the specified model type.</returns>
    /// <exception cref="ArgumentException">Thrown when an unsupported model type is specified or when the options don't match the model type.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method creates a specific type of time series model with custom settings. 
    /// Different models are better suited for different types of time series data.
    /// </para>
    /// <para>
    /// Choose the model that best matches the patterns in your data. For example:
    /// - Use ARIMA for data with trends but no seasonality
    /// - Use SARIMA for data with both trends and seasonal patterns
    /// - Use Exponential Smoothing when recent observations are more important than older ones
    /// - Use Prophet for data with multiple seasonal patterns and holiday effects
    /// </para>
    /// <para>
    /// Note that you must provide options that match the model type. For example, if you specify 
    /// TimeSeriesModelType.ARIMA, you must provide ARIMAOptions&lt;T>.
    /// </para>
    /// <para>
    /// <b>ARIMA from base options has no drift by default.</b> Plain TimeSeriesRegressionOptions&lt;T> name no orders, so ARIMA
    /// gets one term of each kind and reads the differencing and the season off the data. If it differences the series, the
    /// model has no term for a steady rise or fall, as in statsmodels, and its long forecasts can level off. To add the term,
    /// set <c>Trend = AutoRegressiveTrend.ConstantAndLinear</c>: with one difference that is the drift, without differencing
    /// it is a straight line, and with two differences, which follow a changing slope by themselves, it adds nothing.
    /// </para>
    /// </remarks>
    public static ITimeSeriesModel<T> CreateModel(TimeSeriesModelType modelType, TimeSeriesRegressionOptions<T> options)
    {
        // If the options are already the correct specific type, use them directly
        // Otherwise, convert the base options to the appropriate model-specific options
        var modelOptions = ConvertToModelSpecificOptions(modelType, options);

        return (modelType, modelOptions) switch
        {
            (TimeSeriesModelType.ARIMA, ARIMAOptions<T> arimaOptions) => new ARIMAModel<T>(arimaOptions),
            (TimeSeriesModelType.SARIMA, SARIMAOptions<T> sarimaOptions) => new SARIMAModel<T>(sarimaOptions),
            (TimeSeriesModelType.ARMA, ARMAOptions<T> armaOptions) => new ARMAModel<T>(armaOptions),
            (TimeSeriesModelType.AutoRegressive, ARModelOptions<T> arOptions) => new ARModel<T>(arOptions),
            (TimeSeriesModelType.MA, MAModelOptions<T> maOptions) => new MAModel<T>(maOptions),
            (TimeSeriesModelType.ExponentialSmoothing, ExponentialSmoothingOptions<T> esOptions) =>
                new ExponentialSmoothingModel<T>(esOptions),
            (TimeSeriesModelType.SimpleExponentialSmoothing, ExponentialSmoothingOptions<T> esOptions) =>
                new ExponentialSmoothingModel<T>(esOptions),
            (TimeSeriesModelType.DoubleExponentialSmoothing, ExponentialSmoothingOptions<T> esOptions) =>
                new ExponentialSmoothingModel<T>(esOptions),
            (TimeSeriesModelType.TripleExponentialSmoothing, ExponentialSmoothingOptions<T> esOptions) =>
                new ExponentialSmoothingModel<T>(esOptions),
            (TimeSeriesModelType.StateSpace, StateSpaceModelOptions<T> ssOptions) => new StateSpaceModel<T>(ssOptions),
            (TimeSeriesModelType.TBATS, TBATSModelOptions<T> tbatsOptions) => new TBATSModel<T>(tbatsOptions),
            (TimeSeriesModelType.DynamicRegressionWithARIMAErrors, DynamicRegressionWithARIMAErrorsOptions<T> drOptions) => new DynamicRegressionWithARIMAErrors<T>(drOptions),
            (TimeSeriesModelType.ARIMAX, ARIMAXModelOptions<T> arimaxOptions) => new ARIMAXModel<T>(arimaxOptions),
            (TimeSeriesModelType.GARCH, GARCHModelOptions<T> garchOptions) => new GARCHModel<T>(garchOptions),
            (TimeSeriesModelType.VAR, VARModelOptions<T> varOptions) => new VectorAutoRegressionModel<T>(varOptions),
            (TimeSeriesModelType.VARMA, VARMAModelOptions<T> varmaOptions) => new VARMAModel<T>(varmaOptions),
            (TimeSeriesModelType.ProphetModel, ProphetOptions<T, TInput, TOutput> prophetOptions) => new ProphetModel<T, TInput, TOutput>(prophetOptions),
            (TimeSeriesModelType.NeuralNetworkARIMA, NeuralNetworkARIMAOptions<T> nnarimaOptions) => new NeuralNetworkARIMAModel<T>(nnarimaOptions),
            (TimeSeriesModelType.BayesianStructuralTimeSeriesModel, BayesianStructuralTimeSeriesOptions<T> bstsOptions) => new BayesianStructuralTimeSeriesModel<T>(bstsOptions),
            (TimeSeriesModelType.SpectralAnalysis, SpectralAnalysisOptions<T> saOptions) => new SpectralAnalysisModel<T>(saOptions),
            (TimeSeriesModelType.STLDecomposition, STLDecompositionOptions<T> stlOptions) => new STLDecomposition<T>(stlOptions),
            (TimeSeriesModelType.InterventionAnalysis, InterventionAnalysisOptions<T, Matrix<T>, Vector<T>> iaOptions) => new InterventionAnalysisModel<T>(iaOptions),
            (TimeSeriesModelType.TransferFunctionModel, TransferFunctionOptions<T, Matrix<T>, Vector<T>> tfOptions) => new TransferFunctionModel<T>(tfOptions),
            (TimeSeriesModelType.UnobservedComponentsModel, UnobservedComponentsOptions<T, TInput, TOutput> ucOptions) => new UnobservedComponentsModel<T, TInput, TOutput>(ucOptions),
            _ => throw new ArgumentException($"Unsupported model type or invalid options: {modelType}")
        };
    }

    /// <summary>
    /// Converts base TimeSeriesRegressionOptions to the appropriate model-specific options type.
    /// </summary>
    /// <param name="modelType">The type of time series model.</param>
    /// <param name="options">The base options to convert.</param>
    /// <returns>Model-specific options if conversion is needed, or the original options if already correct type.</returns>
    private static TimeSeriesRegressionOptions<T> ConvertToModelSpecificOptions(TimeSeriesModelType modelType, TimeSeriesRegressionOptions<T> options)
    {
        var converted = ConvertStructuralOptions(modelType, options);
        if (ReferenceEquals(converted, options))
        {
            return converted;
        }

        // The model-specific options above carry the structural settings each model maps in its own way. The settings
        // every time series model shares are carried over as they are: dropping them made Trend, LossFunction,
        // MaxPredictionAbsValue and the early-stopping settings silently do nothing for any model built from base
        // options (TimeSeriesRegression's inner model, for one).
        converted.Trend = options.Trend;
        converted.LossFunction = options.LossFunction;
        converted.MaxPredictionAbsValue = options.MaxPredictionAbsValue;
        converted.MaxTrainingTimeSeconds = options.MaxTrainingTimeSeconds;
        converted.UseEarlyStopping = options.UseEarlyStopping;
        converted.EarlyStoppingPatience = options.EarlyStoppingPatience;
        converted.EarlyStoppingMinDelta = options.EarlyStoppingMinDelta;
        converted.Seed = options.Seed;

        // SARIMA's Auto is SARIMAX's default, no constant; base options describe a series with a level of its own.
        if (converted is SARIMAOptions<T> && options.Trend == AiDotNet.Enums.AutoRegressiveTrend.Auto)
        {
            converted.Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant;
        }

        return converted;
    }

    private static TimeSeriesRegressionOptions<T> ConvertStructuralOptions(TimeSeriesModelType modelType, TimeSeriesRegressionOptions<T> options)
    {
        // Base options say how many past values a model reads; each model has its own name for that (ARIMA's P, VAR's Lag).
        int lags = Math.Max(1, options.LagOrder);

        // If options is already the correct specific type, return as-is
        return modelType switch
        {
            TimeSeriesModelType.ARIMA when options is ARIMAOptions<T> => options,
            // Base options name no differencing and no seasonal orders, so the model chooses them from the data.
            TimeSeriesModelType.ARIMA => new ARIMAOptions<T>
            {
                P = lags,
                D = -1,
                Q = 1,
                SeasonalP = 1,
                SeasonalD = -1,
                SeasonalQ = 1,
                AutoDetectSeasonality = true,
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
                AutocorrelationCorrection = options.AutocorrelationCorrection
            },

            TimeSeriesModelType.SARIMA when options is SARIMAOptions<T> => options,
            TimeSeriesModelType.SARIMA => new SARIMAOptions<T>
            {
                P = lags,
                D = -1,
                Q = 1,
                SeasonalP = 1,
                SeasonalD = -1,
                SeasonalQ = 1,
                LagOrder = lags,
                SeasonalPeriod = options.SeasonalPeriod > 0 ? options.SeasonalPeriod : 12
            },

            TimeSeriesModelType.ARMA when options is ARMAOptions<T> => options,
            TimeSeriesModelType.ARMA => new ARMAOptions<T>
            {
                AROrder = lags,
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod
            },

            TimeSeriesModelType.AutoRegressive when options is ARModelOptions<T> => options,
            TimeSeriesModelType.AutoRegressive => new ARModelOptions<T>
            {
                AROrder = options.LagOrder,
                AutoDetectSeasonality = true,
                LagOrder = options.LagOrder,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod
            },

            TimeSeriesModelType.MA when options is MAModelOptions<T> => options,
            TimeSeriesModelType.MA => new MAModelOptions<T>
            {
                MAOrder = lags,
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod
            },

            TimeSeriesModelType.ExponentialSmoothing when options is ExponentialSmoothingOptions<T> => options,
            TimeSeriesModelType.ExponentialSmoothing => new ExponentialSmoothingOptions<T>
            {
                SeasonalPeriod = options.SeasonalPeriod,
                Seasonality = options.SeasonalPeriod >= 2 ? AiDotNet.Enums.SeasonalComponent.Auto : null,
                TrendComponent = options.IncludeTrend ? AiDotNet.Enums.TrendComponent.Additive : AiDotNet.Enums.TrendComponent.None
            },

            TimeSeriesModelType.SimpleExponentialSmoothing when options is ExponentialSmoothingOptions<T> => options,
            TimeSeriesModelType.SimpleExponentialSmoothing => new ExponentialSmoothingOptions<T>
            {
                TrendComponent = AiDotNet.Enums.TrendComponent.None,
            },

            TimeSeriesModelType.DoubleExponentialSmoothing when options is ExponentialSmoothingOptions<T> => options,
            TimeSeriesModelType.DoubleExponentialSmoothing => new ExponentialSmoothingOptions<T>
            {
                TrendComponent = AiDotNet.Enums.TrendComponent.Additive,
            },

            TimeSeriesModelType.TripleExponentialSmoothing when options is ExponentialSmoothingOptions<T> => options,
            TimeSeriesModelType.TripleExponentialSmoothing => new ExponentialSmoothingOptions<T>
            {
                TrendComponent = AiDotNet.Enums.TrendComponent.Additive,
                Seasonality = AiDotNet.Enums.SeasonalComponent.Auto,
                SeasonalPeriod = options.SeasonalPeriod > 0 ? options.SeasonalPeriod : 12
            },

            TimeSeriesModelType.ARIMAX when options is ARIMAXModelOptions<T> => options,
            TimeSeriesModelType.ARIMAX => new ARIMAXModelOptions<T>
            {
                AROrder = lags,
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
                ExogenousVariables = options.NumFeatures,
            },

            TimeSeriesModelType.DynamicRegressionWithARIMAErrors when options is DynamicRegressionWithARIMAErrorsOptions<T> => options,
            TimeSeriesModelType.DynamicRegressionWithARIMAErrors => new DynamicRegressionWithARIMAErrorsOptions<T>
            {
                AROrder = lags,
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
            },

            TimeSeriesModelType.TransferFunctionModel when options is TransferFunctionOptions<T, Matrix<T>, Vector<T>> => options,
            TimeSeriesModelType.TransferFunctionModel => new TransferFunctionOptions<T, Matrix<T>, Vector<T>>
            {
                AROrder = lags,
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
            },

            TimeSeriesModelType.InterventionAnalysis when options is InterventionAnalysisOptions<T, Matrix<T>, Vector<T>> => options,
            TimeSeriesModelType.InterventionAnalysis => new InterventionAnalysisOptions<T, Matrix<T>, Vector<T>>
            {
                AROrder = lags,
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
            },

            TimeSeriesModelType.VAR when options is VARModelOptions<T> => options,
            TimeSeriesModelType.VAR => new VARModelOptions<T>
            {
                Lag = lags,
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
                OutputDimension = options.NumFeatures,
            },

            TimeSeriesModelType.VARMA when options is VARMAModelOptions<T> => options,
            TimeSeriesModelType.VARMA => new VARMAModelOptions<T>
            {
                Lag = lags,
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
                OutputDimension = options.NumFeatures,
            },

            // The variance moves around the values an ARIMA chosen from the data expects, not around a flat level.
            TimeSeriesModelType.GARCH when options is GARCHModelOptions<T> => options,
            TimeSeriesModelType.GARCH => new GARCHModelOptions<T>
            {
                MeanModel = CreateModel(TimeSeriesModelType.ARIMA, options),
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
            },

            TimeSeriesModelType.NeuralNetworkARIMA when options is NeuralNetworkARIMAOptions<T> => options,
            TimeSeriesModelType.NeuralNetworkARIMA => new NeuralNetworkARIMAOptions<T>
            {
                AROrder = lags,
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
            },

            TimeSeriesModelType.UnobservedComponentsModel when options is UnobservedComponentsOptions<T, TInput, TOutput> => options,
            TimeSeriesModelType.UnobservedComponentsModel => new UnobservedComponentsOptions<T, TInput, TOutput>
            {
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
            },

            TimeSeriesModelType.BayesianStructuralTimeSeriesModel when options is BayesianStructuralTimeSeriesOptions<T> => options,
            TimeSeriesModelType.BayesianStructuralTimeSeriesModel => new BayesianStructuralTimeSeriesOptions<T>
            {
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
            },

            TimeSeriesModelType.TBATS when options is TBATSModelOptions<T> => options,
            TimeSeriesModelType.TBATS => new TBATSModelOptions<T>
            {
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
                SeasonalPeriods = options.SeasonalPeriod >= 2 ? new[] { options.SeasonalPeriod } : Array.Empty<int>(),
            },

            TimeSeriesModelType.STLDecomposition when options is STLDecompositionOptions<T> => options,
            TimeSeriesModelType.STLDecomposition => new STLDecompositionOptions<T>
            {
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
            },

            TimeSeriesModelType.SpectralAnalysis when options is SpectralAnalysisOptions<T> => options,
            TimeSeriesModelType.SpectralAnalysis => new SpectralAnalysisOptions<T>
            {
                LagOrder = lags,
                IncludeTrend = options.IncludeTrend,
                SeasonalPeriod = options.SeasonalPeriod,
            },

            // For all other model types, return as-is (they should provide correct options)
            _ => options
        };
    }

    /// <summary>
    /// Creates a time series model of the specified type with default options.
    /// </summary>
    /// <param name="modelType">The type of time series model to create.</param>
    /// <returns>An implementation of ITimeSeriesModel&lt;T> for the specified model type.</returns>
    /// <exception cref="ArgumentException">Thrown when an unsupported model type is specified.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method creates a time series model with default settings. It's a simpler 
    /// version of the other CreateModel method that doesn't require you to specify custom options.
    /// </para>
    /// <para>
    /// This is useful when you're just getting started and don't yet know which specific settings to use. 
    /// The default options provide a reasonable starting point for most common scenarios.
    /// </para>
    /// <para>
    /// The defaults of ARIMA, SARIMA and exponential smoothing are statsmodels' and very plain: ARIMA(0,0,0) forecasts the
    /// mean of the series, SARIMA is an autoregression of order 1, and exponential smoothing has neither trend nor season.
    /// Pass options with the orders, trend or season your data need.
    /// </para>
    /// <para>
    /// For more control over the model's behavior, use the other CreateModel method that accepts custom options.
    /// </para>
    /// </remarks>
    public static ITimeSeriesModel<T> CreateModel(TimeSeriesModelType modelType)
    {
        TimeSeriesRegressionOptions<T> options = modelType switch
        {
            TimeSeriesModelType.ARIMA => new ARIMAOptions<T>(),
            TimeSeriesModelType.SARIMA => new SARIMAOptions<T>(),
            TimeSeriesModelType.ARMA => new ARMAOptions<T>(),
            TimeSeriesModelType.AutoRegressive => new ARModelOptions<T>(),
            TimeSeriesModelType.MA => new MAModelOptions<T>(),
            TimeSeriesModelType.ExponentialSmoothing => new ExponentialSmoothingOptions<T>(),
            TimeSeriesModelType.SimpleExponentialSmoothing => new ExponentialSmoothingOptions<T>
            {
                TrendComponent = AiDotNet.Enums.TrendComponent.None,
            },
            TimeSeriesModelType.DoubleExponentialSmoothing => new ExponentialSmoothingOptions<T>
            {
                TrendComponent = AiDotNet.Enums.TrendComponent.Additive,
            },
            TimeSeriesModelType.TripleExponentialSmoothing => new ExponentialSmoothingOptions<T>
            {
                TrendComponent = AiDotNet.Enums.TrendComponent.Additive,
                Seasonality = AiDotNet.Enums.SeasonalComponent.Auto,
                SeasonalPeriod = 12  // Default to monthly seasonality
            },
            TimeSeriesModelType.StateSpace => new StateSpaceModelOptions<T>(),
            TimeSeriesModelType.TBATS => new TBATSModelOptions<T>(),
            TimeSeriesModelType.DynamicRegressionWithARIMAErrors => new DynamicRegressionWithARIMAErrorsOptions<T>(),
            TimeSeriesModelType.ARIMAX => new ARIMAXModelOptions<T>(),
            TimeSeriesModelType.GARCH => new GARCHModelOptions<T>(),
            TimeSeriesModelType.VAR => new VARModelOptions<T>(),
            TimeSeriesModelType.VARMA => new VARMAModelOptions<T>(),
            TimeSeriesModelType.ProphetModel => new ProphetOptions<T, TInput, TOutput>(),
            TimeSeriesModelType.NeuralNetworkARIMA => new NeuralNetworkARIMAOptions<T>(),
            TimeSeriesModelType.BayesianStructuralTimeSeriesModel => new BayesianStructuralTimeSeriesOptions<T>(),
            TimeSeriesModelType.SpectralAnalysis => new SpectralAnalysisOptions<T>(),
            TimeSeriesModelType.STLDecomposition => new STLDecompositionOptions<T>(),
            TimeSeriesModelType.InterventionAnalysis => new InterventionAnalysisOptions<T, TInput, TOutput>(),
            TimeSeriesModelType.TransferFunctionModel => new TransferFunctionOptions<T, TInput, TOutput>(),
            TimeSeriesModelType.UnobservedComponentsModel => new UnobservedComponentsOptions<T, TInput, TOutput>(),
            TimeSeriesModelType.Custom => throw new ArgumentException("Custom models require custom options to be provided explicitly"),
            _ => throw new ArgumentException($"Unsupported model type: {modelType}")
        };

        return CreateModel(modelType, options);
    }
}
