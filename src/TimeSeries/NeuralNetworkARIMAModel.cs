global using AiDotNet.ActivationFunctions;
global using AiDotNet.NeuralNetworks;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Represents a Neural Network ARIMA (Autoregressive Integrated Moving Average) model for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// This class combines traditional ARIMA modeling with neural networks to create a hybrid model for time series forecasting.
/// It incorporates both linear (ARIMA) and non-linear (neural network) components to capture complex patterns in the data.
/// </para>
/// <para><b>For Beginners:</b> This model is like a super-powered crystal ball for predicting future values in a sequence of data.
/// 
/// Imagine you're trying to predict tomorrow's temperature:
/// - The ARIMA part looks at recent temperatures and how they've been changing.
/// - The Neural Network part can spot complex patterns, like how weekends or holidays might affect temperature.
/// 
/// By combining these two approaches, this model can make more accurate predictions than either method alone.
/// It's especially useful for data that changes over time, like stock prices, weather patterns, or sales figures.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a hybrid Neural Network + ARIMA model for complex time series
/// var options = new NeuralNetworkARIMAOptions&lt;double&gt;();
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new NeuralNetworkARIMAModel&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// Vector&lt;double&gt; forecast = result.Predict(inputMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time series forecasting using a hybrid ARIMA and neural network model", "https://doi.org/10.1016/S0925-2312(01)00702-0", Year = 2003, Authors = "G. Peter Zhang")]
public partial class NeuralNetworkARIMAModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Configuration options for the Neural Network ARIMA model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Stores all configuration parameters for the model, including the AR order, MA order, 
    /// differencing order, and neural network specifications.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the blueprint or recipe for your model.
    /// 
    /// It contains all the settings that define how your model works:
    /// - How many past values to consider (AR order)
    /// - How many past errors to consider (MA order)
    /// - How to prepare the data (differencing)
    /// - How to configure the neural network
    /// 
    /// Think of it as the instruction manual that tells the model how it should be built and operate.
    /// </para>
    /// </remarks>
    private readonly NeuralNetworkARIMAOptions<T> _nnarimaOptions;

    /// <summary>
    /// Coefficients for the Autoregressive (AR) component of the model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These parameters determine how much influence each past value has on the prediction.
    /// They are optimized during the training process to minimize prediction errors.
    /// </para>
    /// <para><b>For Beginners:</b> These are weights that determine how much each past value matters.
    /// 
    /// Imagine you're predicting tomorrow's temperature:
    /// - If yesterday's temperature is very important, its AR parameter will be high
    /// - If temperatures from a week ago don't matter much, their AR parameters will be low
    /// 
    /// These values are learned from the data during training, so the model figures out 
    /// which past values are most important for making accurate predictions.
    /// </para>
    /// </remarks>
    // Registered with the parameter vector: the network is a registered component, so SetParameters goes through
    // the registry, and unmarked coefficients were neither returned by GetParameters nor restored by SetParameters.
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _arParameters;

    /// <summary>
    /// Coefficients for the Moving Average (MA) component of the model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These parameters determine how much influence each past prediction error has on the current prediction.
    /// They help the model correct for systematic errors in its forecasts.
    /// </para>
    /// <para><b>For Beginners:</b> These are weights that determine how much each past mistake matters.
    /// 
    /// If your model has been consistently underestimating temperatures:
    /// - The MA parameters help recognize this pattern
    /// - They make adjustments to correct for these systematic errors
    /// 
    /// For example, if the model has been off by +2 degrees for the past three days,
    /// the MA component might suggest adding some correction to today's prediction.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _maParameters;

    /// <summary>
    /// The prediction errors (residuals) for each training example.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These are the differences between the actual values and the model's predictions during training.
    /// They are used in the MA component of the model and help assess prediction quality.
    /// </para>
    /// <para><b>For Beginners:</b> These are your model's mistakes during training.
    /// 
    /// For each data point in your training set:
    /// - The residual is how far off your prediction was
    /// - Positive values mean you predicted too low
    /// - Negative values mean you predicted too high
    /// 
    /// These errors are important because:
    /// 1. They help measure how good your model is
    /// 2. The Moving Average part uses them to improve future predictions
    /// 
    /// It's like keeping a record of how much you overshot or undershot the target
    /// so you can adjust your aim next time.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _residuals;

    /// <summary>
    /// The predicted values for the training data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These are the values predicted by the model for each input in the training dataset.
    /// They are compared to the actual values to calculate residuals and evaluate model performance.
    /// </para>
    /// <para><b>For Beginners:</b> These are the predictions your model made during training.
    /// 
    /// After training, this contains what your model would have predicted for each point in your training data.
    /// By comparing these to the actual values:
    /// - You can see how well your model learned from the data
    /// - You can calculate how big the errors were
    /// - You can identify where your model struggles most
    /// 
    /// It's like looking back at your practice test results to see which questions you got right and wrong.
    /// </para>
    /// </remarks>
    [Scratch]
    private Vector<T> _fitted;

    /// <summary>
    /// The target values used during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These are the actual values that the model is trained to predict.
    /// They are compared to the model's predictions to calculate errors and update parameters.
    /// </para>
    /// <para><b>For Beginners:</b> These are the correct answers that your model is trying to learn.
    /// 
    /// If you're predicting daily temperatures:
    /// - This would contain the actual recorded temperatures
    /// - Your model tries to predict these values
    /// - The difference between predictions and these values shows how well your model is doing
    /// 
    /// Think of it as the answer key for a test that your model is taking.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _y;

    /// <summary>
    /// The neural network component of the model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the non-linear component of the Neural Network ARIMA model.
    /// It captures complex patterns in the data that the linear ARIMA components cannot model.
    /// </para>
    /// <para><b>For Beginners:</b> This is the "brain" of your model that finds complex patterns.
    /// 
    /// While the ARIMA parts (AR and MA) are good at finding simple trends and patterns:
    /// - The neural network can detect complex relationships
    /// - It can learn patterns that don't follow simple rules
    /// - It can combine multiple factors in sophisticated ways
    /// 
    /// For example, if temperature depends on a complex interaction between humidity, wind speed,
    /// and the day of the week, the neural network can capture these relationships.
    /// 
    /// Think of it as having a creative expert working alongside a methodical analyst - together
    /// they can solve problems neither could handle alone.
    /// </para>
    /// </remarks>
    private readonly INeuralNetwork<T> _neuralNetwork;

    /// <summary>
    /// Initializes a new instance of the <see cref="NeuralNetworkARIMAModel{T}"/> class.
    /// </summary>
    /// <param name="options">The options for configuring the Neural Network ARIMA model. If null, default options are used.</param>
    /// <remarks>
    /// <para>
    /// This constructor sets up the Neural Network ARIMA model with the specified options or default values.
    /// It initializes the optimizer, neural network, and other necessary components for the model.
    /// </para>
    /// <para><b>For Beginners:</b> This is like setting up your prediction tool before you start using it.
    /// 
    /// You can customize how the model works by providing options, or let it use default settings:
    /// - It prepares the mathematical tools (optimizer) that help the model learn from data.
    /// - It sets up the neural network, which is like the "brain" of the model.
    /// - It initializes empty containers to store important information as the model learns.
    /// 
    /// Think of it as assembling and configuring your crystal ball before you start making predictions.
    /// </para>
    /// </remarks>
    public NeuralNetworkARIMAModel(NeuralNetworkARIMAOptions<T>? options = null) : base(options ??= new())
    {
        _nnarimaOptions = options;
        // At their fitted sizes from the start: a copy of a trained model has its coefficients written into these.
        _arParameters = new Vector<T>(Math.Max(0, _nnarimaOptions.AROrder));
        _maParameters = new Vector<T>(Math.Max(0, _nnarimaOptions.MAOrder));
        _residuals = Vector<T>.Empty();
        _fitted = Vector<T>.Empty();
        _y = Vector<T>.Empty();
        _neuralNetwork = _nnarimaOptions.NeuralNetwork ?? CreateDefaultNeuralNetwork();
    }

    /// <summary>
    /// Creates a default neural network architecture for the model.
    /// </summary>
    /// <returns>A neural network with a default architecture.</returns>
    /// <remarks>
    /// <para>
    /// This method sets up a simple neural network with one hidden layer when no custom network is provided.
    /// The network is configured for regression tasks and uses ReLU activation in the hidden layer and linear activation in the output layer.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a basic "brain" for your model if you haven't provided a custom one.
    /// 
    /// The neural network it creates:
    /// - Has an input layer that receives data
    /// - Has a hidden layer that processes the data (using ReLU, which helps capture non-linear patterns)
    /// - Has an output layer that produces the final prediction
    /// 
    /// It's like setting up a simple assembly line in a factory:
    /// 1. Raw materials come in (input layer)
    /// 2. Workers process the materials (hidden layer)
    /// 3. Final product comes out (output layer)
    /// 
    /// This basic setup can handle many prediction tasks, but you can provide a more complex network if needed.
    /// </para>
    /// </remarks>
    private NeuralNetwork<T> CreateDefaultNeuralNetwork()
    {
        // Define input and output dimensions
        int inputSize = Math.Max(1, _nnarimaOptions.LaggedPredictions + _nnarimaOptions.ExogenousVariables + 1);
        int hiddenSize = 10;
        int outputSize = 1;

        // Create layers directly
        var inputLayer = new InputLayer<T>(inputSize);

        IActivationFunction<T> reluActivation = new ReLUActivation<T>();
        IActivationFunction<T> linearActivation = new IdentityActivation<T>();

        var hiddenLayer = new DenseLayer<T>(hiddenSize, activationFunction: reluActivation);
        var outputLayer = new DenseLayer<T>(outputSize, activationFunction: linearActivation);

        var defaultArchitecture = new NeuralNetworkArchitecture<T>(
            InputType.OneDimensional,           // Input type
            NeuralNetworkTaskType.Regression,   // Task type
            NetworkComplexity.Simple,           // Network complexity,
            inputSize: inputSize,
            outputSize: outputSize,
            layers: new List<ILayer<T>>         // Default layers
            {
                inputLayer,
                hiddenLayer,
                outputLayer
            }
        );

        return new NeuralNetwork<T>(architecture: defaultArchitecture);
    }

    private void SyncModelParametersFromState()
    {
        // The parameter vector is laid out by the generated registry (the network's layers, the buffers, then the
        // AR and MA coefficients), so the current state is gathered in that order. Concatenating AR, MA and the
        // network by hand wrote the coefficients over the network's first weights.
        base.ApplyParameters(GetParameters());
    }

    /// <summary>
    /// Predicts values for the given input data.
    /// </summary>
    /// <param name="input">The input matrix containing features or past values.</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method generates predictions for each row in the input matrix.
    /// It uses both the ARIMA components and the neural network to make predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This is where your model makes its predictions.
    /// 
    /// For each set of input data:
    /// 1. The model looks at the input (like today's weather for predicting tomorrow's)
    /// 2. It uses its learned patterns (from ARIMA and the neural network) to make a guess
    /// 3. It adds this guess to a list of predictions
    /// 
    /// At the end, you get a list of predictions, one for each input set you provided.
    /// It's like a weather forecaster making predictions for each day of the coming week.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (!IsTrained || _y.Length == 0)
        {
            throw new InvalidOperationException("The model must be trained before making predictions.");
        }

        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        // Each row asks about a time: its own time index when training was given one, otherwise its row number.
        // A time inside training gets the one-step prediction from the observations before it (this returned
        // the training values themselves); a time past the end gets the forecast that many steps ahead. The
        // exogenous variables of a time are the ones its row carries.
        int[] positions = TimePositions(input);
        double[][] given = StandardizedExogenous(input);
        var byPosition = new Dictionary<int, int>();
        for (int i = 0; i < positions.Length; i++) byPosition[positions[i]] = i;
        double[] ExogenousAt(int position)
        {
            var values = new double[given.Length];
            if (byPosition.TryGetValue(position, out int row))
            {
                for (int c = 0; c < values.Length; c++) values[c] = given[c][row];
            }

            return values;
        }

        return ArimaEstimation.ToVector<T>(Evaluate(ArimaEstimation.ToDoubles(_y), ExogenousAt, positions));
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>, a series taken to
    /// start where the training series started.
    /// </summary>
    /// <param name="history">The series to continue.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <exception cref="InvalidOperationException">
    /// The model uses exogenous variables, and a history of the series does not carry their future values; use
    /// <see cref="Predict"/> with one row per future time.
    /// </exception>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history is null)
        {
            throw new ArgumentNullException(nameof(history), "History cannot be null.");
        }

        if (steps <= 0)
        {
            throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        }

        int exogenous = Math.Max(0, _nnarimaOptions.ExogenousVariables);
        if (exogenous > 0)
        {
            throw new InvalidOperationException(
                "The model uses exogenous variables, and a history of the series does not carry their future values. " +
                "Call Predict with one row per future time holding the variables at that time.");
        }

        int horizon = ArimaEstimation.EnsureHorizon(steps);
        var positions = new int[horizon];
        for (int h = 0; h < horizon; h++) positions[h] = history.Length + h;
        return ArimaEstimation.ToVector<T>(Evaluate(ArimaEstimation.ToDoubles(history), _ => Array.Empty<double>(), positions));
    }

    // ----- Zhang's hybrid: a linear ARIMA part, and a network on what it leaves -----

    // The ARIMA part's constant, the scale of its one-step residuals (the network works in units of it), the
    // mean and scale of its predictions and of each exogenous variable (the network's other inputs), whether the
    // series was fitted around the shared baseline (no differencing) and whether the network's correction is used.
    private double _constant;
    private double _residualScale;
    private double _linearMean;
    private double _linearScale = 1.0;
    private double[] _exogenousMeans = Array.Empty<double>();
    private double[] _exogenousScales = Array.Empty<double>();
    // Negative for a file that does not hold it: its differencing is the option's.
    private int _fittedDifferencingOrder;
    private bool _aroundBaseline;
    private bool _useNetwork;

    private double[] Polynomial() =>
        ArimaEstimation.DifferencingPolynomial(FittedDifferencing, 0, 0);

    private int FittedDifferencing =>
        _fittedDifferencingOrder >= 0 ? _fittedDifferencingOrder : Math.Max(0, _nnarimaOptions.DifferencingOrder);

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("NeuralNetworkARIMAModel._fittedDifferencingOrder", () => _fittedDifferencingOrder = -1);
    }

    // The fitted ARIMA part in the form the shared recursion takes it.
    private ArmaFit CurrentFit() => new ArmaFit
    {
        ArLags = Enumerable.Range(1, _arParameters.Length).ToArray(),
        Ar = ArimaEstimation.ToDoubles(_arParameters),
        MaLags = Enumerable.Range(1, _maParameters.Length).ToArray(),
        Ma = ArimaEstimation.ToDoubles(_maParameters),
        Constant = _constant,
    };

    // A fit that drops a lag it could not use returns fewer coefficients than the order; the rest are zero.
    private static double[] PadTo(double[] values, int length)
    {
        if (values.Length == length)
        {
            return values;
        }

        var padded = new double[length];
        Array.Copy(values, padded, Math.Min(values.Length, length));
        return padded;
    }

    private static (double Mean, double Scale) MeanAndScale(double[] values, int from)
    {
        int count = values.Length - from;
        if (count <= 0)
        {
            return (0.0, 1.0);
        }

        double mean = 0.0;
        for (int t = from; t < values.Length; t++) mean += values[t] / count;
        double spread = 0.0;
        for (int t = from; t < values.Length; t++) spread += (values[t] - mean) * (values[t] - mean) / count;
        double scale = Math.Sqrt(spread);
        return (mean, scale > 0.0 && !double.IsNaN(scale) ? scale : 1.0);
    }

    // The exogenous variables of each row, one array per variable: the last ExogenousVariables columns.
    private double[][] ExogenousColumns(Matrix<T> x)
    {
        int count = Math.Max(0, _nnarimaOptions.ExogenousVariables);
        if (count > x.Columns)
        {
            throw new ArgumentException(
                $"ExogenousVariables is {count}, but the input has {x.Columns} column(s). The exogenous variables are the last {count} columns.",
                nameof(x));
        }

        var columns = new double[count][];
        for (int c = 0; c < count; c++) columns[c] = ArimaEstimation.ToDoubles(x.GetColumn(x.Columns - count + c));
        return columns;
    }

    private double[][] StandardizedExogenous(Matrix<T> x)
    {
        double[][] columns = ExogenousColumns(x);
        for (int c = 0; c < columns.Length && c < _exogenousMeans.Length; c++)
        {
            for (int t = 0; t < columns[c].Length; t++) columns[c][t] = (columns[c][t] - _exogenousMeans[c]) / _exogenousScales[c];
        }

        return columns;
    }

    // What the network sees for one time: the residuals of the steps before it in units of their scale (newest
    // first, zero before the series starts), the exogenous variables, and the linear part's own prediction.
    private double[] Features(double[] residuals, int time, double linear, double[] exogenous)
    {
        int lags = Math.Max(0, _nnarimaOptions.LaggedPredictions);
        int width = Math.Max(0, _nnarimaOptions.ExogenousVariables);
        var features = new double[lags + width + 1];
        for (int k = 1; k <= lags; k++)
        {
            features[k - 1] = time - k >= 0 && time - k < residuals.Length ? residuals[time - k] / _residualScale : 0.0;
        }

        for (int c = 0; c < width && c < exogenous.Length; c++) features[lags + c] = exogenous[c];
        features[lags + width] = (linear - _linearMean) / _linearScale;
        return features;
    }

    private static Tensor<T> ToTensor(List<double[]> rows, int width)
    {
        var flat = new double[rows.Count * width];
        for (int i = 0; i < rows.Count; i++) Array.Copy(rows[i], 0, flat, i * width, width);
        return new Tensor<T>(new[] { rows.Count, width }, ArimaEstimation.ToVector<T>(flat));
    }

    // Rows per optimizer step, the usual minibatch size.
    private const int NetworkBatchSize = 32;

    // Passes over the rows in shuffled minibatches. A pass was a single full-batch step, so the default few hundred
    // passes barely moved the weights from their random start, and whether the network learnt anything (and passed the
    // held-out check) was decided by that start. The last minibatch of a pass holds what is left, so every pass covers
    // every row.
    private void TrainNetwork(List<double[]> rows, List<double[]> targets, int width, int epochs, Random shuffle)
    {
        int batchSize = Math.Min(NetworkBatchSize, rows.Count);
        int[] order = Enumerable.Range(0, rows.Count).ToArray();
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            for (int i = order.Length - 1; i > 0; i--)
            {
                int j = shuffle.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }

            for (int start = 0; start < order.Length; start += batchSize)
            {
                int end = Math.Min(start + batchSize, order.Length);
                var batchRows = new List<double[]>(batchSize);
                var batchTargets = new List<double[]>(batchSize);
                for (int i = start; i < end; i++)
                {
                    batchRows.Add(rows[order[i]]);
                    batchTargets.Add(targets[order[i]]);
                }

                _neuralNetwork.Train(ToTensor(batchRows, width), ToTensor(batchTargets, 1));
            }
        }
    }

    // The network's output for each row of features, in units of the residual scale.
    private double[] NetworkOutputs(List<double[]> rows)
    {
        if (rows.Count == 0)
        {
            return Array.Empty<double>();
        }

        return ArimaEstimation.ToDoubles(_neuralNetwork.Predict(ToTensor(rows, rows[0].Length)).ToVector());
    }

    // The model's value at each position of a series that starts where training started (less the baseline when
    // the model was fitted around one): the linear part's one-step prediction or forecast, plus the network's
    // prediction of the residual, which past the end is fed its own earlier predictions.
    private double[] Evaluate(double[] observed, Func<int, double[]> exogenousAt, int[] positions)
    {
        double[] series = _aroundBaseline ? WithoutBaseline(observed) : observed;
        int n = series.Length;
        ArmaFit fit = CurrentFit();
        double[] polynomial = Polynomial();
        double[] linear = ArimaEstimation.FittedSeries(fit, polynomial, series);
        int first = ArimaEstimation.FirstModelledIndex(fit, polynomial);
        int furthest = positions.Length == 0 ? -1 : positions.Max();
        int beyond = Math.Max(furthest - n + 1, 0);
        double[] forecast = beyond > 0
            ? ArimaEstimation.ForecastSeries(fit, polynomial, series, ArimaEstimation.EnsureHorizon(beyond))
            : Array.Empty<double>();

        var residuals = new double[n + beyond];
        for (int t = first; t < n; t++) residuals[t] = series[t] - linear[t];

        var corrections = new double[n + beyond];
        if (_useNetwork)
        {
            var inside = new List<int>();
            var rows = new List<double[]>();
            foreach (int position in positions.Distinct())
            {
                if (position >= first && position < n)
                {
                    inside.Add(position);
                    rows.Add(Features(residuals, position, linear[position], exogenousAt(position)));
                }
            }

            double[] outputs = NetworkOutputs(rows);
            for (int i = 0; i < inside.Count; i++) corrections[inside[i]] = outputs[i] * _residualScale;

            for (int h = 0; h < beyond; h++)
            {
                var row = new List<double[]> { Features(residuals, n + h, forecast[h], exogenousAt(n + h)) };
                residuals[n + h] = NetworkOutputs(row)[0] * _residualScale;
                corrections[n + h] = residuals[n + h];
            }
        }

        var values = new double[positions.Length];
        for (int i = 0; i < values.Length; i++)
        {
            int position = positions[i];
            double value = (position < n ? linear[position] : forecast[position - n]) + corrections[position];
            values[i] = _aroundBaseline ? value + DeterministicBaselineAt(position) : value;
        }

        return values;
    }

    /// <summary>
    /// Evaluates the model's performance using various metrics.
    /// </summary>
    /// <param name="xTest">The input matrix for testing.</param>
    /// <param name="yTest">The actual output vector for testing.</param>
    /// <returns>A dictionary containing various performance metrics.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates several common metrics to assess the model's prediction accuracy:
    /// - Mean Absolute Error (MAE)
    /// - Mean Squared Error (MSE)
    /// - Root Mean Squared Error (RMSE)
    /// - R-squared (R2)
    /// These metrics provide different perspectives on how well the model's predictions match the actual values.
    /// </para>
    /// <para><b>For Beginners:</b> This method is like giving your model a report card.
    /// 
    /// It calculates different ways to measure how accurate your predictions are:
    /// - MAE: On average, how far off are your predictions? (Like missing the bullseye by 2 inches on average)
    /// - MSE: Similar to MAE, but punishes big mistakes more (Like squaring the distance from the bullseye)
    /// - RMSE: The square root of MSE, making it easier to interpret (Back to inches from the bullseye)
    /// - R2: How much of the data's variation does your model explain? (Perfect is 1, terrible is 0)
    /// 
    /// These numbers help you understand if your model is doing a good job and compare it to other models.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        Dictionary<string, T> metrics = new Dictionary<string, T>();

        // Mean Absolute Error (MAE)
        metrics["MAE"] = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions);

        // Mean Squared Error (MSE)
        metrics["MSE"] = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions);

        // Root Mean Squared Error (RMSE)
        metrics["RMSE"] = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, predictions);

        // R-squared (R2)
        metrics["R2"] = StatisticsHelper<T>.CalculateR2(yTest, predictions);

        return metrics;
    }

    /// <summary>
    /// Serializes the core components of the model to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write the serialized data to.</param>
    /// <remarks>
    /// <para>
    /// This method saves the essential parts of the model:
    /// - AR and MA parameters
    /// - Neural network parameters
    /// - Model configuration options
    /// This allows the model to be saved and later reconstructed exactly as it was.
    /// </para>
    /// <para><b>For Beginners:</b> This method is like packing up your model for storage or travel.
    /// 
    /// Imagine you've built a complex LEGO structure and want to store it:
    /// 1. You write down the exact pieces you used (AR and MA parameters)
    /// 2. You save a picture of how it's put together (neural network parameters)
    /// 3. You note any special instructions for rebuilding it (configuration options)
    /// 
    /// This way, you or someone else can rebuild the exact same model later, even on a different computer.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes the core components of the model from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read the serialized data from.</param>
    /// <remarks>
    /// <para>
    /// This method reconstructs the model from saved data:
    /// - Reads AR and MA parameters
    /// - Reconstructs the neural network
    /// - Restores model configuration options
    /// After this process, the model is ready to make predictions, just as it was before serialization.
    /// </para>
    /// <para><b>For Beginners:</b> This method is like unpacking and rebuilding your model from storage.
    /// 
    /// Continuing the LEGO analogy:
    /// 1. You read the list of pieces you used (AR and MA parameters)
    /// 2. You look at the saved picture to rebuild the structure (neural network parameters)
    /// 3. You follow the special instructions to set it up correctly (configuration options)
    /// 
    /// After this process, your model is back to its original state, ready to make predictions again.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Core implementation of the training process for the Neural Network ARIMA model.
    /// </summary>
    /// <param name="x">The input matrix containing features or past values.</param>
    /// <param name="y">The target vector containing the values to be predicted.</param>
    /// <remarks>
    /// <para>
    /// This is the internal implementation of the model training process, handling the details of
    /// parameter initialization, optimization, and residual computation.
    /// </para>
    /// <para><b>For Beginners:</b> This is the engine room of the training process.
    /// 
    /// While the public Train method handles validation and setup, this method does the actual work:
    /// 1. It saves the target values for later use
    /// 2. It sets up the initial parameters
    /// 3. It runs the optimization process to find the best parameters
    /// 4. It computes how much error the model still has after training
    /// 
    /// It's like the detailed instruction manual for building a complex model, while the public Train
    /// method is the simplified overview.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Input matrix rows must match output vector length.");
        }

        int p = Math.Max(0, _nnarimaOptions.AROrder);
        int q = Math.Max(0, _nnarimaOptions.MAOrder);
        int d = Math.Max(0, _nnarimaOptions.DifferencingOrder);
        _fittedDifferencingOrder = d;
        _y = y.Clone();
        double[] observed = ArimaEstimation.ToDoubles(y);
        int n = observed.Length;

        // Zhang's hybrid: the linear ARIMA part is fitted first, and the network learns what it leaves. (The
        // coefficients were random numbers, the network was never trained, and predict returned the training
        // values themselves.) Without differencing the series is fitted around the shared baseline, which
        // carries a level, a trend and a season; with it the differences carry a drift.
        // Zhang (2003), section 2.1, fits it by a nonlinear optimisation of the overall error; this is exact maximum
        // likelihood, as in statsmodels' ARIMA(order=(p, d, q)). (The Hannan-Rissanen regression used before is only
        // a first estimate, and a coefficient close to 1 was shrunk.)
        _aroundBaseline = d == 0;
        double[] polynomial = Polynomial();
        double[] series, arPart, maPart;
        _constant = 0.0;
        if (_aroundBaseline)
        {
            (series, arPart, maPart) = FitBaselineWithArmaErrors(observed, p, q, null, ArmaFitMaxIterations, ArmaFitTolerance);
        }
        else
        {
            series = observed;
            double[] differenced = ArimaEstimation.ApplyDifferencing(series, polynomial);
            var level = new[] { Enumerable.Repeat(1.0, differenced.Length).ToArray() };
            var exact = ArimaMaximumLikelihood.FitRegression(
                differenced, level, p, q, ArmaFitMaxIterations, ArmaFitTolerance, TrainingCancellationToken);
            if (exact is not null)
            {
                (arPart, maPart) = (exact.Ar, exact.Ma);
                _constant = exact.Beta[0] * (1.0 - arPart.Sum());
            }
            else
            {
                // Too few values, or a perfect fit: the likelihood has no maximum to find.
                ArmaFit conditional = ArimaEstimation.FitArma(
                    differenced, Enumerable.Range(1, p).ToArray(), Enumerable.Range(1, q).ToArray(), constant: true);
                (arPart, maPart, _constant) = (conditional.Ar, conditional.Ma, conditional.Constant);
            }
        }

        _arParameters = ArimaEstimation.ToVector<T>(PadTo(arPart, p));
        _maParameters = ArimaEstimation.ToVector<T>(PadTo(maPart, q));

        ArmaFit fit = CurrentFit();
        double[] linear = ArimaEstimation.FittedSeries(fit, polynomial, series);
        int first = Math.Min(ArimaEstimation.FirstModelledIndex(fit, polynomial), n);
        var residuals = new double[n];
        double squares = 0.0;
        for (int t = first; t < n; t++)
        {
            residuals[t] = series[t] - linear[t];
            squares += residuals[t] * residuals[t];
        }

        int count = n - first;
        _residualScale = count > 0 ? Math.Sqrt(squares / count) : 0.0;
        (_linearMean, _linearScale) = MeanAndScale(linear, first);
        double[][] exogenous = ExogenousColumns(x);
        _exogenousMeans = new double[exogenous.Length];
        _exogenousScales = new double[exogenous.Length];
        for (int c = 0; c < exogenous.Length; c++)
        {
            (_exogenousMeans[c], _exogenousScales[c]) = MeanAndScale(exogenous[c], 0);
            for (int t = 0; t < n; t++) exogenous[c][t] = (exogenous[c][t] - _exogenousMeans[c]) / _exogenousScales[c];
        }

        // The network is trained on the earlier four fifths of the residuals and kept only when it predicts the
        // rest better than no correction does: residuals with nothing left to learn are noise, and a network
        // fitted to noise makes the forecast worse.
        _useNetwork = false;
        int epochs = Math.Max(0, _nnarimaOptions.TrainingEpochs);
        double seriesScale = MeanAndScale(series, 0).Scale;
        if (count >= 10 && epochs > 0 && _residualScale > 1e-9 * seriesScale && !double.IsNaN(_residualScale))
        {
            var rows = new List<double[]>(count);
            var targets = new List<double[]>(count);
            for (int t = first; t < n; t++)
            {
                var at = new double[exogenous.Length];
                for (int c = 0; c < at.Length; c++) at[c] = exogenous[c][t];
                rows.Add(Features(residuals, t, linear[t], at));
                targets.Add(new[] { residuals[t] / _residualScale });
            }

            int fitted = Math.Max(1, count * 4 / 5);
            int width = rows[0].Length;
            var shuffle = RandomHelper.CreateSeededRandom(SeedOr(42));
            TrainNetwork(rows.GetRange(0, fitted), targets.GetRange(0, fitted), width, epochs, shuffle);

            double[] held = NetworkOutputs(rows.GetRange(fitted, count - fitted));
            double withNetwork = 0.0, without = 0.0;
            for (int i = 0; i < held.Length; i++)
            {
                double target = targets[fitted + i][0];
                withNetwork += (target - held[i]) * (target - held[i]);
                without += target * target;
            }

            if (held.Length > 0 && withNetwork < without)
            {
                _useNetwork = true;
                TrainNetwork(rows, targets, width, epochs, shuffle);
            }
        }

        double[] ExogenousAt(int time)
        {
            var at = new double[exogenous.Length];
            for (int c = 0; c < at.Length && time < n; c++) at[c] = exogenous[c][time];
            return at;
        }

        _fitted = ArimaEstimation.ToVector<T>(Evaluate(observed, ExogenousAt, Enumerable.Range(0, n).ToArray()));
        _residuals = (Vector<T>)Engine.Subtract(y, _fitted);

        // The parameters are the AR and MA coefficients and then the network's: a copy made from them has to
        // carry the trained network (they stopped at the MA coefficients, so a copy kept its own fresh network).
        SyncModelParametersFromState();
    }

    /// <inheritdoc />
    protected override void ApplyParameters(Vector<T> parameters)
    {
        if (parameters == null)
        {
            throw new ArgumentNullException(nameof(parameters), "Parameters vector cannot be null.");
        }

        int p = _nnarimaOptions.AROrder;
        int q = _nnarimaOptions.MAOrder;
        int nnParamCount = checked((int)_neuralNetwork.ParameterCount);
        int expectedLength = p + q + nnParamCount;

        // A vector in the registry's layout (what GetParameters returns) is scattered by the registry itself.
        if (parameters.Length != expectedLength)
        {
            base.ApplyParameters(parameters);
            return;
        }

        if (_arParameters.Length != p)
        {
            _arParameters = new Vector<T>(p);
        }

        if (_maParameters.Length != q)
        {
            _maParameters = new Vector<T>(q);
        }

        int paramIndex = 0;

        parameters.GetSubVector(paramIndex, p).CopyTo(_arParameters.AsWritableSpan());
        paramIndex += p;

        parameters.GetSubVector(paramIndex, q).CopyTo(_maParameters.AsWritableSpan());
        paramIndex += q;

        _neuralNetwork.UpdateParameters(parameters.Slice(paramIndex, nnParamCount));

        base.ApplyParameters(parameters);
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes one feature row),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    // SetParameters restated a fold the base now derives from generated component registration.
    // Removed under AIDN082.
    /// <summary>
    /// Predicts a single value for the given input vector.
    /// </summary>
    /// <param name="input">One row of the feature matrix <c>Predict</c> takes, with as many values as the training feature matrix had columns (for a model trained on a time index, the one time to predict). It is not a history of values: use <c>Forecast(history, steps)</c> for the values after a history.</param>
    /// <returns>A single predicted value.</returns>
    /// <remarks>
    /// <para>
    /// This method generates a single prediction based on the input vector.
    /// It uses both the ARIMA components and the neural network to make the prediction.
    /// </para>
    /// <para><b>For Beginners:</b> This is a simplified way to get just one prediction.
    /// 
    /// Instead of providing a whole table of inputs and getting many predictions back,
    /// you provide just one row of inputs and get back a single prediction.
    /// 
    /// It's like asking the weather forecaster for just tomorrow's forecast
    /// instead of the whole week's weather outlook.
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        ValidateFeatureRow(input);
        // Create a temporary matrix with a single row
        Matrix<T> singleRowMatrix = Matrix<T>.CreateFromVector(input);

        // Use the existing Predict method and return the first (and only) prediction
        Vector<T> prediction = Predict(singleRowMatrix);
        return prediction[0];
    }

    /// <summary>
    /// Gets metadata about the model, including type, parameters, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method provides information about the model's configuration and state.
    /// It includes details such as the model type, parameters, and training status.
    /// </para>
    /// <para><b>For Beginners:</b> This provides a summary or "fact sheet" about your model.
    /// 
    /// It tells you important information about your model, such as:
    /// - What type of model it is
    /// - What parameters it's using
    /// - Whether it's been trained yet
    /// - How it's configured
    /// 
    /// It's like getting a specification sheet for a car, telling you its make, model,
    /// engine size, and features.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metaData = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "AR Order", _nnarimaOptions.AROrder },
                { "MA Order", _nnarimaOptions.MAOrder },
                { "Differencing", IsTrained ? FittedDifferencing : _nnarimaOptions.DifferencingOrder },
                { "Lagged Predictions", _nnarimaOptions.LaggedPredictions },
                { "Exogenous Variables", _nnarimaOptions.ExogenousVariables },
                { "AR Parameters", _arParameters },
                { "MA Parameters", _maParameters }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metaData;
    }

    /// <summary>
    /// Creates a new instance of the Neural Network ARIMA model with the same configuration.
    /// </summary>
    /// <returns>A new instance of the Neural Network ARIMA model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a clone of the model with the same configuration but without any trained parameters.
    /// It's useful for creating multiple models with the same structure for ensembling or cross-validation.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a fresh copy of your model.
    /// 
    /// Think of it like making a photocopy of a blank form:
    /// - It has the same structure and fields as your original
    /// - But it doesn't have any of the information filled in
    /// 
    /// This is useful when you want to train several similar models with different data,
    /// or when you want to start over without changing your model's basic setup.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create a copy of the options
        var optionsCopy = new NeuralNetworkARIMAOptions<T>
        {
            AROrder = _nnarimaOptions.AROrder,
            MAOrder = _nnarimaOptions.MAOrder,
            DifferencingOrder = _nnarimaOptions.DifferencingOrder,
            LaggedPredictions = _nnarimaOptions.LaggedPredictions,
            ExogenousVariables = _nnarimaOptions.ExogenousVariables,
            TrainingEpochs = _nnarimaOptions.TrainingEpochs,
            Trend = _nnarimaOptions.Trend,
            SeasonalPeriod = _nnarimaOptions.SeasonalPeriod,
            // Clone the neural network if possible, otherwise use null to let constructor create a default
            NeuralNetwork = _nnarimaOptions.NeuralNetwork?.Clone() as INeuralNetwork<T>
        };

        // Return a new instance with the copied options
        return new NeuralNetworkARIMAModel<T>(optionsCopy);
    }

}
