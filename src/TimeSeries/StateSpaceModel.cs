using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements a State Space Model for time series analysis and forecasting.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// State Space Models represent time series data as a system with hidden states that evolve over time
/// according to probabilistic rules. They are powerful tools for modeling complex dynamic systems
/// and can handle missing data, multiple variables, and non-stationary patterns.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// A State Space Model is like tracking the position of a moving object when you can only see its shadow.
/// The actual position (state) is hidden, but you can observe its effects (the shadow).
/// 
/// For example, if you're tracking the economy, you might not directly observe the "true state" of the economy,
/// but you can see indicators like GDP, unemployment rates, etc. The State Space Model helps infer the hidden
/// state from these observations and predict future values.
/// 
/// The model has two main components:
/// 1. A transition equation that describes how the hidden state evolves over time
/// 2. An observation equation that relates the hidden state to what we actually observe
/// 
/// This implementation uses the Kalman filter and smoother algorithms to estimate the hidden states
/// and learn the model parameters from data.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a state space model for time series with hidden dynamics
/// var options = new StateSpaceModelOptions&lt;double&gt; { };
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new StateSpaceModel&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// Vector&lt;double&gt; filtered = result.Predict(inputMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis by State Space Methods", "https://doi.org/10.1093/acprof:oso/9780199641178.001.0001", Year = 2012, Authors = "James Durbin, Siem Jan Koopman")]
public partial class StateSpaceModel<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public StateSpaceModel()
        : this(new StateSpaceModelOptions<T>())
    {
    }

    /// <summary>
    /// The state transition matrix that describes how the hidden state evolves from one time step to the next.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T> _transitionMatrix;

    /// <summary>
    /// The observation matrix that relates the hidden state to the observed measurements.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T> _observationMatrix;

    /// <summary>
    /// The covariance matrix of the process noise, representing uncertainty in the state transition.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T> _processNoise;

    /// <summary>
    /// The covariance matrix of the observation noise, representing measurement uncertainty.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T> _observationNoise;

    /// <summary>
    /// The initial state vector at time t=0.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _initialState;

    /// <summary>
    /// The dimension of the state vector.
    /// </summary>
    private int _stateSize;

    /// <summary>
    /// The dimension of the observation vector.
    /// </summary>
    private int _observationSize;

    /// <summary>
    /// The maximum number of iterations for the EM algorithm during training.
    /// </summary>
    private int _maxIterations;

    /// <summary>
    /// The convergence tolerance for the EM algorithm.
    /// </summary>
    private double _tolerance;

    /// <summary>
    /// The smoothed states from training, used for in-sample predictions.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private List<Vector<T>> _smoothedStates;

    // The state at every training time as predicted from the observations before it.
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private List<Vector<T>> _predictedStates;

    // The observed series Predict forecasts: the target's place among the observations.
    private int _targetRow;

    /// <summary>
    /// The observations the states were smoothed from (less the fitted baseline, for a single series), one row per time:
    /// replaced matrices give different states. Empty in a model loaded from a checkpoint that did not keep them, whose
    /// states stay as they were fitted.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Matrix<T> _observations = new Matrix<T>(0, 0);

    // Whether the states describe the series less its fitted baseline (a single observed series) or the
    // observations as given (several).
    private bool _aroundBaseline;

    /// <summary>
    /// Initializes a new instance of the StateSpaceModel class with the specified options.
    /// </summary>
    /// <param name="options">The configuration options for the state space model.</param>
    public StateSpaceModel(StateSpaceModelOptions<T> options) : base(options)
    {
        _stateSize = options.StateSize;
        _observationSize = options.ObservationSize;
        _maxIterations = options.MaxIterations;
        _tolerance = options.Tolerance;
        _transitionMatrix = Matrix<T>.CreateIdentity(_stateSize);
        _observationMatrix = Matrix<T>.CreateIdentity(Math.Max(_observationSize, _stateSize))
            .GetSubMatrix(0, 0, _observationSize, _stateSize);
        _processNoise = Matrix<T>.CreateIdentity(_stateSize);
        _observationNoise = Matrix<T>.CreateIdentity(_observationSize);
        _initialState = new Vector<T>(_stateSize);
        _smoothedStates = new List<Vector<T>>();
        _predictedStates = new List<Vector<T>>();
    }

    /// <summary>
    /// Applies the Kalman filter to estimate the hidden states based on observations.
    /// </summary>
    /// <param name="observations">The matrix of observations.</param>
    /// <returns>A tuple containing the filtered states and predicted states.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// The Kalman filter is like a GPS navigation system that continuously updates its estimate of your position.
    /// It works in two steps:
    /// 
    /// 1. Predict: Based on how we think the object moves, predict where it should be now
    /// 2. Update: Compare our prediction with the actual measurement (the shadow), and adjust our estimate
    /// 
    /// This method processes the observations one by one, updating the state estimate at each time step.
    /// The result is our best guess of where the object was at each moment, based only on observations up to that point.
    /// </para>
    /// </remarks>
    private (List<Vector<T>> filteredStates, List<Vector<T>> predictedStates,
            List<Matrix<T>> filteredCovariances, List<Matrix<T>> predictedCovariances) KalmanFilter(Matrix<T> observations)
    {
        var filteredStates = new List<Vector<T>>();
        var predictedStates = new List<Vector<T>>();
        var filteredCovariances = new List<Matrix<T>>();
        var predictedCovariances = new List<Matrix<T>>();

        // The recursion itself lives in AiDotNet.Control.KalmanFilter<T> so that this batch pass and
        // any online control loop run identical arithmetic. That shared version also uses Joseph's
        // covariance form, which stays symmetric positive-semidefinite under rounding where the
        // shorter P - KCP form can drift indefinite and diverge the filter.
        var recursion = new AiDotNet.Control.KalmanFilter<T>(
            _transitionMatrix, _observationMatrix, _processNoise, _observationNoise);

        recursion.Initialize(_initialState, Matrix<T>.CreateIdentity(_stateSize));

        for (int t = 0; t < observations.Rows; t++)
        {
            recursion.Predict();

            predictedStates.Add(recursion.State);
            predictedCovariances.Add(recursion.Covariance);

            recursion.Update(observations.GetRow(t));

            filteredStates.Add(recursion.State);
            filteredCovariances.Add(recursion.Covariance);
        }

        return (filteredStates, predictedStates, filteredCovariances, predictedCovariances);
    }

    /// <summary>
    /// Generates predictions using the trained state space model.
    /// </summary>
    /// <param name="input">The input features matrix for which predictions are to be made.</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method predicts future values by:
    /// 
    /// 1. Starting with our initial state estimate
    /// 2. Using the transition matrix to predict how the state will evolve at each time step
    /// 3. Using the observation matrix to convert these state predictions into observable predictions
    /// 
    /// It's like predicting where the shadow will appear based on our understanding of how the object moves.
    /// We don't directly predict the shadow; we predict the object's position and then calculate where
    /// its shadow would be.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        if (_smoothedStates.Count == 0)
        {
            throw new InvalidOperationException(_observations.Rows > 0
                ? "The Kalman filter cannot run with the matrices set on this model: an innovation covariance is not positive definite."
                : "The model must be trained before it can predict. Call Train first.");
        }

        // Each row asks about a time: its own time index when training was given one, otherwise its row number.
        // A time inside training takes the state predicted from the observations before it, or the smoothed state when that is
        // asked for; a time past the end takes the last smoothed state carried forward that many steps. The prediction is the
        // target's observation component H[target, :] . state, plus the fitted baseline at that time when the states were
        // fitted around one.
        int[] positions = TimePositions(input);
        int furthest = positions.Max();
        bool smooth = ((StateSpaceModelOptions<T>)Options).SmoothTrainingPredictions;
        var trajectory = new List<Vector<T>>(smooth ? _smoothedStates : _predictedStates);
        Vector<T> state = _smoothedStates[_smoothedStates.Count - 1];
        while (trajectory.Count <= furthest)
        {
            state = _transitionMatrix.Multiply(state);
            trajectory.Add(state);
        }

        var states = new List<Vector<T>>(positions.Length);
        foreach (int position in positions) states.Add(trajectory[position]);
        return Observe(states, positions);
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>, a series taken to
    /// start where the training series started.
    /// </summary>
    /// <param name="history">The series to continue.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <returns>The state the Kalman filter reaches at the end of the history, carried forward and observed.</returns>
    /// <exception cref="NotSupportedException">The model observes several series; a single history is not one of its observations.</exception>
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

        if (_observationSize != 1)
        {
            throw new NotSupportedException(
                $"The model observes {_observationSize} series at each time; a single history is not an observation of it. " +
                "Use Predict with the times to forecast.");
        }

        int horizon = ArimaEstimation.EnsureHorizon(steps);
        double[] deviations = WithoutBaseline(ArimaEstimation.ToDoubles(history));
        Vector<T> state = _initialState;
        if (deviations.Length > 0)
        {
            var (filtered, _, _, _) = KalmanFilter(Matrix<T>.FromVector(ArimaEstimation.ToVector<T>(deviations)));
            state = filtered[filtered.Count - 1];
        }

        var states = new List<Vector<T>>(horizon);
        var positions = new int[horizon];
        for (int h = 0; h < horizon; h++)
        {
            state = _transitionMatrix.Multiply(state);
            states.Add(state);
            positions[h] = history.Length + h;
        }

        return Observe(states, positions);
    }

    // The target's observation component of each state, plus the fitted baseline at the state's time when the states
    // were fitted around one.
    private Vector<T> Observe(List<Vector<T>> states, int[] positions)
    {
        var observed = Engine.MatrixVectorMultiply(Matrix<T>.FromRowVectors(states), _observationMatrix.GetRow(_targetRow));
        if (!_aroundBaseline)
        {
            return observed;
        }

        var baseline = new double[positions.Length];
        for (int i = 0; i < baseline.Length; i++) baseline[i] = DeterministicBaselineAt(positions[i]);
        return (Vector<T>)Engine.Add(observed, ArimaEstimation.ToVector<T>(baseline));
    }

    /// <summary>
    /// Evaluates the performance of the trained model on test data.
    /// </summary>
    /// <param name="xTest">The input features matrix for testing.</param>
    /// <param name="yTest">The actual target values for testing.</param>
    /// <returns>A dictionary containing evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method tests how well our model performs by comparing its predictions to actual values.
    /// It calculates several error metrics:
    /// 
    /// - MSE (Mean Squared Error): The average of the squared differences between predictions and actual values
    /// - RMSE (Root Mean Squared Error): The square root of MSE, which gives an error in the same units as the data
    /// - MAE (Mean Absolute Error): The average of the absolute differences between predictions and actual values
    /// - MAPE (Mean Absolute Percentage Error): The average percentage difference between predictions and actual values
    /// 
    /// Lower values for these metrics indicate better model performance.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        Dictionary<string, T> metrics = new Dictionary<string, T>
        {
            ["MSE"] = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions),
            ["RMSE"] = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, predictions),
            ["MAE"] = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions),
            ["MAPE"] = StatisticsHelper<T>.CalculateMeanAbsolutePercentageError(yTest, predictions)
        };

        return metrics;
    }

    // The Gaussian log-likelihood of the observations given the filter's one-step predictions, or NaN when an
    // innovation covariance is not positive definite.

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
    /// This method saves:
    /// - The dimensions of the state and observation vectors
    /// - The transition and observation matrices
    /// - The process and observation noise matrices
    /// - The initial state vector
    /// - Other parameters like learning rate and convergence settings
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
    /// This allows you to train a model once and then use it many times without retraining.
    /// It's like writing down a recipe so you can make the same dish again later without
    /// having to figure out the ingredients and proportions from scratch.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Core implementation of the training logic for the State Space Model.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <remarks>
    /// <para>
    /// This method implements the core training logic for the State Space Model using the
    /// Expectation-Maximization (EM) algorithm with Kalman filtering and smoothing.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This is the engine behind the training process. It follows these steps:
    /// 
    /// 1. First, it combines your input features and target values into a matrix of observations
    /// 2. Then it runs the EM algorithm, which alternates between:
    ///    - Estimating the hidden states using the Kalman filter and smoother (the E-step)
    ///    - Updating the model parameters based on these estimated states (the M-step)
    /// 3. It keeps refining its estimates until the parameters stop changing significantly
    ///    or until it reaches the maximum number of iterations
    /// 
    /// This process allows the model to learn both how the hidden state evolves and how it
    /// relates to the observations, which is essential for making accurate predictions.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Validate inputs
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Input matrix rows must match output vector length.");
        }

        // Build observation matrix based on configured ObservationSize.
        // For the default univariate case (ObservationSize = 1), the observation is the target series (y).
        double[] targets = ArimaEstimation.ToDoubles(y);
        for (int t = 0; t < targets.Length; t++)
        {
            double value = targets[t];
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                throw new ArgumentException(
                    $"The value at index {t} is missing or infinite. This model needs every observation; UnobservedComponentsModel " +
                    "and ARIMAModel accept missing ones.", nameof(y));
            }
        }

        Matrix<T> observations;
        _aroundBaseline = _observationSize == 1;
        _targetRow = 0;
        if (_observationSize == 1)
        {
            // A state that carries itself forward describes movement around a level, not a trend: with one state
            // the forecast of a rising series is flat. The level, and a trend and seasonal levels when the data
            // has them (TimeSeriesRegressionOptions.Trend), are fitted first and the states on what is left.
            observations = Matrix<T>.FromVector(ArimaEstimation.ToVector<T>(FitBaselineAndRemove(ArimaEstimation.ToDoubles(y), 1)));
        }
        else if (_observationSize == x.Columns + 1)
        {
            observations = x.AddColumn(y);
            _targetRow = x.Columns;
        }
        else if (_observationSize == x.Columns)
        {
            observations = x;
            // The target has to be one of the observed series: anything else would be ignored and another series predicted.
            double[] target = ArimaEstimation.ToDoubles(y);
            _targetRow = Enumerable.Range(0, x.Columns).Where(k => ArimaEstimation.ToDoubles(x.GetColumn(k)).SequenceEqual(target))
                .DefaultIfEmpty(-1).First();
            if (_targetRow < 0)
            {
                throw new ArgumentException(
                    $"With ObservationSize {_observationSize}, the number of input columns, the target must be one of the columns. " +
                    $"Set ObservationSize to {x.Columns + 1} to observe the target beside them.", nameof(y));
            }
        }
        else
        {
            throw new ArgumentException(
                $"ObservationSize ({_observationSize}) does not match the provided input columns ({x.Columns}).",
                nameof(x));
        }

        int missing = _observationSize > 1
            ? Array.FindIndex(ArimaEstimation.ToDoubles(new Vector<T>(x.AsSpan().ToArray())), value => double.IsNaN(value) || double.IsInfinity(value))
            : -1;
        if (missing >= 0)
        {
            throw new ArgumentException(
                $"The value in row {missing / x.Columns}, column {missing % x.Columns} is missing or infinite. This model needs every " +
                "observation of every series.", nameof(x));
        }

        // The fit is not a training step that recurs, and the fitted matrices and smoothed states outlive the call.
        // Under the base Train's TensorArena every temporary of every EM pass stayed alive for the whole fit (about
        // 600 passes on a 200-point series took 25 s against 3 s without), and the arena could reissue the kept
        // tensors' buffers once it was disposed. Run the fit outside it.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();

        // EM (Shumway and Stoffer) from the current matrices: the E-step smooths the states from the known start
        // x_0 ~ N(initial state, I) through the last observation with the lag-one covariances, the M-step sets A,
        // H, Q and R to the maximisers of the expected complete-data likelihood. It stops when a pass raises the
        // log-likelihood by no more than Tolerance x (|log-likelihood| + 1). (The M-step used to leave out the
        // lag-one covariances and the transition out of x_0, so its fixed point was not the likelihood's maximum.)
        _observations = observations.Clone();
        var fit = LinearGaussianStateSpaceEm.Estimate(
            ObservationRows(), ArimaEstimation.ToDoubles(_initialState), ToArray(_transitionMatrix), ToArray(_observationMatrix),
            ToArray(_processNoise), ToArray(_observationNoise), _maxIterations, _tolerance);
        _transitionMatrix = FromArray(fit.A);
        _observationMatrix = FromArray(fit.H);
        _processNoise = FromArray(fit.Q);
        _observationNoise = FromArray(fit.R);

        // Store smoothed states for use in Predict
        _smoothedStates = fit.Smoothed.Select(state => ArimaEstimation.ToVector<T>(state)).ToList();
        _predictedStates = fit.Predicted.Select(state => ArimaEstimation.ToVector<T>(state)).ToList();

        // Populate ModelParameters from transition matrix for GetParameters()
        ModelParameters = _transitionMatrix.ToRowVector();
    }

    private double[][] ObservationRows()
    {
        var rows = new double[_observations.Rows][];
        for (int t = 0; t < rows.Length; t++) rows[t] = ArimaEstimation.ToDoubles(_observations.GetRow(t));
        return rows;
    }

    /// <summary>
    /// Smooths the training states again with the restored matrices, so a forecast does not carry states of the previous
    /// matrices forward. Matrices the filter cannot run with leave no states, and predicting reports it.
    /// </summary>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        if (_observations.Rows == 0) return;
        var states = LinearGaussianStateSpaceEm.StatesFor(
            ObservationRows(), ArimaEstimation.ToDoubles(_initialState), ToArray(_transitionMatrix), ToArray(_observationMatrix),
            ToArray(_processNoise), ToArray(_observationNoise));
        _smoothedStates = Rows(states?.Smoothed);
        _predictedStates = Rows(states?.Predicted);

        static List<Vector<T>> Rows(double[][]? rows) =>
            (rows ?? Array.Empty<double[]>()).Select(row => ArimaEstimation.ToVector<T>(row)).ToList();
    }

    /// <inheritdoc/>
    private protected override void ClearStateBeforeRestore()
    {
        base.ClearStateBeforeRestore();
        _observations = new Matrix<T>(0, 0);
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes one feature row),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Predicts a single value based on the input vector.
    /// </summary>
    /// <param name="input">One row of the feature matrix <c>Predict</c> takes, with as many values as the training feature matrix had columns (for a model trained on a time index, the one time to predict). It is not a history of values: use <c>Forecast(history, steps)</c> for the values after a history.</param>
    /// <returns>The predicted value for the given input.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been properly initialized.</exception>
    /// <remarks>
    /// <para>
    /// This method generates a prediction for a single input vector by propagating the state
    /// and transforming it to the observation space.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method generates a single prediction from your input features. It works by:
    /// 
    /// 1. Checking that the model is properly initialized and ready to make predictions
    /// 2. Creating a matrix from your input vector (since the internal methods expect matrices)
    /// 3. Using the model's understanding of how the hidden state evolves to make a prediction
    /// 4. Transforming this predicted state into an observable prediction
    /// 
    /// The result is a value that represents the model's best guess for the target variable
    /// given the input features, based on the patterns it learned during training.
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        ValidateFeatureRow(input);
        // Verify that the model has been initialized properly
        if (_transitionMatrix == null || _observationMatrix == null || _initialState == null)
        {
            throw new InvalidOperationException("Model has not been properly initialized. Please train the model before prediction.");
        }

        var row = new Matrix<T>(1, input.Length);
        row.SetRow(0, input);
        return Predict(row)[0];
    }

    /// <summary>
    /// Gets metadata about the model, including its type, parameters, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns detailed metadata about the State Space Model, including its type,
    /// configuration, and trained parameters. This metadata can be used for model selection,
    /// comparison, documentation, and serialization purposes.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method provides a summary of your model's settings and what it has learned.
    /// 
    /// The metadata includes:
    /// - The type of model (State Space Model)
    /// - Information about the dimensions of the state and observation spaces
    /// - Details about the key matrices that define the model's behavior
    /// - Configuration settings like learning rate and convergence criteria
    /// - A serialized version of the entire model
    /// 
    /// This information is useful for:
    /// - Keeping track of different models you've created
    /// - Comparing model configurations
    /// - Documenting which settings worked best
    /// - Sharing model information with others
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Model dimensions
                { "StateSize", _stateSize },
                { "ObservationSize", _observationSize },
            
                // Training parameters
                { "MaxIterations", _maxIterations },
                { "Tolerance", _tolerance },
            
                // Matrix properties
                { "TransitionMatrixDimensions", $"{_transitionMatrix.Rows}x{_transitionMatrix.Columns}" },
                { "ObservationMatrixDimensions", $"{_observationMatrix.Rows}x{_observationMatrix.Columns}" },
                { "ProcessNoiseDimensions", $"{_processNoise.Rows}x{_processNoise.Columns}" },
                { "ObservationNoiseDimensions", $"{_observationNoise.Rows}x{_observationNoise.Columns}" }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <summary>
    /// Creates a new instance of the State Space Model with the same options.
    /// </summary>
    /// <returns>A new instance of the State Space Model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the State Space Model with the same configuration options
    /// as the current instance. This new instance is not trained and will need to be trained on data.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a fresh copy of the model with the same settings but no training.
    /// 
    /// It's useful when you want to:
    /// - Create multiple versions of the same model
    /// - Train models on different data sets
    /// - Experiment with ensemble models (combining multiple models)
    /// - Compare different training approaches with the same model structure
    /// 
    /// The new model copy will have identical configuration options but will need to be
    /// trained from scratch on your data.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new StateSpaceModel<T>((StateSpaceModelOptions<T>)Options);
    }

    private static double[,] ToArray(Matrix<T> matrix)
    {
        var result = new double[matrix.Rows, matrix.Columns];
        for (int i = 0; i < matrix.Rows; i++)
        {
            double[] row = ArimaEstimation.ToDoubles(matrix.GetRow(i));
            for (int j = 0; j < row.Length; j++) result[i, j] = row[j];
        }

        return result;
    }

    private static Matrix<T> FromArray(double[,] values)
    {
        int rows = values.GetLength(0), columns = values.GetLength(1);
        var matrix = new Matrix<T>(rows, columns);
        for (int i = 0; i < rows; i++)
        {
            var row = new double[columns];
            for (int j = 0; j < columns; j++) row[j] = values[i, j];
            matrix.SetRow(i, ArimaEstimation.ToVector<T>(row));
        }

        return matrix;
    }

}
