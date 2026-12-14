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
    [Buffer]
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
    /// The learning rate for parameter updates during training.
    /// </summary>
    private double _learningRate;

    /// <summary>
    /// The maximum number of iterations for the EM algorithm during training.
    /// </summary>
    private int _maxIterations;

    /// <summary>
    /// The convergence tolerance for the EM algorithm.
    /// </summary>
    private double _tolerance;

    /// <summary>
    /// The transition matrix from the previous iteration, used to check convergence.
    /// </summary>
    [Scratch]
    private Matrix<T> _previousTransitionMatrix;

    /// <summary>
    /// The observation matrix from the previous iteration, used to check convergence.
    /// </summary>
    [Scratch]
    private Matrix<T> _previousObservationMatrix;

    /// <summary>
    /// The process and observation noise from the previous iteration. For a scalar model the observation matrix is
    /// held fixed, so a transition that barely moves on one step would otherwise end EM while Q and R were still
    /// changing.
    /// </summary>
    [Scratch]
    private Matrix<T> _previousProcessNoise;

    [Scratch]
    private Matrix<T> _previousObservationNoise;

    /// <summary>
    /// The threshold for determining when the parameter updates have converged.
    /// </summary>
    private double _convergenceThreshold = 1e-6;

    /// <summary>
    /// The smoothed states from training, used for in-sample predictions.
    /// </summary>
    [Buffer]
    private List<Vector<T>> _smoothedStates;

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
        _learningRate = options.LearningRate;
        _maxIterations = options.MaxIterations;
        _tolerance = options.Tolerance;
        _transitionMatrix = Matrix<T>.CreateIdentity(_stateSize);
        _observationMatrix = Matrix<T>.CreateIdentity(Math.Max(_observationSize, _stateSize))
            .GetSubMatrix(0, 0, _observationSize, _stateSize);
        _processNoise = Matrix<T>.CreateIdentity(_stateSize);
        _observationNoise = Matrix<T>.CreateIdentity(_observationSize);
        _initialState = new Vector<T>(_stateSize);
        _previousTransitionMatrix = Matrix<T>.CreateIdentity(_stateSize);
        _previousObservationMatrix = _observationMatrix.Clone();
        _previousProcessNoise = _processNoise.Clone();
        _previousObservationNoise = _observationNoise.Clone();
        _smoothedStates = new List<Vector<T>>();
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
    /// Applies the Kalman smoother to refine the state estimates using all observations.
    /// </summary>
    /// <param name="filteredStates">The states estimated by the Kalman filter.</param>
    /// <param name="predictedStates">The predicted states from the Kalman filter.</param>
    /// <returns>A tuple containing the smoothed states and their covariances.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// While the Kalman filter only uses past observations to estimate the current state,
    /// the Kalman smoother uses all observations (past and future) to improve these estimates.
    /// 
    /// It's like watching a video of someone walking behind a fence with gaps. The Kalman filter
    /// is like watching in real-time and guessing where the person is when they're behind the fence.
    /// The smoother is like rewatching the video and using the knowledge of where they appeared later
    /// to better guess where they were when hidden.
    /// 
    /// This method works backward in time, refining each state estimate using information from future observations.
    /// </para>
    /// </remarks>
    private (List<Vector<T>>, List<Matrix<T>>, List<Matrix<T>>) KalmanSmoother(
        List<Vector<T>> filteredStates, List<Vector<T>> predictedStates,
        List<Matrix<T>> filteredCovariances, List<Matrix<T>> predictedCovariances)
    {
        int n = filteredStates.Count;
        var smoothedStates = new List<Vector<T>>(filteredStates);
        var smoothedCovariances = new List<Matrix<T>>(filteredCovariances);
        // Lag-one smoothed covariances Cov(x_t, x_{t-1} | Y_n) = P_t|n L_{t-1}^T (de Jong 1989), indexed by t;
        // the EM transition update needs them (Shumway & Stoffer 1982).
        var lagOneCovariances = new List<Matrix<T>>(new Matrix<T>[n]);

        // The last smoothed state/covariance equals the last filtered state/covariance
        // Cache F^T to avoid recomputing per iteration
        var fTranspose = _transitionMatrix.Transpose();
        for (int t = n - 2; t >= 0; t--)
        {
            // Rauch-Tung-Striebel smoother gain: L_t = P_t|t * F^T * (P_{t+1|t})^(-1)
            var predictedCovInverse = predictedCovariances[t + 1].Inverse();
            var smoothingGain = filteredCovariances[t]
                .Multiply(fTranspose)
                .Multiply(predictedCovInverse);

            // Smoothed state: x_t|T = x_t|t + L_t * (x_{t+1|T} - x_{t+1|t})
            smoothedStates[t] = filteredStates[t].Add(
                smoothingGain.Multiply(smoothedStates[t + 1].Subtract(predictedStates[t + 1])));

            // Smoothed covariance: P_t|T = P_t|t + L_t * (P_{t+1|T} - P_{t+1|t}) * L_t^T
            var smoothingGainTranspose = smoothingGain.Transpose();
            smoothedCovariances[t] = filteredCovariances[t].Add(
                smoothingGain.Multiply(
                    smoothedCovariances[t + 1].Subtract(predictedCovariances[t + 1])
                ).Multiply(smoothingGainTranspose));

            lagOneCovariances[t + 1] = smoothedCovariances[t + 1].Multiply(smoothingGainTranspose);
        }

        return (smoothedStates, smoothedCovariances, lagOneCovariances);
    }

    /// <summary>
    /// Updates the model parameters based on the estimated states.
    /// </summary>
    /// <param name="observations">The matrix of observations.</param>
    /// <param name="smoothedStates">The states estimated by the Kalman smoother.</param>
    /// <param name="smoothedCovariances">The covariances of the smoothed states.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This is the "learning" part of the model, where it updates its understanding of:
    /// 
    /// 1. How the hidden state evolves over time (transition matrix)
    /// 2. How the hidden state relates to what we observe (observation matrix)
    /// 3. How much random variation there is in the state evolution (process noise)
    /// 4. How much measurement error there is in our observations (observation noise)
    /// 
    /// It's like a scientist refining their theory based on experimental data. The model
    /// adjusts its parameters to better explain the patterns seen in the data.
    /// </para>
    /// </remarks>
    private void UpdateParameters(
        Matrix<T> observations, List<Vector<T>> smoothedStates, List<Matrix<T>> smoothedCovariances,
        List<Matrix<T>> lagOneCovariances)
    {
        // Shumway & Stoffer (1982) M-step for the transition and its noise:
        //   S11 = sum E[x_t x_t'], S10 = sum E[x_t x_{t-1}'], S00 = sum E[x_{t-1} x_{t-1}'] (t = 1..n-1),
        //   F = S10 S00^-1, Q = (S11 - F S10') / (n - 1).
        // The cross moment needs the lag-one smoothed covariance. Without it F was biased toward zero and Q,
        // computed as a sum of residual outer products plus P_t - F P_{t-1} F', was not the maximiser either,
        // so EM crept along for hundreds of iterations and timed out on noisy series.
        Matrix<T> s11 = Matrix<T>.CreateZeros(_stateSize, _stateSize);
        Matrix<T> s10 = Matrix<T>.CreateZeros(_stateSize, _stateSize);
        Matrix<T> s00 = Matrix<T>.CreateZeros(_stateSize, _stateSize);

        for (int t = 1; t < smoothedStates.Count; t++)
        {
            s11 = s11.Add(smoothedCovariances[t].Add(smoothedStates[t].OuterProduct(smoothedStates[t])));
            s10 = s10.Add(lagOneCovariances[t].Add(smoothedStates[t].OuterProduct(smoothedStates[t - 1])));
            s00 = s00.Add(smoothedCovariances[t - 1].Add(smoothedStates[t - 1].OuterProduct(smoothedStates[t - 1])));
        }

        _transitionMatrix = s10.Multiply(s00.Inverse());

        // The observation matrix and the state's scale are not jointly identified: scaling the state by c and
        // the loadings by 1/c, with Q scaled by c^2, leaves the likelihood unchanged. Estimating both let EM
        // drift along that ridge for its whole iteration budget. So one of them is held, as the references do:
        // - more observations than states (a dynamic factor model): estimate the loadings, normalise Q = I
        //   (Watson & Engle 1983);
        // - otherwise the observation matrix is the known design (Shumway & Stoffer 1982; Durbin & Koopman
        //   2012, sec. 7.3) and Q is estimated.
        if (_observationSize > _stateSize)
        {
            Matrix<T> sumYX = Matrix<T>.CreateZeros(_observationSize, _stateSize);
            Matrix<T> sumXX = Matrix<T>.CreateZeros(_stateSize, _stateSize);

            for (int t = 0; t < observations.Rows; t++)
            {
                sumYX = sumYX.Add(observations.GetRow(t).OuterProduct(smoothedStates[t]));
                sumXX = sumXX.Add(smoothedCovariances[t].Add(smoothedStates[t].OuterProduct(smoothedStates[t])));
            }

            _observationMatrix = sumYX.Multiply(sumXX.Inverse());
            _processNoise = Matrix<T>.CreateIdentity(_stateSize);
        }
        else
        {
            // Process noise from the same moments, symmetrised against rounding.
            var processNoise = s11.Subtract(_transitionMatrix.Multiply(s10.Transpose()))
                .Divide(NumOps.FromDouble(smoothedStates.Count - 1));
            _processNoise = processNoise.Add(processNoise.Transpose()).Divide(NumOps.FromDouble(2.0));
        }

        // Update observation noise
        _observationNoise = Matrix<T>.CreateZeros(_observationSize, _observationSize);
        for (int t = 0; t < observations.Rows; t++)
        {
            var diff = observations.GetRow(t).Subtract(_observationMatrix.Multiply(smoothedStates[t]));
            _observationNoise = _observationNoise.Add(diff.OuterProduct(diff));
            _observationNoise = _observationNoise.Add(_observationMatrix.Multiply(smoothedCovariances[t]).Multiply(_observationMatrix.Transpose()));
        }

        _observationNoise = _observationNoise.Divide(NumOps.FromDouble(observations.Rows));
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

        // Each row asks about a time: its own time index when training was given one, otherwise its row number.
        // A time inside training takes the smoothed state of that time; a time past the end takes the last
        // smoothed state carried forward that many steps. The prediction is the first observation component
        // H[0, :] . state, plus the fitted baseline at that time when the states were fitted around one.
        int[] positions = TimePositions(input);
        int furthest = positions.Max();
        var trajectory = new List<Vector<T>>(furthest + 1);
        if (_smoothedStates != null && _smoothedStates.Count > 0)
        {
            trajectory.AddRange(_smoothedStates.Take(furthest + 1));
            Vector<T> state = _smoothedStates[_smoothedStates.Count - 1];
            for (int t = _smoothedStates.Count; t <= furthest; t++)
            {
                state = _transitionMatrix.Multiply(state);
                trajectory.Add(state);
            }
        }
        else
        {
            // Fallback: propagate from initial state
            Vector<T> currentState = _initialState;
            for (int t = 0; t <= furthest; t++)
            {
                currentState = _transitionMatrix.Multiply(currentState);
                trajectory.Add(currentState);
            }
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

    // The first observation component of each state, plus the fitted baseline at the state's time when the states
    // were fitted around one.
    private Vector<T> Observe(List<Vector<T>> states, int[] positions)
    {
        var observed = Engine.MatrixVectorMultiply(Matrix<T>.FromRowVectors(states), _observationMatrix.GetRow(0));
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
    private double LogLikelihood(Matrix<T> observations, List<Vector<T>> predictedStates, List<Matrix<T>> predictedCovariances)
    {
        Matrix<T> transposed = _observationMatrix.Transpose();
        double total = 0.0;
        for (int t = 0; t < observations.Rows; t++)
        {
            Vector<T> innovation = observations.GetRow(t).Subtract(_observationMatrix.Multiply(predictedStates[t]));
            Matrix<T> spread = _observationMatrix.Multiply(predictedCovariances[t]).Multiply(transposed).Add(_observationNoise);
            double determinant = Convert.ToDouble(spread.Determinant());
            if (!(determinant > 0.0))
            {
                return double.NaN;
            }

            double distance = Convert.ToDouble(Engine.DotProduct(innovation, spread.Inverse().Multiply(innovation)));
            total -= 0.5 * (Math.Log(determinant) + distance + _observationSize * Math.Log(2.0 * Math.PI));
        }

        return total;
    }

    /// <summary>
    /// Checks if the model parameters have converged during training.
    /// </summary>
    /// <returns>True if the parameters have converged; otherwise, false.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method checks if the model has finished learning by comparing the current parameter values
    /// to those from the previous iteration. If they're very similar (the difference is below a threshold),
    /// we consider the model to have "converged" and stop the training process.
    /// 
    /// It's like stopping practice when you're no longer improving significantly - there's no need to
    /// continue if you're not getting any better.
    /// </para>
    /// </remarks>
    private bool CheckConvergence()
    {
        if (_previousTransitionMatrix == null || _previousObservationMatrix == null
            || _previousProcessNoise == null || _previousObservationNoise == null)
        {
            _previousTransitionMatrix = _transitionMatrix.Clone();
            _previousObservationMatrix = _observationMatrix.Clone();
            _previousProcessNoise = _processNoise.Clone();
            _previousObservationNoise = _observationNoise.Clone();
            return false;
        }

        // Every parameter the M-step estimates must have settled, not only F and H: a scalar model holds H fixed,
        // and F can stall for a step while Q and R are still moving.
        double transitionDiff = CalculateMatrixDifference(_transitionMatrix, _previousTransitionMatrix);
        double observationDiff = CalculateMatrixDifference(_observationMatrix, _previousObservationMatrix);
        double processNoiseDiff = CalculateMatrixDifference(_processNoise, _previousProcessNoise);
        double observationNoiseDiff = CalculateMatrixDifference(_observationNoise, _previousObservationNoise);

        _previousTransitionMatrix = _transitionMatrix.Clone();
        _previousObservationMatrix = _observationMatrix.Clone();
        _previousProcessNoise = _processNoise.Clone();
        _previousObservationNoise = _observationNoise.Clone();

        return transitionDiff < _convergenceThreshold && observationDiff < _convergenceThreshold
            && processNoiseDiff < _convergenceThreshold && observationNoiseDiff < _convergenceThreshold;
    }

    /// <summary>
    /// Calculates the Frobenius norm of the difference between two matrices.
    /// </summary>
    /// <param name="matrix1">The first matrix.</param>
    /// <param name="matrix2">The second matrix.</param>
    /// <returns>The Frobenius norm of the difference between the matrices.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method measures how different two matrices are by calculating the square root of the sum
    /// of the squared differences between corresponding elements. It's like measuring the straight-line
    /// distance between two points in a multi-dimensional space.
    /// 
    /// A smaller value means the matrices are more similar, which indicates that the model parameters
    /// aren't changing much between iterations.
    /// </para>
    /// </remarks>
    private double CalculateMatrixDifference(Matrix<T> matrix1, Matrix<T> matrix2)
    {
        var diff = Engine.MatrixSubtract(matrix1, matrix2);
        T sumOfSquares = Engine.MatrixSumOfSquares(diff);
        return Math.Sqrt(Convert.ToDouble(sumOfSquares));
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
        Matrix<T> observations;
        _aroundBaseline = _observationSize == 1;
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
        }
        else if (_observationSize == x.Columns)
        {
            observations = x;
        }
        else
        {
            throw new ArgumentException(
                $"ObservationSize ({_observationSize}) does not match the provided input columns ({x.Columns}).",
                nameof(x));
        }

        // EM is not a training step that recurs: each pass allocates a few thousand small state and covariance
        // temporaries that are dead by the next pass, and the fitted matrices and smoothed states outlive the call.
        // Under the base Train's TensorArena every one of them stayed alive for the whole fit (about 600 passes on
        // a 200-point series took 25 s against 3 s without), and the arena could reissue the kept states' buffers
        // once it was disposed. Run the fit outside it.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();

        // Initialize parameters if needed
        _previousTransitionMatrix = _transitionMatrix.Clone();
        _previousObservationMatrix = _observationMatrix.Clone();
        _previousProcessNoise = _processNoise.Clone();
        _previousObservationNoise = _observationNoise.Clone();

        // Run the EM algorithm
        List<Vector<T>> lastSmoothedStates = new List<Vector<T>>();
        double previousLikelihood = double.NaN;
        for (int iter = 0; iter < _maxIterations; iter++)
        {
            // E-step: Estimate hidden states
            var (filteredStates, predictedStates, filteredCovariances, predictedCovariances) = KalmanFilter(observations);

            // EM raises the likelihood of the observations at every pass, and has converged when it stops
            // rising. The matrices themselves need not settle: a state can be rescaled against the observation
            // matrix without changing what the model says, so on noisy data they kept drifting and the loop ran
            // to its last iteration every time.
            double likelihood = LogLikelihood(observations, predictedStates, predictedCovariances);
            if (iter > 0 && lastSmoothedStates.Count > 0
                && (double.IsNaN(likelihood) || Math.Abs(likelihood - previousLikelihood) <= _tolerance * (Math.Abs(previousLikelihood) + 1.0)))
            {
                break;
            }

            previousLikelihood = likelihood;
            var (smoothedStates, smoothedCovariances, lagOneCovariances) = KalmanSmoother(filteredStates, predictedStates, filteredCovariances, predictedCovariances);
            lastSmoothedStates = smoothedStates;

            // M-step: Update parameters
            UpdateParameters(observations, smoothedStates, smoothedCovariances, lagOneCovariances);

            // Check convergence
            if (CheckConvergence())
            {
                break;
            }
        }

        // Store smoothed states for use in Predict
        _smoothedStates = lastSmoothedStates;

        // Populate ModelParameters from transition matrix for GetParameters()
        ModelParameters = _transitionMatrix.ToRowVector();
    }

    /// <summary>
    /// Predicts a single value based on the input vector.
    /// </summary>
    /// <param name="input">The input vector containing features for prediction.</param>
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
        // Verify that the model has been initialized properly
        if (_transitionMatrix == null || _observationMatrix == null || _initialState == null)
        {
            throw new InvalidOperationException("Model has not been properly initialized. Please train the model before prediction.");
        }

        // Delegate to Predict(Matrix) to use trained smoothed states consistently
        Matrix<T> inputMatrix = Matrix<T>.CreateFromVector(input);

        return Predict(inputMatrix)[0];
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
                { "LearningRate", _learningRate },
                { "MaxIterations", _maxIterations },
                { "Tolerance", _tolerance },
                { "ConvergenceThreshold", _convergenceThreshold },
            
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
        // Create options based on the current model's configuration
        var options = new StateSpaceModelOptions<T>
        {
            StateSize = _stateSize,
            ObservationSize = _observationSize,
            LearningRate = _learningRate,
            MaxIterations = _maxIterations,
            Tolerance = _tolerance
        };

        // Create and return a new instance with the same options
        return new StateSpaceModel<T>(options);
    }
}
