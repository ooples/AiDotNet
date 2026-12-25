using System;
using System.IO;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Attributes;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.PhysicsInformed.Options;

namespace AiDotNet.PhysicsInformed.ScientificML
{
    /// <summary>
    /// Supported integration schemes for UDE simulation.
    /// </summary>
    public enum OdeIntegrationMethod
    {
        Euler,
        RungeKutta4
    }

    /// <summary>
    /// Implements Universal Differential Equations (UDEs) - ODEs with neural network components.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <remarks>
    /// For Beginners:
    /// Universal Differential Equations combine known physics with machine learning.
    ///
    /// Traditional ODEs:
    /// dx/dt = f(x, t, θ) where f is a known function with parameters θ
    /// Example: dx/dt = -kx (exponential decay, k is known)
    ///
    /// Pure Neural ODEs:
    /// dx/dt = NN(x, t, θ) where NN is a neural network
    /// - Very flexible, can learn any dynamics
    /// - But ignores known physics
    /// - May violate physical laws
    ///
    /// Universal Differential Equations (UDEs):
    /// dx/dt = f_known(x, t) + NN(x, t, θ)
    /// - Combines known physics (f_known) with learned corrections (NN)
    /// - Best of both worlds!
    ///
    /// Key Idea:
    /// Use neural networks to model UNKNOWN parts of the physics while keeping
    /// KNOWN parts as explicit equations.
    ///
    /// Example - Epidemic Model:
    /// Known: dS/dt = -βSI, dI/dt = βSI - γI (basic SIR model)
    /// Unknown: How β (infection rate) varies with temperature, policy, etc.
    /// UDE: dS/dt = -β(T, P)SI where β(T, P) = NN(temperature, policy)
    ///
    /// Applications:
    /// - Climate modeling (known physics + unknown feedback loops)
    /// - Epidemiology (known disease spread + unknown interventions)
    /// - Chemistry (known reactions + unknown catalysis effects)
    /// - Biology (known population dynamics + unknown environmental factors)
    /// - Engineering (known mechanics + unknown friction/damping)
    /// </remarks>
    /// <example>
    /// <code>
    /// var ude = new UniversalDifferentialEquation&lt;float&gt;();
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.Science)]
    [ModelDomain(ModelDomain.MachineLearning)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.PhysicsInformed)]
    [ModelTask(ModelTask.Regression)]
    [ModelComplexity(ModelComplexity.High)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Universal Differential Equations for Scientific Machine Learning", "https://doi.org/10.48550/arXiv.2001.04385", Year = 2021, Authors = "Christopher Rackauckas, Yingbo Ma, Julius Martensen, Collin Warner, Kirill Zubov, Rohit Supekar, Dominic Skinner, Ali Ramadhan, Alan Edelman")]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features,
        Direction = TensorLayoutDirection.Input, BatchOptional = true)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features,
        Direction = TensorLayoutDirection.Output, BatchOptional = true)]
    public partial class UniversalDifferentialEquation<T> : NeuralNetworkBase<T>
    {
        private readonly UniversalDifferentialEquationsOptions _options;

        private readonly Func<T[], T, T[]> _knownDynamics;
        private readonly int _stateDim;
        private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    private const int DefaultStateDim = 2;

    public UniversalDifferentialEquation()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: DefaultStateDim + 1,
            outputSize: DefaultStateDim),
            stateDim: DefaultStateDim)
    {
    }

    /// <summary>
    /// Initializes a new instance of the UniversalDifferentialEquation with the specified architecture.
    /// </summary>
    public UniversalDifferentialEquation(
            NeuralNetworkArchitecture<T> architecture,
            int stateDim,
            Func<T[], T, T[]>? knownDynamics = null,
            IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
            UniversalDifferentialEquationsOptions? options = null)
            : base(architecture ?? throw new ArgumentNullException(nameof(architecture)),
                NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType),
                (options ??= new UniversalDifferentialEquationsOptions()).MaxGradNorm)
        {
            _options = options ?? new UniversalDifferentialEquationsOptions();
            Options = _options;

            if (stateDim <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(stateDim), "State dimension must be positive.");
            }

            if (Architecture.OutputSize != stateDim)
            {
                throw new ArgumentException(
                    $"UDE output size ({Architecture.OutputSize}) must match state dimension ({stateDim}).",
                    nameof(architecture));
            }

            int expectedInputSize = stateDim + 1;
            if (Architecture.CalculatedInputSize != expectedInputSize)
            {
                throw new ArgumentException(
                    $"UDE input size ({Architecture.CalculatedInputSize}) must be {expectedInputSize}.",
                    nameof(architecture));
            }

            _stateDim = stateDim;
            _knownDynamics = knownDynamics ?? ((x, t) => CreateZeroState());
            _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
            InitializeLayers();
        }

        protected override void InitializeLayers()
        {
            if (Architecture.Layers != null && Architecture.Layers.Count > 0)
            {
                Layers.AddRange(Architecture.Layers);
                ValidateCustomLayers(Layers);
            }
            else
            {
                Layers.AddRange(LayerHelper<T>.CreateDefaultUniversalDELayers(Architecture));
            }
        }

        private T[] CreateZeroState()
        {
            return Enumerable.Repeat(NumOps.Zero, _stateDim).ToArray();
        }

        /// <summary>
        /// Performs a forward pass through the network.
        /// </summary>
        /// <param name="input">Input tensor for evaluation.</param>
        /// <returns>Network output tensor.</returns>
        public Tensor<T> Forward(Tensor<T> input)
        {
            Tensor<T> output = input;
            foreach (var layer in Layers)
            {
                output = layer.Forward(output);
            }

            return output;
        }

        /// <summary>
        /// Computes dx/dt = f_known(x, t) + NN(x, t).
        /// </summary>
        public T[] ComputeDerivative(T[] state, T time)
        {
            ValidateState(state, nameof(state));

            // Known physics component
            T[] knownPart = _knownDynamics(state, time);
            if (knownPart == null || knownPart.Length != _stateDim)
            {
                throw new InvalidOperationException("Known dynamics must return a vector matching the state dimension.");
            }

            // Neural network component (learned unknown physics)
            T[] input = new T[_stateDim + 1];
            Array.Copy(state, input, _stateDim);
            input[_stateDim] = time;

            var output = Forward(new Tensor<T>(input, new[] { 1, input.Length }));
            T[] learnedPart = output.ToArray();

            // Vectorized: total derivative = known + learned
            var knownVec = new Vector<T>(knownPart);
            var learnedVec = new Vector<T>(learnedPart);
            var totalDerivative = (Vector<T>)Engine.Add(knownVec, learnedVec);
            return totalDerivative.ToArray();
        }

        /// <summary>
        /// Simulates the UDE forward in time.
        /// </summary>
        public Tensor<T> Simulate(
            T[] initialState,
            T tStart,
            T tEnd,
            int numSteps,
            OdeIntegrationMethod method = OdeIntegrationMethod.Euler)
        {
            if (initialState == null)
            {
                throw new ArgumentNullException(nameof(initialState));
            }

            if (initialState.Length != _stateDim)
            {
                throw new ArgumentException(
                    $"Initial state length ({initialState.Length}) must match state dimension ({_stateDim}).",
                    nameof(initialState));
            }

            if (numSteps <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(numSteps), "Number of steps must be positive.");
            }

            var times = TimeGrid(tStart, tEnd, numSteps, out T dt);

            var states = new List<T[]>(numSteps + 1) { (T[])initialState.Clone() };
            for (int step = 0; step < numSteps; step++)
            {
                states.Add(method == OdeIntegrationMethod.RungeKutta4
                    ? StepRungeKutta4(states[step], times[step], dt)
                    : StepEuler(states[step], times[step], dt));
            }

            return new Tensor<T>(states.SelectMany(state => state).ToArray(), new[] { numSteps + 1, _stateDim });
        }

        /// <summary>
        /// The step start times t_k = t0 + k (t1 - t0) / n, k = 0 .. n - 1, and the step dt.
        /// </summary>
        /// <remarks>
        /// The grid is built in double and rounded to T once. It was arange(k) in T times dt in T: the engine's arange
        /// rounds each k once, and the product rounds again, so in half precision k = 2049 became 2048 and a time
        /// landed one half-precision step away from the nearest value of the exact time.
        /// </remarks>
        internal static T[] TimeGrid(T tStart, T tEnd, int numSteps, out T dt)
        {
            if (numSteps <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(numSteps), "Number of steps must be positive.");
            }

            var numOps = MathHelper.GetNumericOperations<T>();
            double start = numOps.ToDouble(tStart);
            double step = (numOps.ToDouble(tEnd) - start) / numSteps;
            dt = numOps.FromDouble(step);
            var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            var grid = engine.TensorAddScalar(engine.TensorMultiplyScalar(engine.TensorArange<double>(0, numSteps, 1), step), start);
            return grid.Cast<T>().ToArray();
        }

        private T[] StepEuler(T[] state, T time, T dt)
        {
            // Vectorized Euler: nextState = state + dt * derivative
            T[] derivative = ComputeDerivative(state, time);
            var stateVec = new Vector<T>(state);
            var derivVec = new Vector<T>(derivative);
            var nextState = (Vector<T>)Engine.Add(stateVec, Engine.Multiply(derivVec, dt));
            return nextState.ToArray();
        }

        private T[] StepRungeKutta4(T[] state, T time, T dt)
        {
            // Vectorized RK4: all intermediate states computed via Engine ops
            T half = NumOps.Divide(dt, NumOps.FromDouble(2.0));
            T sixth = NumOps.Divide(dt, NumOps.FromDouble(6.0));
            T two = NumOps.FromDouble(2.0);
            var stateVec = new Vector<T>(state);

            var k1 = new Vector<T>(ComputeDerivative(state, time));

            // state2 = state + half * k1
            var state2 = (Vector<T>)Engine.Add(stateVec, Engine.Multiply(k1, half));
            var k2 = new Vector<T>(ComputeDerivative(state2.ToArray(), NumOps.Add(time, half)));

            // state3 = state + half * k2
            var state3 = (Vector<T>)Engine.Add(stateVec, Engine.Multiply(k2, half));
            var k3 = new Vector<T>(ComputeDerivative(state3.ToArray(), NumOps.Add(time, half)));

            // state4 = state + dt * k3
            var state4 = (Vector<T>)Engine.Add(stateVec, Engine.Multiply(k3, dt));
            var k4 = new Vector<T>(ComputeDerivative(state4.ToArray(), NumOps.Add(time, dt)));

            // nextState = state + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
            var sum = (Vector<T>)Engine.Add(k1, Engine.Multiply(k2, two));
            sum = (Vector<T>)Engine.Add(sum, Engine.Multiply(k3, two));
            sum = (Vector<T>)Engine.Add(sum, k4);
            var nextState = (Vector<T>)Engine.Add(stateVec, Engine.Multiply(sum, sixth));
            return nextState.ToArray();
        }

        /// <summary>
        /// Makes a prediction using the UDE model.
        /// </summary>
        /// <param name="input">Input tensor with state and time.</param>
        /// <returns>Predicted derivative tensor.</returns>
        protected override Tensor<T> PredictCore(Tensor<T> input)
        {
            if (input.Rank != 2 || input.Shape[1] != _stateDim + 1)
            {
                throw new ArgumentException($"Expected input shape [batch, {_stateDim + 1}].");
            }

            bool wasTraining = IsTrainingMode;
            SetTrainingMode(false);

            try
            {
                Tensor<T> learned = Forward(input);
                var known = BuildKnownDynamicsTensor(input);
                return Engine.TensorAdd(known, learned);
            }
            finally
            {
                SetTrainingMode(wasTraining);
            }
        }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
        /// <summary>
        /// Performs a supervised training step against derivative targets.
        /// </summary>
        /// <param name="input">Input tensor with state and time.</param>
        /// <param name="expectedOutput">Expected derivative tensor.</param>
        /// <remarks>
        /// Uses standard backpropagation like all other neural networks.
        /// The network learns to predict the derivative (dx/dt) at each state.
        /// </remarks>
        protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
        {
            if (input.Rank != 2 || input.Shape[1] != _stateDim + 1)
            {
                throw new ArgumentException($"Expected input shape [batch, {_stateDim + 1}].");
            }

            if (expectedOutput == null)
            {
                throw new ArgumentNullException(nameof(expectedOutput));
            }

            if (expectedOutput.Rank != 2 || expectedOutput.Shape[0] != input.Shape[0] || expectedOutput.Shape[1] != _stateDim)
            {
                throw new ArgumentException($"Expected output shape [batch, {_stateDim}].", nameof(expectedOutput));
            }

            // The UDE is u' = f_known(u, t) + NN(u, t) (Rackauckas et al. 2020, Eq. 2), so the network fits the
            // part of the observed derivative the known physics leaves: target - f_known. It was trained on the
            // full target, so its prediction counted the known dynamics twice.
            var residualTarget = Engine.TensorSubtract(expectedOutput, BuildKnownDynamicsTensor(input));
            SetTrainingMode(true);
            try
            {
                TrainWithTape(input, residualTarget, _optimizer);
            }
            finally
            {
                SetTrainingMode(false);
            }

        return true;
    }

        /// <summary>
        /// Gets metadata about the UDE model.
        /// </summary>
        /// <returns>Model metadata.</returns>
        public override ModelMetadata<T> GetModelMetadata()
        {
            return new ModelMetadata<T>
            {
                AdditionalInfo = new Dictionary<string, object>
                {
                    { "StateDimension", _stateDim },
                    { "ParameterCount", GetParameterCount() }
                },
                ModelDataProvider = () => Serialize()
            };
        }

        /// <summary>
        /// Serializes UDE-specific data.
        /// </summary>
        /// <param name="writer">Binary writer.</param>


        /// <summary>
        /// Deserializes UDE-specific data.
        /// </summary>
        /// <param name="reader">Binary reader.</param>


        /// <summary>
        /// Indicates whether this model supports training.
        /// </summary>
        public override bool SupportsTraining => true;

        private void ValidateState(T[] state, string paramName)
        {
            if (state == null)
            {
                throw new ArgumentNullException(paramName);
            }

            if (state.Length != _stateDim)
            {
                throw new ArgumentException($"State length must be {_stateDim}.", paramName);
            }
        }

        private Tensor<T> BuildKnownDynamicsTensor(Tensor<T> input)
        {
            int batchSize = input.Shape[0];
            int width = _stateDim + 1;
            var rows = input.ToArray();
            var known = new T[batchSize * _stateDim];

            // The known physics is a caller delegate over one state, so it is called once per row.
            for (int i = 0; i < batchSize; i++)
            {
                var state = new T[_stateDim];
                Array.Copy(rows, i * width, state, 0, _stateDim);
                T[] knownPart = _knownDynamics(state, rows[i * width + _stateDim]);
                if (knownPart == null || knownPart.Length != _stateDim)
                {
                    throw new InvalidOperationException("Known dynamics must return a vector matching the state dimension.");
                }

                Array.Copy(knownPart, 0, known, i * _stateDim, _stateDim);
            }

            return new Tensor<T>(known, new[] { batchSize, _stateDim });
        }
    }
}


