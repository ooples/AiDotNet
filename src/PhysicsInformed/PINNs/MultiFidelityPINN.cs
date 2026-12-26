#pragma warning disable CS0649, CS0414, CS0169
using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.PhysicsInformed.Interfaces;
using AiDotNet.PhysicsInformed.Options;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.PhysicsInformed.PINNs;

/// <summary>
/// Multi-fidelity Physics-Informed Neural Network for combining data of different accuracy levels.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// For Beginners:
/// Multi-fidelity learning combines data from multiple sources with different accuracy levels:
///
/// Low-Fidelity Data (Cheap, Abundant):
/// - Coarse simulations
/// - Simplified physical models
/// - Fast but approximate calculations
/// - Example: 2D simulation of a 3D problem
///
/// High-Fidelity Data (Expensive, Scarce):
/// - Fine-mesh simulations
/// - Physical experiments
/// - High-accuracy calculations
/// - Example: Wind tunnel measurements
///
/// The Multi-Fidelity Approach:
/// 1. Train on abundant low-fidelity data to learn general trends
/// 2. Use scarce high-fidelity data to correct errors
/// 3. Learn the correlation between fidelity levels
/// 4. Enforce physics constraints at all fidelity levels
///
/// Mathematical Model (Meng and Karniadakis 2020, Eq. 6-7):
/// u_HF(x) = F_l(x, u_LF(x)) + F_nl(x, u_LF(x))
///
/// Where:
/// - u_LF(x): Low-fidelity network NN_L
/// - F_l: a linear network (no activation) that captures a linear cross-fidelity correlation
/// - F_nl: a nonlinear network (this model's own layers) for the nonlinear part
///
/// Both correlation networks read the coordinates AND the low-fidelity prediction, so the model
/// learns how the fidelities relate rather than an additive correction. The joint loss is
/// MSE_LF + MSE_HF + MSE_f (Eq. 8), with the PDE residual of the composite solution.
///
/// References:
/// - Meng, X., and Karniadakis, G.E. "A composite neural network that learns from
///   multi-fidelity data: Application to function approximation and inverse PDE problems"
///   Journal of Computational Physics, 2020.
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 2, outputSize: 1);
/// var pde = new HeatEquation&lt;float&gt;();
/// // No IBoundaryCondition implementation ships with the library: write your own with
/// // IsOnBoundary, ComputeBoundaryResidual and Name, then put instances in this array.
/// var bc = Array.Empty&lt;IBoundaryCondition&lt;float&gt;&gt;();
/// var mfPinn = new MultiFidelityPINN&lt;float&gt;(architecture, pde, bc);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Science)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.PhysicsInformed)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A composite neural network that learns from multi-fidelity data: Application to function approximation and inverse PDE problems", "https://doi.org/10.1016/j.jcp.2019.109020", Year = 2020, Authors = "Xuhui Meng, George Em Karniadakis")]
public partial class MultiFidelityPINN<T> : PhysicsInformedNeuralNetwork<T>
{
    private readonly MultiFidelityPINNOptions _options;

    /// <summary>
    /// The multi-fidelity solution u_HF(x) = F_l(x, u_LF(x)) + F_nl(x, u_LF(x)) (Meng and Karniadakis 2020).
    /// </summary>
    /// <remarks>
    /// Predict, GetSolution, the PDE residual and training all evaluate this. The correlation networks used to see
    /// only x and add a correction to u_LF; the paper's composite network feeds u_LF(x) to both of them, so the
    /// cross-fidelity correlation itself is learned. u_LF(x) stays on the gradient tape even while the low-fidelity
    /// network is frozen: the PDE derivatives of u_HF with respect to x pass through it (for u_LF(x) = x^2 the
    /// chain rule needs its 2x). Freezing excludes the low-fidelity parameters from the update instead (see
    /// <see cref="SelectTrainableParametersForTraining"/>); detaching the output dropped every derivative term
    /// through u_LF from the residual.
    /// </remarks>
    public override Tensor<T> Forward(Tensor<T> input)
    {
        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        bool singlePoint = input.Rank == 1;
        var rows = singlePoint ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        if (rows.Rank != 2)
        {
            throw new ArgumentException("Input must be [inputDim] or [batch, inputDim].", nameof(input));
        }

        var lowFidelity = _lowFidelityNetwork.Forward(rows);
        var correlationInput = Engine.TensorConcatenate(new[] { rows, lowFidelity }, 1);
        var output = Engine.TensorAdd(_linearCorrelation.Forward(correlationInput), base.Forward(correlationInput));
        return singlePoint ? Engine.Reshape(output, new[] { output.Shape[1] }) : output;
    }

    /// <inheritdoc />
    /// <remarks>While the low-fidelity network is frozen, joint training updates only the correlation networks: its
    /// parameters are left out of the step, although its output stays on the tape.</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (!_lowFidelityFrozen) return parameters;
        var frozen = new HashSet<Tensor<T>>(
            AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(_lowFidelityNetwork.Layers, -1),
            AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        return parameters.Where(parameter => !frozen.Contains(parameter)).ToList();
    }

    /// <summary>
    /// The linear correlation network F_l: one dense layer without activation over [x, u_LF(x)].
    /// </summary>
    private AiDotNet.NeuralNetworks.Layers.DenseLayer<T> _linearCorrelation;

    /// <inheritdoc/>
    /// <remarks>
    /// The multi-fidelity solution. The default walked only this network's own correction layers.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    private readonly PhysicsInformedNeuralNetwork<T> _lowFidelityNetwork;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _multiFidelityOptimizer;

    // Multi-fidelity configuration
    private readonly double _lowFidelityWeight;
    private readonly double _highFidelityWeight;
    private readonly double _correlationWeight;
    private readonly bool _freezeLowFidelityAfterPretraining;
    private bool _lowFidelityFrozen;

    // Caller-supplied training datasets. They are not model state - a reloaded model predicts
    // without them - so they are [Scratch]. As [Buffer] they were counted as parameters (handing
    // the model data changed its ParameterCount), and while unset they left the layout
    // FitDeferred, so every parameter read threw.
    [Scratch]
    private Tensor<T>? _lowFidelityInputs;
    [Scratch]
    private Tensor<T>? _lowFidelityOutputs;
    [Scratch]
    private Tensor<T>? _highFidelityInputs;
    [Scratch]
    private Tensor<T>? _highFidelityOutputs;

    /// <summary>
    /// Creates a Multi-Fidelity PINN with optional custom low-fidelity network.
    /// </summary>
    /// <param name="architecture">Network architecture for the high-fidelity/correlation network.</param>
    /// <param name="pdeSpecification">The PDE specification.</param>
    /// <param name="boundaryConditions">Boundary conditions.</param>
    /// <param name="initialCondition">Initial condition (optional).</param>
    /// <param name="lowFidelityNetwork">Custom low-fidelity network (null = create default).</param>
    /// <param name="optimizer">Optimizer (null = use Adam with default settings).</param>
    /// <param name="lowFidelityWeight">Weight for low-fidelity data loss (default: 1.0).</param>
    /// <param name="highFidelityWeight">Weight for high-fidelity data loss (default: 10.0 - higher because scarcer).</param>
    /// <param name="correlationWeight">Weight for fidelity correlation loss (default: 1.0).</param>
    /// <param name="pdeWeight">Weight for PDE residual loss (default: 1.0).</param>
    /// <param name="boundaryWeight">Weight for boundary condition loss (default: 1.0).</param>
    /// <param name="freezeLowFidelityAfterPretraining">Whether to freeze low-fidelity network after pretraining (default: true).</param>
    /// <remarks>
    /// For Beginners:
    /// The loss weights control the relative importance of each objective:
    ///
    /// - lowFidelityWeight: How much to fit the cheap/abundant data
    /// - highFidelityWeight: How much to fit the expensive/accurate data (usually higher)
    /// - correlationWeight: How strongly to enforce the fidelity relationship
    /// - pdeWeight: How much to enforce the physics equations
    ///
    /// Typical values:
    /// - More high-fidelity data: Lower highFidelityWeight
    /// - Very noisy low-fidelity data: Lower lowFidelityWeight
    /// - Strong physics constraints: Higher pdeWeight
    /// </remarks>
    public MultiFidelityPINN(
        NeuralNetworkArchitecture<T> architecture,
        IPDESpecification<T> pdeSpecification,
        IBoundaryCondition<T>[] boundaryConditions,
        IInitialCondition<T>? initialCondition = null,
        PhysicsInformedNeuralNetwork<T>? lowFidelityNetwork = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        MultiFidelityPINNOptions? options = null)
        : this(options ?? new MultiFidelityPINNOptions(), architecture, pdeSpecification,
               boundaryConditions, initialCondition, lowFidelityNetwork, optimizer)
    {
    }

    /// <summary>
    /// Initializes the model from an already-resolved options instance.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The base constructor now takes a PhysicsInformedNeuralNetworkOptions, which has to be built
    /// from these options before the base initializer runs. Options come first so this signature
    /// differs from the public one.
    /// </para>
    /// </remarks>
    private MultiFidelityPINN(
        MultiFidelityPINNOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IPDESpecification<T> pdeSpecification,
        IBoundaryCondition<T>[] boundaryConditions,
        IInitialCondition<T>? initialCondition,
        PhysicsInformedNeuralNetwork<T>? lowFidelityNetwork,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
        : base(architecture, pdeSpecification, boundaryConditions, initialCondition, optimizer,
               new PhysicsInformedNeuralNetworkOptions
               {
                   MaxGradNorm = options.MaxGradNorm,
                   NumCollocationPoints = options.NumCollocationPoints,
                   PdeWeight = options.PdeWeight,
                   BoundaryWeight = options.BoundaryWeight,
                   Seed = options.Seed,
               })
    {
        options.Validate();
        _options = options;
        Options = _options;

        _lowFidelityWeight = options.LowFidelityWeight;
        _highFidelityWeight = options.HighFidelityWeight;
        _correlationWeight = options.CorrelationWeight;
        _freezeLowFidelityAfterPretraining = options.FreezeLowFidelityAfterPretraining;
        _lowFidelityFrozen = false;
        using var _ = TensorArena.Suspend();
        int correlationInputDim = pdeSpecification.InputDimension + pdeSpecification.OutputDimension;
        _linearCorrelation = new AiDotNet.NeuralNetworks.Layers.DenseLayer<T>(
            pdeSpecification.OutputDimension,
            (IActivationFunction<T>)new AiDotNet.ActivationFunctions.IdentityActivation<T>());
        _linearCorrelation.ResolveFromShape(new[] { correlationInputDim });
        if (architecture.Layers is null || architecture.Layers.Count == 0)
        {
            ResolveLayerChainShapes(Layers, new[] { correlationInputDim });
        }

        // Create or use provided low-fidelity network
        if (lowFidelityNetwork != null)
        {
            _lowFidelityNetwork = lowFidelityNetwork;
        }
        else
        {
            // Create default low-fidelity network with smaller architecture
            var lfArchitecture = CreateLowFidelityArchitecture(architecture, pdeSpecification);
            var lowFidelityOptions = new PhysicsInformedNeuralNetworkOptions
            {
                MaxGradNorm = options.MaxGradNorm,
                NumCollocationPoints = options.NumCollocationPoints / 2, // Fewer for LF
                PdeWeight = 0.0,  // NN_L is a fit to the low-fidelity data (Meng and Karniadakis 2020, Sec. 2.2)
                BoundaryWeight = options.BoundaryWeight,
                Seed = options.Seed.HasValue ? unchecked(options.Seed.Value + 1) : null,
            };
            lowFidelityOptions.CopyMaxGradNormOriginFrom(options);
            _lowFidelityNetwork = new PhysicsInformedNeuralNetwork<T>(
                lfArchitecture, pdeSpecification, boundaryConditions, initialCondition, options: lowFidelityOptions);
            ResolveLayerChainShapes(_lowFidelityNetwork.Layers, new[] { pdeSpecification.InputDimension });
        }

        // Create optimizer for this network
        _multiFidelityOptimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
    }

    private static void ResolveLayerChainShapes(IList<ILayer<T>> layers, int[] inputShape)
    {
        int[] running = inputShape;
        foreach (var layer in layers)
        {
            if (layer is AiDotNet.NeuralNetworks.Layers.LayerBase<T> lb && !lb.IsShapeResolved)
            {
                lb.ResolveFromShape(running);
            }

            running = layer.GetOutputShape();
        }
    }

    /// <summary>
    /// Creates a smaller architecture for the low-fidelity network.
    /// </summary>
    private static NeuralNetworkArchitecture<T> CreateLowFidelityArchitecture(
        NeuralNetworkArchitecture<T> hfArchitecture,
        IPDESpecification<T> pdeSpec)
    {
        // Low-fidelity network uses a smaller smooth Tanh MLP (Meng and Karniadakis 2020, Sec. 2.2)
        var tanh = (IActivationFunction<T>)new AiDotNet.ActivationFunctions.TanhActivation<T>();
        var identity = (IActivationFunction<T>)new AiDotNet.ActivationFunctions.IdentityActivation<T>();
        const int hiddenWidth = 20;
        var layers = new List<ILayer<T>>
        {
            new AiDotNet.NeuralNetworks.Layers.DenseLayer<T>(hiddenWidth, tanh),
            new AiDotNet.NeuralNetworks.Layers.DenseLayer<T>(hiddenWidth, tanh),
            new AiDotNet.NeuralNetworks.Layers.DenseLayer<T>(pdeSpec.OutputDimension, identity),
        };

        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: pdeSpec.InputDimension,
            outputSize: pdeSpec.OutputDimension,
            layers: layers);
    }

    /// <summary>
    /// Sets the low-fidelity training data.
    /// </summary>
    /// <param name="inputs">Input coordinates [numSamples, inputDim].</param>
    /// <param name="outputs">Solution values [numSamples, outputDim].</param>
    public void SetLowFidelityData(Tensor<T> inputs, Tensor<T> outputs)
    {
        if (inputs.Shape[0] != outputs.Shape[0])
        {
            throw new ArgumentException("Input and output sample counts must match.");
        }

        _lowFidelityInputs = inputs;
        _lowFidelityOutputs = outputs;
    }

    /// <summary>
    /// Sets the high-fidelity training data.
    /// </summary>
    /// <param name="inputs">Input coordinates [numSamples, inputDim].</param>
    /// <param name="outputs">Solution values [numSamples, outputDim].</param>
    public void SetHighFidelityData(Tensor<T> inputs, Tensor<T> outputs)
    {
        if (inputs.Shape[0] != outputs.Shape[0])
        {
            throw new ArgumentException("Input and output sample counts must match.");
        }

        _highFidelityInputs = inputs;
        _highFidelityOutputs = outputs;
    }

    /// <summary>
    /// Solves the PDE using multi-fidelity training.
    /// </summary>
    /// <param name="epochs">Total number of training epochs.</param>
    /// <param name="pretrainingEpochs">Epochs to pretrain low-fidelity network (default: epochs/4).</param>
    /// <param name="learningRate">Learning rate for optimization.</param>
    /// <param name="verbose">Whether to print progress.</param>
    /// <param name="batchSize">Batch size for training.</param>
    /// <returns>Multi-fidelity training history with detailed metrics.</returns>
    /// <remarks>
    /// For Beginners:
    /// Multi-fidelity training proceeds in stages:
    ///
    /// Stage 1: Pretrain Low-Fidelity Network
    /// - Train only the low-fidelity network on low-fidelity data
    /// - Goal: Learn general trends from abundant cheap data
    ///
    /// Stage 2: Joint Training
    /// - Train both networks together
    /// - High-fidelity network learns to correct low-fidelity predictions
    /// - Correlation ensures consistency between fidelity levels
    ///
    /// Optional: Freeze Low-Fidelity
    /// - After pretraining, lock the low-fidelity network weights
    /// - Only train the correction/correlation part
    /// - Can improve stability
    /// </remarks>
    public MultiFidelityTrainingHistory<T> SolveMultiFidelity(
        int epochs = 10000,
        int? pretrainingEpochs = null,
        double learningRate = 0.001,
        bool verbose = true,
        int batchSize = 256)
    {
        int actualPretrainingEpochs = pretrainingEpochs ?? epochs / 4;
        var history = new MultiFidelityTrainingHistory<T>();

        if (_lowFidelityInputs == null || _lowFidelityOutputs == null)
        {
            throw new InvalidOperationException(
                "Low-fidelity data must be set before training. Call SetLowFidelityData first.");
        }

        // Capture validated non-null references
        var lfInputs = _lowFidelityInputs;
        var lfOutputs = _lowFidelityOutputs;

        // Stage 1: Pretrain low-fidelity network
        if (verbose)
        {
            System.Diagnostics.Trace.TraceInformation("MultiFidelityPINN stage 1: pretraining the low-fidelity network.");
        }

        // Train low-fidelity network using tape-based training
        var lfLosses = new List<T>();
        for (int epoch = 0; epoch < actualPretrainingEpochs; epoch++)
        {
            _lowFidelityNetwork.Train(lfInputs, lfOutputs);
            var lfPred = _lowFidelityNetwork.Predict(lfInputs);
            var lfLoss = LossFunction.CalculateLoss(lfPred.ToVector(), lfOutputs.ToVector());
            lfLosses.Add(lfLoss);
        }

        // Record pretraining in history
        foreach (var loss in lfLosses)
        {
            history.AddEpoch(loss, loss, NumOps.Zero, NumOps.Zero, NumOps.Zero);
        }

        // Optionally freeze low-fidelity network
        if (_freezeLowFidelityAfterPretraining)
        {
            _lowFidelityFrozen = true;
            if (verbose)
            {
                System.Diagnostics.Trace.TraceInformation("MultiFidelityPINN: low-fidelity network frozen.");
            }
        }

        // Stage 2: Joint training
        if (verbose)
        {
            System.Diagnostics.Trace.TraceInformation("MultiFidelityPINN stage 2: joint multi-fidelity training.");
        }

        // Configure optimizer
        var options = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = learningRate
        };
        _multiFidelityOptimizer = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, options);

        SetTrainingMode(true);
        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(true);
        }

        int remainingEpochs = epochs - actualPretrainingEpochs;

        try
        {
            for (int epoch = 0; epoch < remainingEpochs; epoch++)
            {
                // Train using tape-based training step
                Train(_highFidelityInputs ?? lfInputs, _highFidelityOutputs ?? lfOutputs);

                // Compute losses for monitoring
                var lfPred = _lowFidelityNetwork.Predict(lfInputs);
                T lowFidelityLoss = LossFunction.CalculateLoss(lfPred.ToVector(), lfOutputs.ToVector());

                T highFidelityLoss = NumOps.Zero;
                if (_highFidelityInputs is { } hfIn && _highFidelityOutputs is { } hfOut)
                {
                    var hfPred = Predict(hfIn);
                    highFidelityLoss = LossFunction.CalculateLoss(hfPred.ToVector(), hfOut.ToVector());
                }

                T totalLoss = RecordJointEpoch(history, lowFidelityLoss, highFidelityLoss);

                if (verbose && epoch % 100 == 0)
                {
                    System.Diagnostics.Trace.TraceInformation(
                        "MultiFidelityPINN epoch {0}/{1}: total loss {2}, low-fidelity loss {3}, high-fidelity loss {4}",
                        actualPretrainingEpochs + epoch, epochs, totalLoss, lowFidelityLoss, highFidelityLoss);
                }
            }
        }
        finally
        {
            foreach (var layer in Layers)
            {
                layer.SetTrainingMode(false);
            }

            SetTrainingMode(false);
        }

        return history;
    }

    /// <summary>
    /// Records one joint-training epoch: the total is the training objective of the step just taken (the weighted
    /// fidelity terms plus the physics term), and the physics term is the weighted PDE residual of the composite
    /// solution at the collocation points after that step. The correlation networks have no separate loss of their
    /// own. Returns the total.
    /// </summary>
    /// <remarks>
    /// The physics entry was a constant zero and the total left out the weights and the physics term, so a run with a
    /// nonzero residual reported no physics error. The residual is evaluated here, outside the training step, rather
    /// than read back from inside the objective, where a host read would be frozen into a compiled plan.
    /// </remarks>
    private T RecordJointEpoch(MultiFidelityTrainingHistory<T> history, T lowFidelityLoss, T highFidelityLoss)
    {
        T totalLoss = GetLastLoss();
        T physicsLoss = ComputePdeLossAt(CollocationPoints).GetFlat(0);
        history.AddEpoch(totalLoss, lowFidelityLoss, highFidelityLoss, NumOps.Zero, physicsLoss);
        return totalLoss;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The joint loss of Meng and Karniadakis (2020), Eq. 8: HighFidelityWeight * MSE_HF on the training data,
    /// plus LowFidelityWeight * MSE_LF on the low-fidelity data while the low-fidelity network is trained jointly
    /// (not frozen), plus the PDE residual of the composite solution at the collocation points.
    /// </remarks>
    protected override Tensor<T> ComputeTrainingLoss(Tensor<T> dataInputs, Tensor<T> dataTargets, Tensor<T> collocationPoints)
    {
        var loss = Engine.TensorMultiplyScalar(
            MeanSquaredError(Forward(dataInputs), dataTargets), NumOps.FromDouble(_highFidelityWeight));

        if (!_lowFidelityFrozen && _lowFidelityInputs is { } lfInputs && _lowFidelityOutputs is { } lfOutputs)
        {
            var lowFidelityLoss = MeanSquaredError(_lowFidelityNetwork.Forward(lfInputs), lfOutputs);
            loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(lowFidelityLoss, NumOps.FromDouble(_lowFidelityWeight)));
        }

        var outputs = PinnAutodiff<T>.Evaluate(Forward, collocationPoints, PdeDerivativeOrder, out var derivatives);
        return Engine.TensorAdd(loss, PhysicsLoss.ComputeTapePdeLoss(collocationPoints, outputs, derivatives));
    }

    private Tensor<T> MeanSquaredError(Tensor<T> prediction, Tensor<T> target)
    {
        var diff = Engine.TensorSubtract(prediction, target);
        var axes = Enumerable.Range(0, diff.Rank).ToArray();
        return Engine.ReduceMean(Engine.TensorMultiply(diff, diff), axes, keepDims: false);
    }

    /// <summary>
    /// Gets the high-fidelity prediction at a point.
    /// </summary>
    /// <param name="point">Input coordinates.</param>
    /// <returns>High-fidelity solution estimate.</returns>
    public Vector<T> GetHighFidelitySolution(Vector<T> point) => GetSolution(point);

    /// <summary>
    /// Gets the low-fidelity prediction at a point.
    /// </summary>
    /// <param name="point">Input coordinates.</param>
    /// <returns>Low-fidelity solution estimate.</returns>
    public Vector<T> GetLowFidelitySolution(Vector<T> point)
    {
        return _lowFidelityNetwork.GetSolution(point);
    }

    /// <summary>
    /// Gets the correction (difference between fidelity levels) at a point: u_HF(x) - u_LF(x).
    /// </summary>
    /// <param name="point">Input coordinates.</param>
    /// <returns>Fidelity correction values.</returns>
    public Vector<T> GetFidelityCorrection(Vector<T> point)
    {
        return (Vector<T>)Engine.Subtract(GetSolution(point), _lowFidelityNetwork.GetSolution(point));
    }

    /// <summary>
    /// Gets the low-fidelity network for external access.
    /// </summary>
    public PhysicsInformedNeuralNetwork<T> LowFidelityNetwork => _lowFidelityNetwork;

    /// <summary>
    /// Gets whether the low-fidelity network is frozen.
    /// </summary>
    public bool IsLowFidelityFrozen => _lowFidelityFrozen;

    /// <summary>
    /// Freezes or unfreezes the low-fidelity network.
    /// </summary>
    /// <param name="frozen">Whether to freeze the network.</param>
    public void SetLowFidelityFrozen(bool frozen)
    {
        _lowFidelityFrozen = frozen;
    }
}
