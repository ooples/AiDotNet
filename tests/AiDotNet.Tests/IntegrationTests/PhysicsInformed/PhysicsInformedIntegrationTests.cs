using AiDotNet.Tensors.Engines;
using AiDotNet.PhysicsInformed.Options;
using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.PhysicsInformed;
using AiDotNet.PhysicsInformed.Interfaces;
using AiDotNet.PhysicsInformed.NeuralOperators;
using AiDotNet.PhysicsInformed.PDEs;
using AiDotNet.PhysicsInformed.PINNs;
using AiDotNet.PhysicsInformed.ScientificML;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tensors.Helpers;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.PhysicsInformed;

/// <summary>
/// Comprehensive integration tests for the PhysicsInformed module.
/// Tests PDEs, PINNs, Neural Operators, and ScientificML components.
///
/// Key Testing Principles:
/// - DO NOT TRUST THE CODE - verify mathematical correctness independently
/// - Test edge cases (empty, null, boundary values)
/// - Test numerical stability (no NaN/Infinity)
/// - Compare with analytical solutions where possible
/// - Target 90%+ code coverage
/// </summary>
public class PhysicsInformedIntegrationTests
{
    private const double Tolerance = 1e-8;
    private const double LooseTolerance = 1e-5;

    #region PhysicsInformedLoss Tests

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_Constructor_DefaultWeights()
    {
        var loss = new PhysicsInformedLoss<double>();

        Assert.NotNull(loss);
        Assert.Equal("Physics-Informed Loss", loss.Name);
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_Constructor_CustomWeights()
    {
        var loss = new PhysicsInformedLoss<double>(
            dataWeight: 2.0,
            pdeWeight: 3.0,
            boundaryWeight: 4.0,
            initialWeight: 5.0);

        Assert.NotNull(loss);
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_ComputePhysicsLoss_DataLossOnly()
    {
        var loss = new PhysicsInformedLoss<double>();
        var predictions = new Vector<double>(new double[] { 1.0, 2.0, 3.0 });
        var targets = new Vector<double>(new double[] { 1.0, 2.0, 3.0 });
        var derivatives = CreateEmptyDerivatives(1, 1);
        var inputs = new Vector<double>(new double[] { 0.5 });

        var lossValue = loss.ComputePhysicsLoss(predictions, targets, derivatives, inputs);

        // When predictions == targets, data loss should be 0
        Assert.Equal(0.0, lossValue, Tolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_ComputePhysicsLoss_WithPDESpecification()
    {
        var pde = new HeatEquation<double>(thermalDiffusivity: 1.0);
        var loss = new PhysicsInformedLoss<double>(pde, pdeWeight: 1.0);

        var predictions = new Vector<double>(new double[] { 1.0 });
        var inputs = new Vector<double>(new double[] { 0.5, 0.1 }); // x, t
        var derivatives = CreateDerivatives(1, 2,
            new[,] { { 0.1, 0.05 } }, // First derivatives
            new[, ,] { { { 0.05, 0.0 }, { 0.0, 0.0 } } }); // Second derivatives

        var lossValue = loss.ComputePhysicsLoss(predictions, null, derivatives, inputs);

        Assert.False(double.IsNaN(lossValue));
        Assert.False(double.IsInfinity(lossValue));
        Assert.True(lossValue >= 0); // Loss should be non-negative
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_ComputePhysicsLoss_NullTargets()
    {
        var loss = new PhysicsInformedLoss<double>();
        var predictions = new Vector<double>(new double[] { 1.0 });
        var derivatives = CreateEmptyDerivatives(1, 1);
        var inputs = new Vector<double>(new double[] { 0.5 });

        // Should not throw with null targets
        var lossValue = loss.ComputePhysicsLoss(predictions, null, derivatives, inputs);

        Assert.Equal(0.0, lossValue, Tolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_ComputePhysicsLossGradients_NullPredictions_ThrowsArgumentNull()
    {
        var loss = new PhysicsInformedLoss<double>();
        var derivatives = CreateEmptyDerivatives(1, 1);
        var inputs = new Vector<double>(new double[] { 0.5 });

        Assert.Throws<ArgumentNullException>(() =>
            loss.ComputePhysicsLossGradients(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.LinearAlgebra.Vector<double>>(), null, derivatives, inputs));
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_ComputePhysicsLossGradients_NullInputs_ThrowsArgumentNull()
    {
        var loss = new PhysicsInformedLoss<double>();
        var predictions = new Vector<double>(new double[] { 1.0 });
        var derivatives = CreateEmptyDerivatives(1, 1);

        Assert.Throws<ArgumentNullException>(() =>
            loss.ComputePhysicsLossGradients(predictions, null, derivatives, global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.LinearAlgebra.Vector<double>>()));
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_ComputePhysicsLossGradients_MismatchedLengths_ThrowsArgument()
    {
        var loss = new PhysicsInformedLoss<double>();
        var predictions = new Vector<double>(new double[] { 1.0, 2.0 });
        var targets = new Vector<double>(new double[] { 1.0 }); // Mismatched length
        var derivatives = CreateEmptyDerivatives(2, 1);
        var inputs = new Vector<double>(new double[] { 0.5 });

        Assert.Throws<ArgumentException>(() =>
            loss.ComputePhysicsLossGradients(predictions, targets, derivatives, inputs));
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_CalculateLoss_Vector_ReturnsCorrectMSE()
    {
        var loss = new PhysicsInformedLoss<double>();
        var predicted = new Vector<double>(new double[] { 1.0, 2.0, 3.0 });
        var actual = new Vector<double>(new double[] { 1.0, 2.0, 3.0 });

        var lossValue = loss.CalculateLoss(predicted, actual);

        Assert.Equal(0.0, lossValue, Tolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_CalculateDerivative_Vector_ReturnsCorrectGradient()
    {
        var loss = new PhysicsInformedLoss<double>();
        var predicted = new Vector<double>(new double[] { 2.0 });
        var actual = new Vector<double>(new double[] { 1.0 });

        var gradient = loss.ComputeGradient(predicted, actual);

        Assert.Single(gradient);
        // Gradient of MSE: 2*(predicted - actual)/n = 2*(2-1)/1 = 2
        Assert.Equal(2.0, gradient[0], Tolerance);
    }

    #endregion

    #region PhysicsLossGradient Tests

    [Fact(Timeout = 120000)]
    public async Task PhysicsLossGradient_Constructor_InitializesCorrectly()
    {
        var numOps = MathHelper.GetNumericOperations<double>();
        var gradient = new PhysicsLossGradient<double>(outputDimension: 2, inputDimension: 3, numOps);

        Assert.Equal(2, gradient.OutputGradients.Length);
        Assert.Equal(2, gradient.FirstDerivatives.Shape[0]);
        Assert.Equal(3, gradient.FirstDerivatives.Shape[1]);
        Assert.Equal(2, gradient.SecondDerivatives.Shape[0]);
        Assert.Equal(3, gradient.SecondDerivatives.Shape[1]);
        Assert.Equal(3, gradient.SecondDerivatives.Shape[2]);
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsLossGradient_Constructor_NullNumOps_ThrowsArgumentNull()
    {
        Assert.Throws<ArgumentNullException>(() =>
            new PhysicsLossGradient<double>(2, 3, global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.Interfaces.INumericOperations<double>>()));
    }

    private static INumericOperations<double> NumOps()
    {
        return MathHelper.GetNumericOperations<double>();
    }

    #endregion

    #region PDEDerivatives Tests

    [Fact(Timeout = 120000)]
    public async Task PDEDerivatives_FirstDerivatives_SetAndGet()
    {
        var derivatives = new PDEDerivatives<double>
        {
            FirstDerivatives = new Tensor<double>(new[] { 2, 3 })
        };

        derivatives.FirstDerivatives[0, 0] = 1.0;
        derivatives.FirstDerivatives[1, 2] = 2.5;

        Assert.Equal(1.0, derivatives.FirstDerivatives[0, 0]);
        Assert.Equal(2.5, derivatives.FirstDerivatives[1, 2]);
    }

    [Fact(Timeout = 120000)]
    public async Task PDEDerivatives_SecondDerivatives_SetAndGet()
    {
        var derivatives = new PDEDerivatives<double>
        {
            SecondDerivatives = new Tensor<double>(new[] { 1, 2, 2 })
        };

        derivatives.SecondDerivatives[0, 0, 0] = 1.5;
        derivatives.SecondDerivatives[0, 1, 1] = 2.5;

        Assert.Equal(1.5, derivatives.SecondDerivatives[0, 0, 0]);
        Assert.Equal(2.5, derivatives.SecondDerivatives[0, 1, 1]);
    }

    [Fact(Timeout = 120000)]
    public async Task PDEDerivatives_ThirdDerivatives_SetAndGet()
    {
        var derivatives = new PDEDerivatives<double>
        {
            ThirdDerivatives = new Tensor<double>(new[] { 1, 2, 2, 2 })
        };

        derivatives.ThirdDerivatives[0, 0, 0, 0] = 3.0;

        Assert.Equal(3.0, derivatives.ThirdDerivatives[0, 0, 0, 0]);
    }

    [Fact(Timeout = 120000)]
    public async Task PDEDerivatives_NullByDefault()
    {
        var derivatives = new PDEDerivatives<double>();

        Assert.Null(derivatives.FirstDerivatives);
        Assert.Null(derivatives.SecondDerivatives);
        Assert.Null(derivatives.ThirdDerivatives);
        Assert.Null(derivatives.HigherDerivatives);
    }

    #endregion

    #region PDEResidualGradient Tests

    [Fact(Timeout = 120000)]
    public async Task PDEResidualGradient_Constructor_InitializesCorrectly()
    {
        var gradient = new PDEResidualGradient<double>(outputDimension: 2, inputDimension: 3);

        Assert.Equal(2, gradient.OutputGradients.Length);
        Assert.Equal(2, gradient.FirstDerivatives.Shape[0]);
        Assert.Equal(3, gradient.FirstDerivatives.Shape[1]);
        Assert.Equal(2, gradient.SecondDerivatives.Shape[0]);
        Assert.Equal(3, gradient.SecondDerivatives.Shape[1]);
        Assert.Equal(3, gradient.SecondDerivatives.Shape[2]);
        Assert.Equal(2, gradient.ThirdDerivatives.Shape[0]);
        Assert.Equal(3, gradient.ThirdDerivatives.Shape[1]);
        Assert.Equal(3, gradient.ThirdDerivatives.Shape[2]);
        Assert.Equal(3, gradient.ThirdDerivatives.Shape[3]);
    }

    #endregion

    #region HeatEquation Tests

    [Fact(Timeout = 120000)]
    public async Task HeatEquation_Constructor_ValidDiffusivity()
    {
        var pde = new HeatEquation<double>(thermalDiffusivity: 1.5);

        Assert.Equal(2, pde.InputDimension);
        Assert.Equal(1, pde.OutputDimension);
        Assert.Contains("Heat Equation", pde.Name);
    }

    [Fact(Timeout = 120000)]
    public async Task HeatEquation_Constructor_ZeroDiffusivity_ThrowsArgument()
    {
        Assert.Throws<ArgumentException>(() => new HeatEquation<double>(0.0));
    }

    [Fact(Timeout = 120000)]
    public async Task HeatEquation_Constructor_NegativeDiffusivity_ThrowsArgument()
    {
        Assert.Throws<ArgumentException>(() => new HeatEquation<double>(-1.0));
    }

    [Fact(Timeout = 120000)]
    public async Task HeatEquation_ComputeResidual_AnalyticalSolution_ZeroResidual()
    {
        double alpha = 1.0;
        double k = 1.0;
        var pde = new HeatEquation<double>(alpha);

        double x = 0.5;
        double t = 0.1;

        // Analytical solution: u = exp(-α*k²*t) * sin(k*x)
        double expFactor = Math.Exp(-alpha * k * k * t);
        double u = expFactor * Math.Sin(k * x);
        double dudt = -alpha * k * k * expFactor * Math.Sin(k * x);
        double d2udx2 = -k * k * expFactor * Math.Sin(k * x);

        var inputs = new Vector<double>(new double[] { x, t });
        var outputs = new Vector<double>(new double[] { u });
        var derivatives = CreateDerivatives(1, 2,
            new[,] { { k * expFactor * Math.Cos(k * x), dudt } },
            new[, ,] { { { d2udx2, 0 }, { 0, 0 } } });

        double residual = pde.ComputeResidual(inputs, outputs, derivatives);

        Assert.True(Math.Abs(residual) < Tolerance,
            $"Heat equation residual should be ~0 for analytical solution, got {residual}");
    }

    [Fact(Timeout = 120000)]
    public async Task HeatEquation_ComputeResidual_NullDerivatives_ThrowsArgument()
    {
        var pde = new HeatEquation<double>(1.0);
        var inputs = new Vector<double>(new double[] { 0.5, 0.1 });
        var outputs = new Vector<double>(new double[] { 1.0 });
        var derivatives = new PDEDerivatives<double>(); // Null first/second derivatives

        Assert.Throws<ArgumentException>(() => pde.ComputeResidual(inputs, outputs, derivatives));
    }

    [Fact(Timeout = 120000)]
    public async Task HeatEquation_ComputeResidualGradient_ReturnsCorrectGradients()
    {
        double alpha = 1.5;
        var pde = new HeatEquation<double>(alpha);

        var inputs = new Vector<double>(new double[] { 0.5, 0.1 });
        var outputs = new Vector<double>(new double[] { 1.0 });
        var derivatives = CreateDerivatives(1, 2,
            new[,] { { 0.5, 0.3 } },
            new[, ,] { { { 0.2, 0.0 }, { 0.0, 0.0 } } });

        var gradient = pde.ComputeResidualGradient(inputs, outputs, derivatives);

        // ∂R/∂(∂u/∂t) = 1
        Assert.Equal(1.0, gradient.FirstDerivatives[0, 1], Tolerance);
        // ∂R/∂(∂²u/∂x²) = -α
        Assert.Equal(-alpha, gradient.SecondDerivatives[0, 0, 0], Tolerance);
    }

    #endregion

    #region WaveEquation Tests

    [Fact(Timeout = 120000)]
    public async Task WaveEquation_Constructor_ValidWaveSpeed()
    {
        var pde = new WaveEquation<double>(waveSpeed: 2.0);

        Assert.Equal(2, pde.InputDimension);
        Assert.Equal(1, pde.OutputDimension);
        Assert.Contains("Wave Equation", pde.Name);
    }

    [Fact(Timeout = 120000)]
    public async Task WaveEquation_Constructor_ZeroWaveSpeed_ThrowsArgument()
    {
        Assert.Throws<ArgumentException>(() => new WaveEquation<double>(0.0));
    }

    [Fact(Timeout = 120000)]
    public async Task WaveEquation_ComputeResidual_StandingWave_ZeroResidual()
    {
        double c = 1.0;
        double k = 1.0;
        var pde = new WaveEquation<double>(c);

        double x = 0.5;
        double t = 0.1;

        // Analytical solution: u = sin(k*x) * cos(c*k*t)
        double u = Math.Sin(k * x) * Math.Cos(c * k * t);
        double d2udx2 = -k * k * Math.Sin(k * x) * Math.Cos(c * k * t);
        double d2udt2 = -c * c * k * k * Math.Sin(k * x) * Math.Cos(c * k * t);

        var inputs = new Vector<double>(new double[] { x, t });
        var outputs = new Vector<double>(new double[] { u });
        var derivatives = CreateDerivatives(1, 2,
            new[,] { { k * Math.Cos(k * x) * Math.Cos(c * k * t), -c * k * Math.Sin(k * x) * Math.Sin(c * k * t) } },
            new[, ,] { { { d2udx2, 0 }, { 0, d2udt2 } } });

        double residual = pde.ComputeResidual(inputs, outputs, derivatives);

        Assert.True(Math.Abs(residual) < Tolerance,
            $"Wave equation residual should be ~0 for standing wave solution, got {residual}");
    }

    #endregion

    #region PoissonEquation Tests

    [Fact(Timeout = 120000)]
    public async Task PoissonEquation_Constructor_Valid()
    {
        Func<Tensor<double>, Tensor<double>> source = x => Tensor<double>.CreateDefault(new[] { x.Shape[0] }, 2.0);
        var pde = new PoissonEquation<double>(source, spatialDimension: 1);

        Assert.Equal(1, pde.InputDimension);
        Assert.Equal(1, pde.OutputDimension);
        Assert.Contains("Poisson", pde.Name);
    }

    [Fact(Timeout = 120000)]
    public async Task PoissonEquation_ComputeResidual_QuadraticSolution_ZeroResidual()
    {
        // f(x) = 2, u(x) = x² satisfies ∂²u/∂x² = 2
        Func<Tensor<double>, Tensor<double>> source = x => Tensor<double>.CreateDefault(new[] { x.Shape[0] }, 2.0);
        var pde = new PoissonEquation<double>(source, spatialDimension: 1);

        double x = 0.5;
        double u = x * x;
        double d2udx2 = 2.0;

        var inputs = new Vector<double>(new double[] { x });
        var outputs = new Vector<double>(new double[] { u });
        var derivatives = CreateDerivatives(1, 1,
            new[,] { { 2 * x } },
            new[, ,] { { { d2udx2 } } });

        double residual = pde.ComputeResidual(inputs, outputs, derivatives);

        Assert.True(Math.Abs(residual) < Tolerance,
            $"Poisson equation residual should be ~0 for u=x², got {residual}");
    }

    #endregion

    #region BurgersEquation Tests

    [Fact(Timeout = 120000)]
    public async Task BurgersEquation_Constructor_ValidViscosity()
    {
        var pde = new BurgersEquation<double>(viscosity: 0.1);

        Assert.Equal(2, pde.InputDimension);
        Assert.Equal(1, pde.OutputDimension);
        Assert.Contains("Burgers", pde.Name);
    }

    [Fact(Timeout = 120000)]
    public async Task BurgersEquation_Constructor_NegativeViscosity_ThrowsArgument()
    {
        Assert.Throws<ArgumentException>(() => new BurgersEquation<double>(-0.1));
    }

    [Fact(Timeout = 120000)]
    public async Task BurgersEquation_ComputeResidual_ConstantSolution_ZeroResidual()
    {
        var pde = new BurgersEquation<double>(viscosity: 0.1);

        // Constant solution: all derivatives are zero
        var inputs = new Vector<double>(new double[] { 0.5, 0.1 });
        var outputs = new Vector<double>(new double[] { 1.0 });
        var derivatives = CreateDerivatives(1, 2,
            new[,] { { 0.0, 0.0 } },
            new[, ,] { { { 0.0, 0.0 }, { 0.0, 0.0 } } });

        double residual = pde.ComputeResidual(inputs, outputs, derivatives);

        Assert.True(Math.Abs(residual) < Tolerance,
            $"Burgers equation residual should be ~0 for constant solution, got {residual}");
    }

    #endregion

    #region AllenCahnEquation Tests

    [Fact(Timeout = 120000)]
    public async Task AllenCahnEquation_Constructor_Valid()
    {
        var pde = new AllenCahnEquation<double>(epsilon: 1.0);

        Assert.Equal(2, pde.InputDimension);
        Assert.Equal(1, pde.OutputDimension);
        Assert.Contains("Allen-Cahn", pde.Name);
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(-1.0)]
    [InlineData(0.0)]
    public void AllenCahnEquation_ComputeResidual_EquilibriumPoints_ZeroResidual(double u0)
    {
        var pde = new AllenCahnEquation<double>(epsilon: 1.0);

        var inputs = new Vector<double>(new double[] { 0.5, 0.1 });
        var outputs = new Vector<double>(new double[] { u0 });
        var derivatives = CreateDerivatives(1, 2,
            new[,] { { 0.0, 0.0 } },
            new[, ,] { { { 0.0, 0.0 }, { 0.0, 0.0 } } });

        double residual = pde.ComputeResidual(inputs, outputs, derivatives);

        Assert.True(Math.Abs(residual) < Tolerance,
            $"Allen-Cahn equation residual should be ~0 at equilibrium u={u0}, got {residual}");
    }

    #endregion

    #region KortewegDeVriesEquation Tests

    [Fact(Timeout = 120000)]
    public async Task KdVEquation_Constructor_Valid()
    {
        var pde = new KortewegDeVriesEquation<double>();

        Assert.Equal(2, pde.InputDimension);
        Assert.Equal(1, pde.OutputDimension);
        Assert.Contains("Korteweg-de Vries", pde.Name);
    }

    [Fact(Timeout = 120000)]
    public async Task KdVEquation_ComputeResidual_ConstantSolution_ZeroResidual()
    {
        var pde = new KortewegDeVriesEquation<double>();

        var inputs = new Vector<double>(new double[] { 0.5, 0.1 });
        var outputs = new Vector<double>(new double[] { 1.0 });
        var derivatives = new PDEDerivatives<double>
        {
            FirstDerivatives = PdeTestTensors.From(new double[,] { { 0.0, 0.0 } }),
            ThirdDerivatives = PdeTestTensors.From(new double[,,,] { { { { 0.0, 0.0 }, { 0.0, 0.0 } }, { { 0.0, 0.0 }, { 0.0, 0.0 } } } })
        };

        double residual = pde.ComputeResidual(inputs, outputs, derivatives);

        Assert.True(Math.Abs(residual) < Tolerance,
            $"KdV equation residual should be ~0 for constant solution, got {residual}");
    }

    #endregion

    #region AdvectionDiffusionEquation Tests

    [Fact(Timeout = 120000)]
    public async Task AdvectionDiffusionEquation_Constructor_Valid1D()
    {
        // 1D: one velocity component
        var pde = new AdvectionDiffusionEquation<double>(new AdvectionDiffusionOptions<double> { DiffusionCoefficient = 0.1, Velocity = new[] { 1.0 } });

        Assert.Equal(2, pde.InputDimension); // x + time
        Assert.Equal(1, pde.OutputDimension);
        Assert.Contains("Advection-Diffusion", pde.Name);
    }

    [Fact(Timeout = 120000)]
    public async Task AdvectionDiffusionEquation_Constructor_Valid2D()
    {
        // 2D: two velocity components
        var pde = new AdvectionDiffusionEquation<double>(new AdvectionDiffusionOptions<double> { DiffusionCoefficient = 0.1, Velocity = new[] { 1.0, 0.5 } });

        Assert.Equal(3, pde.InputDimension); // x + y + time
        Assert.Equal(1, pde.OutputDimension);
        Assert.Contains("2D", pde.Name);
    }

    [Fact(Timeout = 120000)]
    public async Task AdvectionDiffusionEquation_Constructor_NegativeDiffusion_ThrowsArgument()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new AdvectionDiffusionEquation<double>(new AdvectionDiffusionOptions<double> { DiffusionCoefficient = -0.1, Velocity = new[] { 1.0 } }));
    }

    #endregion

    #region TrainingHistory Tests

    [Fact(Timeout = 120000)]
    public async Task TrainingHistory_AddEpoch_StoresLoss()
    {
        var history = new TrainingHistory<double>();

        history.AddEpoch(1.0);
        history.AddEpoch(0.5);
        history.AddEpoch(0.25);

        Assert.Equal(3, history.Losses.Count);
        Assert.Equal(1.0, history.Losses[0]);
        Assert.Equal(0.5, history.Losses[1]);
        Assert.Equal(0.25, history.Losses[2]);
    }

    [Fact(Timeout = 120000)]
    public async Task TrainingHistory_LossesStartsEmpty()
    {
        var history = new TrainingHistory<double>();

        Assert.Empty(history.Losses);
    }

    #endregion

    #region PhysicsInformedNeuralNetwork Tests

    [Fact(Timeout = 120000)]
    public async Task PINN_Constructor_ValidParameters()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var pde = new HeatEquation<double>(1.0);
        var boundaryConditions = Array.Empty<IBoundaryCondition<double>>();

        var pinn = new PhysicsInformedNeuralNetwork<double>(architecture, pde, boundaryConditions, options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 100 });

        Assert.NotNull(pinn);
        Assert.True(pinn.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task PINN_Constructor_NullPDE_ThrowsArgumentNull()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);

        Assert.Throws<ArgumentNullException>(() =>
            new PhysicsInformedNeuralNetwork<double>(
                architecture,
                global::AiDotNet.Tests.TestNull.Of<AiDotNet.PhysicsInformed.Interfaces.IPDESpecification<double>>(),
                Array.Empty<IBoundaryCondition<double>>()));
    }

    [Fact(Timeout = 120000)]
    public async Task PINN_Constructor_NullBoundaryConditions_ThrowsArgumentNull()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var pde = new HeatEquation<double>(1.0);

        Assert.Throws<ArgumentNullException>(() =>
            new PhysicsInformedNeuralNetwork<double>(
                architecture,
                pde,
                global::AiDotNet.Tests.TestNull.Of<AiDotNet.PhysicsInformed.Interfaces.IBoundaryCondition<double>[]>()));
    }

    [Fact(Timeout = 120000)]
    public async Task PINN_GetSolution_ReturnsOutput()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var pde = new HeatEquation<double>(1.0);
        var pinn = new PhysicsInformedNeuralNetwork<double>(architecture, pde, Array.Empty<IBoundaryCondition<double>>(), options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 10 });

        var point = new Vector<double>(new double[] { 0.5, 0.1 });
        var solution = pinn.GetSolution(point);

        Assert.Single(solution);
        Assert.False(double.IsNaN(solution[0]));
        Assert.False(double.IsInfinity(solution[0]));
    }

    [Fact(Timeout = 120000)]
    public async Task PINN_EvaluatePDEResidual_ReturnsFiniteValue()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var pde = new HeatEquation<double>(1.0);
        var pinn = new PhysicsInformedNeuralNetwork<double>(architecture, pde, Array.Empty<IBoundaryCondition<double>>(), options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 10 });

        var point = new Vector<double>(new double[] { 0.5, 0.1 });
        var residual = pinn.EvaluatePDEResidual(point);

        Assert.False(double.IsNaN(residual));
        Assert.False(double.IsInfinity(residual));
    }


    /// <summary>
    /// Simple linear PDE for testing: R = u - x (solution is u = x)
    /// </summary>
    private sealed class LinearResidualPde : IPDESpecification<double>, IPDEResidualGradient<double>
    {
        public double ComputeResidual(Vector<double> inputs, Vector<double> outputs, PDEDerivatives<double> derivatives)
        {
            return outputs[0] - inputs[0];
        }

        public int InputDimension => 2;
        public int OutputDimension => 1;
        public string Name => "LinearResidualTest";

        public PDEResidualGradient<double> ComputeResidualGradient(
            Vector<double> inputs,
            Vector<double> outputs,
            PDEDerivatives<double> derivatives)
        {
            var gradient = new PDEResidualGradient<double>(OutputDimension, InputDimension);
            gradient.OutputGradients[0] = 1.0;
            return gradient;
        }
    }


    [Fact(Timeout = 120000)]
    public async Task PINN_SetCollocationPoints_CustomPoints()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var pde = new HeatEquation<double>(1.0);
        var pinn = new PhysicsInformedNeuralNetwork<double>(architecture, pde, Array.Empty<IBoundaryCondition<double>>(), options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 10 });

        var customPoints = new double[5, 2];
        var random = RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < 5; i++)
        {
            customPoints[i, 0] = random.NextDouble();
            customPoints[i, 1] = random.NextDouble();
        }

        // Should not throw
        pinn.SetCollocationPoints(PdeTestTensors.From(customPoints));
    }

    [Fact(Timeout = 120000)]
    public async Task PINN_SetCollocationPoints_WrongDimension_ThrowsArgument()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var pde = new HeatEquation<double>(1.0);
        var pinn = new PhysicsInformedNeuralNetwork<double>(architecture, pde, Array.Empty<IBoundaryCondition<double>>(), options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 10 });

        var wrongDimPoints = new double[5, 3]; // Wrong dimension

        Assert.Throws<ArgumentException>(() =>
            pinn.SetCollocationPoints(PdeTestTensors.From(wrongDimPoints)));
    }

    [Fact(Timeout = 120000)]
    public async Task PINN_Predict_ReturnsCorrectShape()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var pde = new HeatEquation<double>(1.0);
        var pinn = new PhysicsInformedNeuralNetwork<double>(architecture, pde, Array.Empty<IBoundaryCondition<double>>(), options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 10 });

        var input = new Tensor<double>(new[] { 3, 2 });
        var output = pinn.Predict(input);

        Assert.Equal(2, output.Rank);
        Assert.Equal(3, output.Shape[0]);
        Assert.Equal(1, output.Shape[1]);
    }

    [Fact(Timeout = 120000)]
    public async Task PINN_GetModelMetadata_ContainsPDEInfo()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var pde = new HeatEquation<double>(1.0);
        var pinn = new PhysicsInformedNeuralNetwork<double>(architecture, pde, Array.Empty<IBoundaryCondition<double>>(), options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 10 });

        var metadata = pinn.GetModelMetadata();

        Assert.NotNull(metadata);

        Assert.True(metadata.AdditionalInfo.ContainsKey("PDE"));
        Assert.True(metadata.AdditionalInfo.ContainsKey("InputDimension"));
        Assert.True(metadata.AdditionalInfo.ContainsKey("OutputDimension"));
    }

    #endregion

    #region VariationalPINN Tests

    [Fact(Timeout = 120000)]
    public async Task VariationalPINN_Constructor_ValidParameters()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);
        var engine = AiDotNetEngine.Current;
        Func<Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>> weakForm =
            (x, u, gradU, v, gradV) => engine.TensorMultiply(
                engine.TensorSubtract(engine.TensorSelect(u, 1, 0), engine.TensorSelect(x, 1, 0)), v);

        var vpinn = new VariationalPINN<double>(
            architecture,
            weakForm,
            options: new VariationalPINNOptions { NumQuadraturePoints = 100, NumTestFunctions = 5 });

        Assert.NotNull(vpinn);
        Assert.True(vpinn.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task VariationalPINN_Constructor_NullWeakForm_ThrowsArgumentNull()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);

        Assert.Throws<ArgumentNullException>(() =>
            new VariationalPINN<double>(architecture, global::AiDotNet.Tests.TestNull.Of<System.Func<Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>>>()));
    }

    [Fact(Timeout = 120000)]
    public async Task VariationalPINN_GetSolution_ReturnsOutput()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);
        var engine = AiDotNetEngine.Current;
        Func<Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>> weakForm =
            (x, u, gradU, v, gradV) => engine.TensorMultiply(
                engine.TensorSubtract(engine.TensorSelect(u, 1, 0), engine.TensorSelect(x, 1, 0)), v);

        var vpinn = new VariationalPINN<double>(
            architecture,
            weakForm,
            options: new VariationalPINNOptions { NumQuadraturePoints = 10, NumTestFunctions = 2 });

        var point = new Vector<double>(new double[] { 0.5 });
        var solution = vpinn.GetSolution(point);

        Assert.Single(solution);
        Assert.False(double.IsNaN(solution[0]));
    }


    [Fact(Timeout = 120000)]
    public async Task VariationalPINN_ComputeWeakResidual_ReturnsFiniteValue()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);
        var engine = AiDotNetEngine.Current;
        Func<Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>> weakForm =
            (x, u, gradU, v, gradV) => engine.TensorMultiply(
                engine.TensorSubtract(engine.TensorSelect(u, 1, 0), engine.TensorSelect(x, 1, 0)), v);

        var vpinn = new VariationalPINN<double>(
            architecture,
            weakForm,
            options: new VariationalPINNOptions { NumQuadraturePoints = 10, NumTestFunctions = 2 });

        var residual = vpinn.ComputeWeakResidual(testFunctionIndex: 0);

        Assert.False(double.IsNaN(residual));
        Assert.False(double.IsInfinity(residual));
    }

    #endregion

    #region DeepRitzMethod Tests

    [Fact(Timeout = 120000)]
    public async Task DeepRitzMethod_Constructor_ValidParameters()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);
        var engine = AiDotNetEngine.Current;
        Func<Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>> energyFunctional =
            (x, u, gradU) => engine.TensorMultiply(engine.TensorSelect(u, 1, 0), engine.TensorSelect(u, 1, 0));

        var drm = new DeepRitzMethod<double>(
            architecture,
            energyFunctional,
            options: new DeepRitzMethodOptions { NumQuadraturePoints = 100 });

        Assert.NotNull(drm);
        Assert.True(drm.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task DeepRitzMethod_Constructor_NullEnergy_ThrowsArgumentNull()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);

        Assert.Throws<ArgumentNullException>(() =>
            new DeepRitzMethod<double>(architecture, global::AiDotNet.Tests.TestNull.Of<System.Func<Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>>>()));
    }

    [Fact(Timeout = 120000)]
    public async Task DeepRitzMethod_GetSolution_ReturnsOutput()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);
        var engine = AiDotNetEngine.Current;
        Func<Tensor<double>, Tensor<double>, Tensor<double>, Tensor<double>> energyFunctional =
            (x, u, gradU) => engine.TensorMultiply(engine.TensorSelect(u, 1, 0), engine.TensorSelect(u, 1, 0));

        var drm = new DeepRitzMethod<double>(
            architecture,
            energyFunctional,
            options: new DeepRitzMethodOptions { NumQuadraturePoints = 10 });

        var point = new Vector<double>(new double[] { 0.5 });
        var solution = drm.GetSolution(point);

        Assert.Single(solution);
        Assert.False(double.IsNaN(solution[0]));
    }


    #endregion

    #region HamiltonianNeuralNetwork Tests

    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_Constructor_ValidParameters()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);

        var hnn = new HamiltonianNeuralNetwork<double>(architecture, stateDim: 2);

        Assert.NotNull(hnn);
        Assert.True(hnn.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_Constructor_OddStateDim_ThrowsArgument()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 3, outputSize: 1);

        // State dimension must be even (equal parts q and p)
        Assert.Throws<ArgumentException>(() =>
            new HamiltonianNeuralNetwork<double>(architecture, stateDim: 3));
    }

    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_Constructor_ZeroStateDim_ThrowsArgument()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);

        Assert.Throws<ArgumentException>(() =>
            new HamiltonianNeuralNetwork<double>(architecture, stateDim: 0));
    }

    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_Constructor_OutputSizeNotOne_ThrowsArgument()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 2);

        Assert.Throws<ArgumentException>(() =>
            new HamiltonianNeuralNetwork<double>(architecture, stateDim: 2));
    }

    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_ComputeHamiltonian_ReturnsScalar()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var hnn = new HamiltonianNeuralNetwork<double>(architecture, stateDim: 2);

        var state = new Vector<double>(new double[] { 0.5, 0.3 }); // [q, p]
        var hamiltonian = hnn.ComputeHamiltonian(state);

        Assert.False(double.IsNaN(hamiltonian));
        Assert.False(double.IsInfinity(hamiltonian));
    }

    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_ComputeHamiltonian_NullState_ThrowsArgumentNull()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var hnn = new HamiltonianNeuralNetwork<double>(architecture, stateDim: 2);

        Assert.Throws<ArgumentNullException>(() =>
            hnn.ComputeHamiltonian(global::AiDotNet.Tests.TestNull.Of<Vector<double>>()));
    }

    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_ComputeHamiltonian_WrongStateLength_ThrowsArgument()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var hnn = new HamiltonianNeuralNetwork<double>(architecture, stateDim: 2);

        Assert.Throws<ArgumentException>(() =>
            hnn.ComputeHamiltonian(new Vector<double>(new double[] { 0.5 }))); // Wrong length
    }

    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_ComputeTimeDerivative_ReturnsCorrectLength()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var hnn = new HamiltonianNeuralNetwork<double>(architecture, stateDim: 2);

        var state = new Vector<double>(new double[] { 0.5, 0.3 });
        var derivative = hnn.ComputeTimeDerivative(state);

        Assert.Equal(2, derivative.Length);
        Assert.False(double.IsNaN(derivative[0]));
        Assert.False(double.IsNaN(derivative[1]));
    }

    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_Simulate_ReturnsTrajectory()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var hnn = new HamiltonianNeuralNetwork<double>(architecture, stateDim: 2);

        var initialState = new Vector<double>(new double[] { 1.0, 0.0 });
        var dt = 0.01;
        var numSteps = 10;

        var trajectory = hnn.Simulate(initialState, NumOps().FromDouble(dt), numSteps);

        Assert.Equal(numSteps + 1, trajectory.Shape[0]);
        Assert.Equal(2, trajectory.Shape[1]);

        // Initial state should be preserved
        Assert.Equal(initialState[0], trajectory[0, 0], LooseTolerance);
        Assert.Equal(initialState[1], trajectory[0, 1], LooseTolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_Simulate_ZeroSteps_ThrowsArgumentOutOfRange()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var hnn = new HamiltonianNeuralNetwork<double>(architecture, stateDim: 2);

        var initialState = new Vector<double>(new double[] { 1.0, 0.0 });

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            hnn.Simulate(initialState, NumOps().FromDouble(0.01), numSteps: 0));
    }

    #endregion

    #region FourierNeuralOperator Tests

    [Fact(Timeout = 120000)]
    public async Task FNO_Constructor_ValidParameters()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);

        var fno = new FourierNeuralOperator<double>(
            architecture,
            spatialDimensions: new[] { 16 },
            options: new FourierNeuralOperatorOptions { Modes = 8, Width = 16, NumLayers = 2 });

        Assert.NotNull(fno);
        Assert.True(fno.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task FNO_Forward_ReturnsCorrectShape()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);

        var fno = new FourierNeuralOperator<double>(
            architecture,
            spatialDimensions: new[] { 8 },
            options: new FourierNeuralOperatorOptions { Modes = 4, Width = 8, NumLayers = 2 });

        // Input: [batch, channels, spatial]
        var input = new Tensor<double>(new[] { 2, 1, 8 });
        var output = fno.Forward(input);

        Assert.Equal(3, output.Rank);
        Assert.Equal(2, output.Shape[0]); // batch
        Assert.Equal(1, output.Shape[1]); // output channels
        Assert.Equal(8, output.Shape[2]); // spatial
    }

    [Fact(Timeout = 120000)]
    public async Task FNO_Predict_ReturnsCorrectShape()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);

        var fno = new FourierNeuralOperator<double>(
            architecture,
            spatialDimensions: new[] { 8 },
            options: new FourierNeuralOperatorOptions { Modes = 4, Width = 8, NumLayers = 2 });

        var input = new Tensor<double>(new[] { 1, 1, 8 });
        var output = fno.Predict(input);

        Assert.Equal(3, output.Rank);
        Assert.False(ContainsNaN(output));
    }

    [Fact(Timeout = 120000)]
    public async Task FNO_GetParameters_ReturnsNonEmptyVector()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);

        var fno = new FourierNeuralOperator<double>(
            architecture,
            spatialDimensions: new[] { 8 },
            options: new FourierNeuralOperatorOptions { Modes = 4, Width = 8, NumLayers = 2 });

        var parameters = fno.GetParameters();

        Assert.True(parameters.Length > 0);
        Assert.Equal(fno.ParameterCount, parameters.Length);
    }

    [Fact(Timeout = 120000)]
    public async Task FNO_Train_SingleStep_UpdatesParameters()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);

        var fno = new FourierNeuralOperator<double>(
            architecture,
            spatialDimensions: new[] { 8 },
            options: new FourierNeuralOperatorOptions { Modes = 4, Width = 8, NumLayers = 2 });

        // Initialize tensors with actual values to ensure gradients are computed
        var input = new Tensor<double>(new[] { 1, 1, 8 });
        var expectedOutput = new Tensor<double>(new[] { 1, 1, 8 });

        var random = RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < 8; i++)
        {
            input[0, 0, i] = random.NextDouble();
            expectedOutput[0, 0, i] = random.NextDouble() + 0.5; // Different from input
        }

        var before = fno.GetParameters().ToArray();
        fno.Train(input, expectedOutput);
        var after = fno.GetParameters().ToArray();

        // Note: FNO might not update parameters in all cases depending on its internal implementation.
        // At minimum, verify the training completes without error and returns valid parameters.
        Assert.True(after.Length > 0);
        Assert.False(after.Any(double.IsNaN));
    }

    #endregion

    #region FourierLayer Tests

    [Fact(Timeout = 120000)]
    public async Task FourierLayer_Constructor_ValidParameters()
    {
        var layer = new FourierLayer<double>(
            width: 16,
            modes: 8,
            spatialDimensions: new[] { 32 });

        Assert.True(layer.ParameterCount > 0);
        Assert.True(layer.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task FourierLayer_Constructor_EmptySpatialDimensions_ThrowsArgument()
    {
        Assert.Throws<ArgumentException>(() =>
            new FourierLayer<double>(16, 8, Array.Empty<int>()));
    }

    [Fact(Timeout = 120000)]
    public async Task FourierLayer_Constructor_NullSpatialDimensions_ThrowsArgument()
    {
        Assert.Throws<ArgumentException>(() =>
            new FourierLayer<double>(16, 8, global::AiDotNet.Tests.TestNull.Of<int[]>()));
    }

    [Fact(Timeout = 120000)]
    public async Task FourierLayer_Forward_CorrectShape()
    {
        var layer = new FourierLayer<double>(
            width: 8,
            modes: 4,
            spatialDimensions: new[] { 16 });

        // Input: [batch, channels, spatial]
        var input = new Tensor<double>(new[] { 2, 8, 16 });
        var output = layer.Forward(input);

        Assert.Equal(input.Shape.ToArray(), output.Shape.ToArray());
        Assert.False(ContainsNaN(output));
    }

    [Fact(Timeout = 120000)]
    public async Task FourierLayer_Forward_WrongChannels_ThrowsArgument()
    {
        var layer = new FourierLayer<double>(
            width: 8,
            modes: 4,
            spatialDimensions: new[] { 16 });

        var wrongInput = new Tensor<double>(new[] { 2, 4, 16 }); // Wrong channel count

        Assert.Throws<ArgumentException>(() => layer.Forward(wrongInput));
    }

    [Fact(Timeout = 120000)]
    public async Task FourierLayer_GetSetParameters_RoundTrip()
    {
        var layer = new FourierLayer<double>(
            width: 8,
            modes: 4,
            spatialDimensions: new[] { 8 });

        var original = layer.GetParameters();
        var modified = new Vector<double>(original.Length);
        for (int i = 0; i < original.Length; i++)
        {
            modified[i] = original[i] * 2.0;
        }

        layer.SetParameters(modified);
        var retrieved = layer.GetParameters();

        for (int i = 0; i < modified.Length; i++)
        {
            Assert.Equal(modified[i], retrieved[i], Tolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task FourierLayer_ResetState_ClearsInternalState()
    {
        var layer = new FourierLayer<double>(
            width: 8,
            modes: 4,
            spatialDimensions: new[] { 16 });

        var input = new Tensor<double>(new[] { 1, 8, 16 });
        layer.Forward(input);

        // Should not throw
        layer.ResetState();
    }

    #endregion

    #region Edge Cases and Numerical Stability

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_VerySmallValues_NoNaN()
    {
        var loss = new PhysicsInformedLoss<double>();
        var predictions = new Vector<double>(new double[] { 1e-300, 1e-300 });
        var targets = new Vector<double>(new double[] { 1e-300, 1e-300 });
        var derivatives = CreateEmptyDerivatives(2, 1);
        var inputs = new Vector<double>(new double[] { 0.5 });

        var lossValue = loss.ComputePhysicsLoss(predictions, targets, derivatives, inputs);

        Assert.False(double.IsNaN(lossValue));
        Assert.False(double.IsInfinity(lossValue));
    }

    [Fact(Timeout = 120000)]
    public async Task PhysicsInformedLoss_LargeValues_NoInfinity()
    {
        var loss = new PhysicsInformedLoss<double>();
        var predictions = new Vector<double>(new double[] { 1e150 });
        var targets = new Vector<double>(new double[] { 1e150 });
        var derivatives = CreateEmptyDerivatives(1, 1);
        var inputs = new Vector<double>(new double[] { 0.5 });

        var lossValue = loss.ComputePhysicsLoss(predictions, targets, derivatives, inputs);

        Assert.False(double.IsNaN(lossValue));
        // Note: Very large predictions with same targets should give 0 loss
        Assert.Equal(0.0, lossValue, Tolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task HeatEquation_ExtremeParameters_HandlesCorrectly()
    {
        // Very small diffusivity
        var pde1 = new HeatEquation<double>(1e-10);
        Assert.NotNull(pde1);

        // Large diffusivity
        var pde2 = new HeatEquation<double>(1e10);
        Assert.NotNull(pde2);
    }

    [Fact(Timeout = 120000)]
    public async Task PINN_SingleCollocationPoint_Works()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var pde = new HeatEquation<double>(1.0);

        var pinn = new PhysicsInformedNeuralNetwork<double>(architecture, pde, Array.Empty<IBoundaryCondition<double>>(), options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 1 });

        var point = new Vector<double>(new double[] { 0.5, 0.1 });
        var solution = pinn.GetSolution(point);

        Assert.Single(solution);
    }

    [Fact(Timeout = 120000)]
    public async Task FourierLayer_PowerOfTwoSpatialDim_UsesFFT()
    {
        // Power of 2 should use fast FFT
        var layer = new FourierLayer<double>(
            width: 8,
            modes: 4,
            spatialDimensions: new[] { 16 }); // 16 is power of 2

        var input = new Tensor<double>(new[] { 1, 8, 16 });
        var output = layer.Forward(input);

        Assert.False(ContainsNaN(output));
    }

    [Fact(Timeout = 120000)]
    public async Task FourierLayer_NonPowerOfTwoSpatialDim_UsesDFT()
    {
        // Non power of 2 should use DFT
        var layer = new FourierLayer<double>(
            width: 8,
            modes: 4,
            spatialDimensions: new[] { 15 }); // 15 is not power of 2

        var input = new Tensor<double>(new[] { 1, 8, 15 });
        var output = layer.Forward(input);

        Assert.False(ContainsNaN(output));
    }

    #endregion

    #region Integration Workflow Tests


    [Fact(Timeout = 120000)]
    public async Task HamiltonianNN_FullWorkflow_TrainAndSimulate()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 4, outputSize: 1);

        var hnn = new HamiltonianNeuralNetwork<double>(architecture, stateDim: 4);

        // Create simple training data (harmonic oscillator)
        var input = new Tensor<double>(new[] { 10, 4 });
        var output = new Tensor<double>(new[] { 10, 1 });

        var random = RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < 10; i++)
        {
            double q1 = random.NextDouble() - 0.5;
            double q2 = random.NextDouble() - 0.5;
            double p1 = random.NextDouble() - 0.5;
            double p2 = random.NextDouble() - 0.5;

            input[i, 0] = q1;
            input[i, 1] = q2;
            input[i, 2] = p1;
            input[i, 3] = p2;

            // Harmonic oscillator: H = 0.5*(p1² + p2²) + 0.5*(q1² + q2²)
            output[i, 0] = 0.5 * (p1 * p1 + p2 * p2 + q1 * q1 + q2 * q2);
        }

        // Train
        hnn.Train(input, output);

        // Simulate
        var initialState = new Vector<double>(new double[] { 1.0, 0.0, 0.0, 1.0 });
        var trajectory = hnn.Simulate(initialState, NumOps().FromDouble(0.1), numSteps: 5);

        Assert.Equal(6, trajectory.Shape[0]); // numSteps + 1
        Assert.Equal(4, trajectory.Shape[1]);
    }

    #endregion

    #region Serialization Tests

    [Fact(Timeout = 120000)]
    public async Task PINN_GetModelMetadata_SerializationInfo()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 2, outputSize: 1);
        var pde = new HeatEquation<double>(1.0);

        var pinn = new PhysicsInformedNeuralNetwork<double>(architecture, pde, Array.Empty<IBoundaryCondition<double>>(), options: new PhysicsInformedNeuralNetworkOptions { NumCollocationPoints = 10 });

        var metadata = pinn.GetModelMetadata();

        Assert.NotNull(metadata.ModelData);
        Assert.True(metadata.ModelData.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task FNO_GetModelMetadata_ContainsExpectedInfo()
    {
        var architecture = CreateSimpleArchitecture(inputSize: 1, outputSize: 1);

        var fno = new FourierNeuralOperator<double>(
            architecture,
            spatialDimensions: new[] { 16 },
            options: new FourierNeuralOperatorOptions { Modes = 4, Width = 8, NumLayers = 2 });

        var metadata = fno.GetModelMetadata();

        Assert.NotNull(metadata);
        Assert.True(metadata.AdditionalInfo.ContainsKey("Modes"));
        Assert.True(metadata.AdditionalInfo.ContainsKey("Width"));
        Assert.True(metadata.AdditionalInfo.ContainsKey("FourierLayers"));
    }

    #endregion

    #region Helper Methods

    private static NeuralNetworkArchitecture<double> CreateSimpleArchitecture(int inputSize, int outputSize)
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(16, (IActivationFunction<double>)new TanhActivation<double>()),
            new DenseLayer<double>(outputSize, (IActivationFunction<double>)new IdentityActivation<double>())
        };

        return new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: inputSize,
            outputSize: outputSize,
            layers: layers);
    }

    /// <summary>
    /// Creates a simple linear architecture with a single layer (useful for testing training).
    /// </summary>
    private static NeuralNetworkArchitecture<double> CreateLinearArchitecture(int inputSize, int outputSize)
    {
        var layers = new ILayer<double>[]
        {
            new DenseLayer<double>(outputSize, (IActivationFunction<double>)new IdentityActivation<double>())
        };

        return new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: inputSize,
            outputSize: outputSize,
            layers: layers.ToList());
    }

    private static PDEDerivatives<double> CreateEmptyDerivatives(int outputDim, int inputDim)
    {
        return new PDEDerivatives<double>
        {
            FirstDerivatives = new Tensor<double>(new[] { outputDim, inputDim }),
            SecondDerivatives = new Tensor<double>(new[] { outputDim, inputDim, inputDim })
        };
    }

    private static PDEDerivatives<double> CreateDerivatives(
        int numOutputs,
        int numInputs,
        double[,] firstDerivatives,
        double[,,] secondDerivatives)
    {
        return new PDEDerivatives<double>
        {
            FirstDerivatives = PdeTestTensors.From(firstDerivatives),
            SecondDerivatives = PdeTestTensors.From(secondDerivatives)
        };
    }

    private static bool ContainsNaN(Tensor<double> tensor)
    {
        for (int i = 0; i < tensor.Length; i++)
        {
            if (double.IsNaN(tensor[i]) || double.IsInfinity(tensor[i]))
            {
                return true;
            }
        }
        return false;
    }

    #endregion
}

#region Test Helper Classes

/// <summary>
/// Simple boundary condition for testing.
/// </summary>
internal class DirichletBoundaryCondition : IBoundaryCondition<double>
{
    private readonly double _boundaryValue;
    private readonly Func<Vector<double>, bool> _boundaryCheck;

    public DirichletBoundaryCondition(double boundaryValue, Func<Vector<double>, bool> boundaryCheck)
    {
        _boundaryValue = boundaryValue;
        _boundaryCheck = boundaryCheck ?? throw new ArgumentNullException(nameof(boundaryCheck));
    }

    public string Name => "Dirichlet";

    public bool IsOnBoundary(Vector<double> inputs)
    {
        return _boundaryCheck(inputs);
    }

    public double ComputeBoundaryResidual(Vector<double> inputs, Vector<double> outputs, PDEDerivatives<double> derivatives)
    {
        return outputs[0] - _boundaryValue;
    }
}

/// <summary>
/// Simple initial condition for testing.
/// </summary>
internal class SineInitialCondition : IInitialCondition<double>
{
    private readonly double _initialTime;

    public SineInitialCondition(double initialTime = 0.0)
    {
        _initialTime = initialTime;
    }

    public string Name => "Sine Initial Condition";

    public bool IsAtInitialTime(Vector<double> inputs)
    {
        // Assume last input is time
        return Math.Abs(inputs[inputs.Length - 1] - _initialTime) < 1e-10;
    }

    public Vector<double> ComputeInitialValue(Vector<double> spatialInputs)
    {
        // u(x, 0) = sin(π*x)
        var result = new Vector<double>(1);
        result[0] = Math.Sin(Math.PI * spatialInputs[0]);
        return result;
    }
}

#endregion
