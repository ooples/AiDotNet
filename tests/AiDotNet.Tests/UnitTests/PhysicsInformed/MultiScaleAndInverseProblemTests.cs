using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.PhysicsInformed.Interfaces;
using AiDotNet.PhysicsInformed.PINNs;
using AiDotNet.PhysicsInformed.Options;
using AiDotNet.PhysicsInformed.PDEs;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Moq;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.PhysicsInformed
{
    /// <summary>
    /// Unit tests for multi-scale physics and inverse problem features.
    /// </summary>
    public class MultiScaleAndInverseProblemTests
    {
        private readonly INumericOperations<double> _numOps;

        public MultiScaleAndInverseProblemTests()
        {
            _numOps = MathHelper.GetNumericOperations<double>();
        }

        #region Multi-Scale PDE Tests

        [Fact(Timeout = 60000)]
        public async Task MultiScalePDE_TwoScaleHeatEquation_HasCorrectProperties()
        {
            // Arrange
            var multiScalePDE = new TwoScaleHeatEquation(coarseDiffusivity: 1.0, fineDiffusivity: 0.01);

            // Assert
            Assert.Equal(2, multiScalePDE.NumberOfScales);
            Assert.Equal(2, multiScalePDE.InputDimension); // x, t
            Assert.Equal(1, multiScalePDE.OutputDimension); // Temperature
            Assert.Equal("Two-Scale Heat Equation", multiScalePDE.Name);

            // Verify characteristic lengths
            var scales = multiScalePDE.ScaleCharacteristicLengths;
            Assert.Equal(2, scales.Length);
            Assert.True(scales[0] > scales[1], "Coarse scale should be larger than fine scale");
        }

        [Fact(Timeout = 60000)]
        public async Task MultiScalePDE_ComputeScaleResidual_ReturnsValueForEachScale()
        {
            // Arrange
            var multiScalePDE = new TwoScaleHeatEquation(coarseDiffusivity: 1.0, fineDiffusivity: 0.01);
            var inputs = new Tensor<double>(new double[] { 0.5, 0.1 }, new[] { 1, 2 }); // x=0.5, t=0.1
            var outputs = new Tensor<double>(new double[] { 1.0 }, new[] { 1, 1 }); // Temperature = 1.0
            var first = new Tensor<double>(new[] { 1, 1, 2 });
            var second = new Tensor<double>(new[] { 1, 1, 2, 2 });
            first[0, 0, 1] = 3.0;      // u_t
            second[0, 0, 0, 0] = 2.0;  // u_xx
            var derivatives = new PDEDerivatives<double> { FirstDerivatives = first, SecondDerivatives = second };

            // Act
            double coarseResidual = multiScalePDE.ComputeScaleResidual(0, inputs, outputs, derivatives).ToArray()[0];
            double fineResidual = multiScalePDE.ComputeScaleResidual(1, inputs, outputs, derivatives).ToArray()[0];

            // Assert: u_t - k u_xx with k = 1 and k = 0.01.
            Assert.Equal(1.0, coarseResidual, 12);
            Assert.Equal(2.98, fineResidual, 12);
        }

        [Fact(Timeout = 60000)]
        public async Task MultiScalePDE_ComputeScaleCoupling_ReturnsCouplingResidual()
        {
            // Arrange
            var multiScalePDE = new TwoScaleHeatEquation(coarseDiffusivity: 1.0, fineDiffusivity: 0.01);
            var inputs = new Tensor<double>(new double[] { 0.5, 0.1 }, new[] { 1, 2 });
            var coarseOutputs = new Tensor<double>(new double[] { 1.0 }, new[] { 1, 1 });
            var fineOutputs = new Tensor<double>(new double[] { 0.1 }, new[] { 1, 1 });
            var coarseDerivatives = CreateBatchedDerivatives(1, 1, 2);
            var fineDerivatives = CreateBatchedDerivatives(1, 1, 2);

            // Act
            double couplingResidual = multiScalePDE.ComputeScaleCoupling(
                0, 1, inputs, coarseOutputs, fineOutputs, coarseDerivatives, fineDerivatives).ToArray()[0];

            // Assert: |u_coarse - u_fine| = |1.0 - 0.1|.
            Assert.Equal(0.9, couplingResidual, 12);
        }

        [Fact(Timeout = 60000)]
        public async Task MultiScalePDE_GetScaleLossWeight_ReturnsPositiveWeights()
        {
            // Arrange
            var multiScalePDE = new TwoScaleHeatEquation(coarseDiffusivity: 1.0, fineDiffusivity: 0.01);

            // Act & Assert
            for (int scale = 0; scale < multiScalePDE.NumberOfScales; scale++)
            {
                double weight = multiScalePDE.GetScaleLossWeight(scale);
                Assert.True(weight > 0, $"Weight for scale {scale} should be positive");
            }
        }

        [Fact(Timeout = 60000)]
        public async Task MultiScalePINNOptions_DefaultValues_AreReasonable()
        {
            // Arrange & Act
            var options = new MultiScalePINNOptions();

            // Assert
            Assert.True(options.UseAdaptiveScaleWeighting);
            Assert.False(options.UseSequentialScaleTraining);
            Assert.Equal(100, options.ScalePretrainingEpochs);
            Assert.Equal(1.0, options.CouplingWeight);
            Assert.Null(options.ManualScaleWeights);
        }

        #endregion

        #region Inverse Problem Tests

        [Fact(Timeout = 60000)]
        public async Task InverseProblem_ParameterIdentification_HasCorrectProperties()
        {
            // Arrange
            var observations = new List<(double[] location, double[] value)>
            {
                (new double[] { 0.0, 0.0 }, new double[] { 1.0 }),
                (new double[] { 0.5, 0.1 }, new double[] { 0.8 }),
                (new double[] { 1.0, 0.2 }, new double[] { 0.5 })
            };

            var inverseProblem = new DiffusionParameterIdentification(
                observations: observations,
                initialGuess: 1.0,
                lowerBound: 0.001,
                upperBound: 10.0);

            // Assert
            Assert.Single(inverseProblem.ParameterNames);
            Assert.Equal("diffusion_coefficient", inverseProblem.ParameterNames[0]);
            Assert.Equal(1, inverseProblem.NumberOfParameters);
            Assert.Equal(1.0, inverseProblem.InitialParameterGuesses[0]);
            Assert.Equal(3, inverseProblem.Observations.Count);
        }

        [Fact(Timeout = 60000)]
        public async Task InverseProblem_ValidateParameters_ChecksBounds()
        {
            // Arrange
            var observations = new List<(double[] location, double[] value)>
            {
                (new double[] { 0.5, 0.1 }, new double[] { 0.8 })
            };

            var inverseProblem = new DiffusionParameterIdentification(
                observations: observations,
                initialGuess: 1.0,
                lowerBound: 0.001,
                upperBound: 10.0);

            // Act & Assert
            Assert.True(inverseProblem.ValidateParameters(new double[] { 0.5 }));
            Assert.True(inverseProblem.ValidateParameters(new double[] { 5.0 }));
            Assert.False(inverseProblem.ValidateParameters(new double[] { 0.0001 })); // Below lower bound
            Assert.False(inverseProblem.ValidateParameters(new double[] { 15.0 })); // Above upper bound
            Assert.False(inverseProblem.ValidateParameters(new double[] { -1.0 })); // Negative
        }

        [Fact(Timeout = 60000)]
        public async Task InverseProblem_CreateParameterizedPDE_ReturnsValidPDE()
        {
            // Arrange
            var observations = new List<(double[] location, double[] value)>
            {
                (new double[] { 0.5, 0.1 }, new double[] { 0.8 })
            };

            var inverseProblem = new DiffusionParameterIdentification(
                observations: observations,
                initialGuess: 1.0);

            var parameters = new double[] { 2.5 };

            // Act
            var pde = inverseProblem.CreateParameterizedPDE(parameters);

            // Assert
            Assert.NotNull(pde);
            Assert.Equal(2, pde.InputDimension); // x, t
            Assert.Equal(1, pde.OutputDimension); // Temperature
            Assert.Contains("2.5", pde.Name); // Name should contain the parameter value
        }

        [Fact(Timeout = 60000)]
        public async Task InverseProblemOptions_DefaultValues_AreReasonable()
        {
            // Arrange & Act
            var options = new InverseProblemOptions<double>();

            // Assert
            Assert.Equal(InverseProblemRegularization.L2Tikhonov, options.Regularization);
            Assert.True(options.UseSeparateLearningRates);
            Assert.Equal(0.001, options.ParameterLearningRate);
            Assert.True(options.LogParameterHistory);
            Assert.False(options.EstimateUncertainty);
        }

        [Fact(Timeout = 60000)]
        public async Task InverseProblemResult_CanStoreResults()
        {
            // Arrange & Act
            var result = new InverseProblemResult<double>
            {
                Parameters = new double[] { 1.5, 0.01 },
                ParameterNames = new string[] { "k", "alpha" },
                DataLoss = 0.001,
                PhysicsLoss = 0.002,
                TotalLoss = 0.003,
                Converged = true,
                IterationsToConverge = 500
            };

            // Assert
            Assert.Equal(2, result.Parameters.Length);
            Assert.Equal(1.5, result.Parameters[0]);
            Assert.Equal(0.01, result.Parameters[1]);
            Assert.True(result.Converged);
            Assert.Equal(500, result.IterationsToConverge);
        }

        #endregion

        #region Integration Tests

        [Fact(Timeout = 60000)]
        public async Task MultiScalePINN_CanBeCreated_WithValidConfiguration()
        {
            // Arrange
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputSize: 2,
                outputSize: 1);

            var multiScalePDE = new TwoScaleHeatEquation(1.0, 0.01);
            var boundaryConditions = new IBoundaryCondition<double>[]
            {
                new SimpleDirichletBC(position: 0.0, value: 1.0),
                new SimpleDirichletBC(position: 1.0, value: 0.0)
            };

            // Act
            var pinn = new MultiScalePINN<double>(
                architecture,
                multiScalePDE,
                boundaryConditions,
                options: new MultiScalePINNOptions { NumCollocationPointsPerScale = 100 });

            // Assert
            Assert.NotNull(pinn);
            Assert.Equal(2, pinn.NumberOfScales);
            Assert.True(pinn.SupportsTraining);
        }

        [Fact(Timeout = 60000)]
        public async Task InverseProblemPINN_RejectsAPdeWithoutATapeResidual()
        {
            await Task.Yield();
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputSize: 2,
                outputSize: 1);
            var observations = new List<(double[] location, double[] value)>
            {
                (new double[] { 0.25, 0.1 }, new double[] { 0.9 }),
                (new double[] { 0.50, 0.1 }, new double[] { 0.7 }),
            };

            var error = Assert.Throws<NotSupportedException>(() => new InverseProblemPINN<double>(
                architecture,
                new ScalarOnlyDiffusionIdentification(observations),
                Array.Empty<IBoundaryCondition<double>>(),
                options: new InverseProblemOptions<double> { NumCollocationPoints = 16 }));
            Assert.Contains("scalar-only heat equation", error.Message);
        }

        [Fact(Timeout = 60000)]
        public async Task InverseProblemPINN_CanBeCreated_WithValidConfiguration()
        {
            // Arrange
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputSize: 2,
                outputSize: 1);

            var observations = new List<(double[] location, double[] value)>
            {
                (new double[] { 0.25, 0.1 }, new double[] { 0.9 }),
                (new double[] { 0.50, 0.1 }, new double[] { 0.7 }),
                (new double[] { 0.75, 0.1 }, new double[] { 0.4 })
            };

            var inverseProblem = new DiffusionParameterIdentification(observations, 1.0);
            var boundaryConditions = new IBoundaryCondition<double>[]
            {
                new SimpleDirichletBC(position: 0.0, value: 1.0),
                new SimpleDirichletBC(position: 1.0, value: 0.0)
            };

            // Act
            var pinn = new InverseProblemPINN<double>(
                architecture,
                inverseProblem,
                boundaryConditions,
                options: new InverseProblemOptions<double> { NumCollocationPoints = 100 });

            // Assert
            Assert.NotNull(pinn);
            Assert.Single(pinn.ParameterNames);
            Assert.Equal("diffusion_coefficient", pinn.ParameterNames[0]);
            Assert.True(pinn.SupportsTraining);
        }

        [Fact(Timeout = 60000)]
        public async Task InverseProblemPINN_Parameters_CanBeUpdatedDuringTraining()
        {
            // Arrange
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputSize: 2,
                outputSize: 1);

            var observations = new List<(double[] location, double[] value)>
            {
                (new double[] { 0.5, 0.1 }, new double[] { 0.8 })
            };

            var inverseProblem = new DiffusionParameterIdentification(observations, initialGuess: 5.0);
            var boundaryConditions = new IBoundaryCondition<double>[]
            {
                new SimpleDirichletBC(position: 0.0, value: 1.0)
            };

            var pinn = new InverseProblemPINN<double>(
                architecture,
                inverseProblem,
                boundaryConditions,
                options: new InverseProblemOptions<double> { NumCollocationPoints = 50 });

            // Act - Get initial parameters
            var initialParams = pinn.Parameters;

            // Assert
            Assert.Single(initialParams);
            Assert.Equal(5.0, initialParams[0]); // Should match initial guess
        }

        [Fact(Timeout = 60000)]
        public async Task InverseProblemPINN_DeferredModelDataRefreshesIdentifiedParameters()
        {
            await Task.Yield();
            var observations = new List<(double[] location, double[] value)>
            {
                (new double[] { 0.5, 0.1 }, new double[] { 0.8 })
            };
            var inverseProblem = new DiffusionParameterIdentification(observations, initialGuess: 5.0);
            var boundaryConditions = new IBoundaryCondition<double>[]
            {
                new SimpleDirichletBC(position: 0.0, value: 1.0)
            };
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputSize: 2,
                outputSize: 1);
            var optimizer = new Mock<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>();
            var pinn = new InverseProblemPINN<double>(
                architecture,
                inverseProblem,
                boundaryConditions,
                options: new InverseProblemOptions<double> { NumCollocationPoints = 10 },
                optimizer: optimizer.Object);

            var metadata = pinn.GetModelMetadata();
            var captured = Assert.IsType<Dictionary<string, object>>(
                metadata.AdditionalInfo["IdentifiedParameters"]);
            Assert.Equal(5.0, Assert.IsType<double>(captured["diffusion_coefficient"]));

            pinn.Solve(epochs: 1, learningRate: 0.001, verbose: false);
            double updatedCoefficient = pinn.Parameters[0];
            Assert.NotEqual(5.0, updatedCoefficient);

            byte[] modelData = metadata.ModelData;
            var refreshed = Assert.IsType<Dictionary<string, object>>(
                metadata.AdditionalInfo["IdentifiedParameters"]);
            Assert.Equal(updatedCoefficient, Assert.IsType<double>(refreshed["diffusion_coefficient"]));

            var restoredArchitecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputSize: 2,
                outputSize: 1);
            var restored = new InverseProblemPINN<double>(
                restoredArchitecture,
                inverseProblem,
                boundaryConditions,
                options: new InverseProblemOptions<double> { NumCollocationPoints = 10 });
            restored.Deserialize(modelData);
            Assert.Equal(updatedCoefficient, restored.Parameters[0]);
        }

        #endregion

        #region Helper Methods and Test Classes

        private static PDEDerivatives<double> CreateBatchedDerivatives(int points, int outputDim, int inputDim)
        {
            return new PDEDerivatives<double>
            {
                FirstDerivatives = new Tensor<double>(new[] { points, outputDim, inputDim }),
                SecondDerivatives = new Tensor<double>(new[] { points, outputDim, inputDim, inputDim })
            };
        }

        private PDEDerivatives<double> CreateSimpleDerivatives(int outputDim, int inputDim)
        {
            return new PDEDerivatives<double>
            {
                FirstDerivatives = new Tensor<double>(new[] { outputDim, inputDim }),
                SecondDerivatives = new Tensor<double>(new[] { outputDim, inputDim, inputDim })
            };
        }

        /// <summary>
        /// Test implementation of a two-scale heat equation.
        /// </summary>
        private class TwoScaleHeatEquation : IMultiScalePDE<double>
        {
            private readonly double _coarseDiffusivity;
            private readonly double _fineDiffusivity;

            public TwoScaleHeatEquation(double coarseDiffusivity, double fineDiffusivity)
            {
                _coarseDiffusivity = coarseDiffusivity;
                _fineDiffusivity = fineDiffusivity;
            }

            public int NumberOfScales => 2;
            public double[] ScaleCharacteristicLengths => new double[] { 1.0, 0.1 };
            public int InputDimension => 2;
            public int OutputDimension => 1;
            public string Name => "Two-Scale Heat Equation";

            public double ComputeResidual(Vector<double> inputs, Vector<double> outputs, PDEDerivatives<double> derivatives)
            {
                // Combined residual (coarse + fine) at one point: derivatives are [out, in] and [out, in, in].
                if (derivatives.FirstDerivatives == null || derivatives.SecondDerivatives == null)
                {
                    return 0.0;
                }

                double dudt = derivatives.FirstDerivatives[0, 1];
                double d2udx2 = derivatives.SecondDerivatives[0, 0, 0];
                return (dudt - _coarseDiffusivity * d2udx2) + (dudt - _fineDiffusivity * d2udx2);
            }

            public Tensor<double> ComputeScaleResidual(
                int scaleIndex, Tensor<double> inputs, Tensor<double> outputs, PDEDerivatives<double> derivatives)
            {
                var engine = AiDotNetEngine.Current;
                if (derivatives.FirstDerivatives == null || derivatives.SecondDerivatives == null)
                {
                    return new Tensor<double>(new[] { inputs.Shape[0] });
                }

                double diffusivity = scaleIndex == 0 ? _coarseDiffusivity : _fineDiffusivity;

                // Heat equation: du/dt = k * d2u/dx2, per point from [N, out, in] and [N, out, in, in].
                var dudt = engine.TensorSelect(engine.TensorSelect(derivatives.FirstDerivatives, 1, 0), 1, 1);
                var d2udx2 = engine.TensorSelect(engine.TensorSelect(engine.TensorSelect(
                    derivatives.SecondDerivatives, 1, 0), 1, 0), 1, 0);

                return engine.TensorSubtract(dudt, engine.TensorMultiplyScalar(d2udx2, diffusivity));
            }

            public Tensor<double> ComputeScaleCoupling(
                int coarseIndex, int fineIndex,
                Tensor<double> inputs,
                Tensor<double> coarseOutputs, Tensor<double> fineOutputs,
                PDEDerivatives<double> coarseDerivatives, PDEDerivatives<double> fineDerivatives)
            {
                // Coupling: fine scale average should match coarse scale
                // For simplicity, just return difference in outputs
                var engine = AiDotNetEngine.Current;
                return engine.TensorAbs(engine.TensorSubtract(
                    engine.TensorSelect(coarseOutputs, 1, 0), engine.TensorSelect(fineOutputs, 1, 0)));
            }

            public double GetScaleLossWeight(int scaleIndex)
            {
                // Finer scales get higher weights to ensure they're captured
                return scaleIndex == 0 ? 1.0 : 10.0;
            }

            public int GetScaleOutputDimension(int scaleIndex)
            {
                return 1; // Temperature at each scale
            }
        }

        /// <summary>
        /// Test implementation for diffusion coefficient identification.
        /// </summary>
        private class DiffusionParameterIdentification : IInverseProblem<double>
        {
            private readonly IReadOnlyList<(double[] location, double[] value)> _observations;
            private readonly double _initialGuess;
            private readonly double _lowerBound;
            private readonly double _upperBound;

            public DiffusionParameterIdentification(
                IEnumerable<(double[] location, double[] value)> observations,
                double initialGuess,
                double lowerBound = 0.001,
                double upperBound = 100.0)
            {
                _observations = observations.ToList();
                _initialGuess = initialGuess;
                _lowerBound = lowerBound;
                _upperBound = upperBound;
            }

            public string[] ParameterNames => new[] { "diffusion_coefficient" };
            public int NumberOfParameters => 1;
            public double[] InitialParameterGuesses => new[] { _initialGuess };
            public double[]? ParameterLowerBounds => new[] { _lowerBound };
            public double[]? ParameterUpperBounds => new[] { _upperBound };
            public IReadOnlyList<(double[] location, double[] value)> Observations => _observations;
            public bool HasMeasurementNoiseLevel => false;
            public double MeasurementNoiseLevel => 0.0;

            public bool ValidateParameters(double[] parameters)
            {
                if (parameters.Length != 1) return false;
                double k = parameters[0];
                return k > 0 && k >= _lowerBound && k <= _upperBound;
            }

            public virtual IPDESpecification<double> CreateParameterizedPDE(double[] parameters)
            {
                return new ParameterizedHeatEquation(parameters[0]);
            }
        }

        /// <summary>
        /// The same problem with a PDE that implements only IPDESpecification, so it has no tape residual.
        /// </summary>
        private class ScalarOnlyDiffusionIdentification : DiffusionParameterIdentification
        {
            public ScalarOnlyDiffusionIdentification(List<(double[] location, double[] value)> observations)
                : base(observations, 1.0)
            {
            }

            public override IPDESpecification<double> CreateParameterizedPDE(double[] parameters)
            {
                var pde = new Mock<IPDESpecification<double>>();
                pde.SetupGet(p => p.Name).Returns("scalar-only heat equation");
                pde.SetupGet(p => p.InputDimension).Returns(2);
                pde.SetupGet(p => p.OutputDimension).Returns(1);
                return pde.Object;
            }
        }

        /// <summary>
        /// Heat equation with parameterized diffusivity, with the batched tape residual u_t - k u_xx that
        /// InverseProblemPINN trains through.
        /// </summary>
        private class ParameterizedHeatEquation : PDESpecificationBase<double>
        {
            private readonly double _diffusivity;

            public ParameterizedHeatEquation(double diffusivity)
            {
                _diffusivity = diffusivity;
            }

            public override int InputDimension => 2;
            public override int OutputDimension => 1;
            public override string Name => $"Heat Equation (k={_diffusivity:G4})";

            public override Tensor<double> ComputeTapeResidual(Tensor<double> inputs, Tensor<double> outputs, PDEDerivatives<double> derivatives)
            {
                var e = TapeEngine;
                return e.TensorSubtract(D1(derivatives, 0, 1), e.TensorMultiplyScalar(D2(derivatives, 0, 0, 0), _diffusivity));
            }

            public override double ComputeResidual(Vector<double> inputs, Vector<double> outputs, PDEDerivatives<double> derivatives)
            {
                if (derivatives.FirstDerivatives == null || derivatives.SecondDerivatives == null)
                {
                    return 0.0;
                }

                double dudt = derivatives.FirstDerivatives[0, 1];
                double d2udx2 = derivatives.SecondDerivatives[0, 0, 0];

                return dudt - _diffusivity * d2udx2;
            }
        }

        /// <summary>
        /// Simple Dirichlet boundary condition for testing.
        /// </summary>
        private class SimpleDirichletBC : IBoundaryCondition<double>
        {
            private readonly double _position;
            private readonly double _value;

            public SimpleDirichletBC(double position, double value)
            {
                _position = position;
                _value = value;
            }

            public string Name => $"Dirichlet BC at x={_position}";

            public bool IsOnBoundary(Vector<double> inputs)
            {
                return Math.Abs(inputs[0] - _position) < 1e-6;
            }

            public double ComputeBoundaryResidual(Vector<double> inputs, Vector<double> outputs, PDEDerivatives<double> derivatives)
            {
                return outputs[0] - _value;
            }
        }

        #endregion
    }
}
