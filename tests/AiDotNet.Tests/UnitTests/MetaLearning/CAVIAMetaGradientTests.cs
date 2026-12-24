using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// One CAVIA meta step against PyTorch autograd (tools/reference-data/cavia_reference.py). With UseFirstOrder = false
/// the query loss is differentiated through the context updates (Zintgraf et al. 2019, Alg. 1); issue #3000 found
/// the option ignored, so both settings gave the first-order update.
/// </summary>
public class CAVIAMetaGradientTests
{
    private static MetaLearningTask<double, Matrix<double>, Vector<double>> Task() => new()
    {
        SupportSetX = new Matrix<double>(new double[,] { { 1.0, 0.5 }, { -0.3, 0.8 }, { 0.2, -1.0 }, { 0.7, 0.1 } }),
        SupportSetY = new Vector<double>(new[] { 1.0, -0.5, 0.3, 0.9 }),
        QuerySetX = new Matrix<double>(new double[,] { { 0.4, 0.4 }, { -1.0, 0.2 }, { 0.6, -0.6 } }),
        QuerySetY = new Vector<double>(new[] { 0.2, -0.7, 0.5 }),
        NumWays = 1,
        NumShots = 4,
        NumQueryPerClass = 3,
        Name = "cavia-reference"
    };

    [Theory]
    [Trait("category", "unit")]
    [InlineData(false, 0.701819511467, -0.275545122133, 0.299458048, -0.134597888)]
    [InlineData(true, 0.662666666667, -0.285333333333, 0.344941312, -0.23248)]
    public void One_meta_step_matches_pytorch(bool firstOrder, double w0, double w1, double wc, double b)
    {
        // Two input features plus one context entry concatenated after them.
        var model = new LinearVectorModel(3);
        model.SetParameters(new Vector<double>(new[] { 0.3, -0.2, 0.4, 0.1 }));
        var options = new CAVIAOptions<double, Matrix<double>, Vector<double>>(model)
        {
            InnerLearningRate = 0.5,
            OuterLearningRate = 1.0,
            AdaptationSteps = 2,
            UseFirstOrder = firstOrder,
            ContextDimension = 1,
            NumContextVectors = 1,
            ContextInitValue = 0.0,
            GradientClipThreshold = null,
            LossFunction = new MeanSquaredErrorLoss<double>()
        };
        var algorithm = new CAVIAAlgorithm<double, Matrix<double>, Vector<double>>(options);

        algorithm.MetaTrain(new TaskBatch<double, Matrix<double>, Vector<double>>(new[] { Task() }));

        var theta = algorithm.GetMetaModel().GetParameters();
        Assert.Equal(w0, theta[0], 6);
        Assert.Equal(w1, theta[1], 6);
        Assert.Equal(wc, theta[2], 6);
        Assert.Equal(b, theta[3], 6);
    }

    private static Tensor<double> Rows(double[,] values)
    {
        var tensor = new Tensor<double>(new[] { values.GetLength(0), values.GetLength(1) });
        for (int i = 0; i < values.GetLength(0); i++)
            for (int j = 0; j < values.GetLength(1); j++)
                tensor[i, j] = values[i, j];
        return tensor;
    }

    private static MetaLearningTask<double, Tensor<double>, Tensor<double>> TensorTask() => new()
    {
        SupportSetX = Rows(new double[,] { { 1.0, 0.5 }, { -0.3, 0.8 }, { 0.2, -1.0 }, { 0.7, 0.1 } }),
        SupportSetY = Rows(new double[,] { { 1.0 }, { -0.5 }, { 0.3 }, { 0.9 } }),
        QuerySetX = Rows(new double[,] { { 0.4, 0.4 }, { -1.0, 0.2 }, { 0.6, -0.6 } }),
        QuerySetY = Rows(new double[,] { { 0.2 }, { -0.7 }, { 0.5 } }),
        NumWays = 1,
        NumShots = 4,
        NumQueryPerClass = 3,
        Name = "cavia-dropout"
    };

    /// <summary>Two features plus one context entry, a linear hidden layer, dropout 0.5 and a linear head.</summary>
    private static NeuralNetwork<double> DropoutNetwork()
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(6, activationFunction: new IdentityActivation<double>()),
            new DropoutLayer<double>(0.5),
            new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
        };
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 3,
            outputSize: 1,
            layers: layers)
        {
            RandomSeed = 11,
        };
        return new NeuralNetwork<double>(architecture);
    }

    /// <summary>
    /// With dropout, the training objective (what ComputeGradients differentiates) and the inference prediction
    /// differ. The second-order meta-gradient must be the derivative of the query training objective after the
    /// context steps of Adapt, each a descent step on the support training objective under one dropout draw: the
    /// context gradient, its mixed derivative's plus and minus body probes and its curvature probes all replay that
    /// draw. CAVIA used to adapt on the inference prediction and take the body probes of a training forward with a
    /// fresh mask each, which this finite difference of the whole meta-objective tells apart; the linear reference
    /// above, with no dropout, cannot.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Second_order_meta_gradient_differentiates_the_dropout_training_objective()
    {
        var loss = new MeanSquaredErrorLoss<double>();
        var options = new CAVIAOptions<double, Tensor<double>, Tensor<double>>(DropoutNetwork())
        {
            InnerLearningRate = 0.3,
            OuterLearningRate = 1.0,
            AdaptationSteps = 2,
            UseFirstOrder = false,
            ContextDimension = 1,
            NumContextVectors = 1,
            ContextInitValue = 0.0,
            GradientClipThreshold = null,
            LossFunction = loss,
            RandomSeed = 3,
        };
        var algorithm = new CAVIAAlgorithm<double, Tensor<double>, Tensor<double>>(options);
        var network = (NeuralNetwork<double>)algorithm.GetMetaModel();
        var dropout = network.Layers.OfType<DropoutLayer<double>>().Single();
        var task = TensorTask();

        // The model really is stochastic in training: its training forward is not its inference prediction.
        var probe = CAVIAContextHelper<double>.ConcatenateTensorWithContext(task.QueryInput, new Vector<double>(new[] { 0.5 }));
        var inference = network.Predict(probe);
        network.SetTrainingMode(true);
        var training = network.ForwardForTraining(probe);
        network.SetTrainingMode(false);
        Assert.Contains(Enumerable.Range(0, inference.Length), i => System.Math.Abs(inference[i] - training[i]) > 1e-3);

        var theta = network.GetParameters();

        // The meta-objective J(theta): Adapt's context steps from a fresh dropout counter, then the query training
        // objective under the next draw - the draws MetaTrain takes, in the same order.
        double MetaObjective(Vector<double> parameters)
        {
            network.SetParameters(parameters);
            dropout.ResetState();
            var adapted = (CAVIAModel<double, Tensor<double>, Tensor<double>>)algorithm.Adapt(task);
            var query = CAVIAContextHelper<double>.ConcatenateTensorWithContext(task.QueryInput, adapted.AdaptedContext);
            network.SetTrainingMode(true);
            double value = network.EvaluateTrainingObjective(query, task.QueryOutput, loss);
            network.SetTrainingMode(false);
            return value;
        }

        const double h = 1e-4;
        var reference = new double[theta.Length];
        for (int i = 0; i < theta.Length; i++)
        {
            var plus = theta.Clone();
            plus[i] += h;
            var minus = theta.Clone();
            minus[i] -= h;
            reference[i] = (MetaObjective(plus) - MetaObjective(minus)) / (2 * h);
        }

        network.SetParameters(theta);
        dropout.ResetState();
        algorithm.MetaTrain(new TaskBatch<double, Tensor<double>, Tensor<double>>(new[] { task }));
        // One draw per adaptation step and one for the query. Numerical probes replay them.
        Assert.Equal((long?)options.AdaptationSteps + 1, dropout.StochasticDrawCounter);
        var updated = network.GetParameters();

        double scale = System.Math.Max(1.0, reference.Max(System.Math.Abs));
        for (int i = 0; i < theta.Length; i++)
        {
            double metaGradient = theta[i] - updated[i];
            Assert.True(System.Math.Abs(metaGradient - reference[i]) <= 1e-5 * scale,
                $"Parameter {i}: meta-gradient {metaGradient}, finite difference of the meta-objective {reference[i]}.");
        }
    }
    /// <summary>
    /// Adapt probes the support objective in training mode many times (finite differences of the context gradient).
    /// Batch normalization updates its running statistics on every training forward; none of those probes is a
    /// training step, so the statistics inference reads must come out of Adapt as they went in.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Adapt_leaves_batch_normalization_running_statistics_unchanged()
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(6, activationFunction: new IdentityActivation<double>()),
            new BatchNormalizationLayer<double>(),
            new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
        };
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 3,
            outputSize: 1,
            layers: layers)
        {
            RandomSeed = 5,
        };
        var options = new CAVIAOptions<double, Tensor<double>, Tensor<double>>(new NeuralNetwork<double>(architecture))
        {
            InnerLearningRate = 0.3,
            AdaptationSteps = 2,
            UseFirstOrder = false,
            ContextDimension = 1,
            NumContextVectors = 1,
            ContextInitValue = 0.0,
            LossFunction = new MeanSquaredErrorLoss<double>(),
            RandomSeed = 3,
        };
        var algorithm = new CAVIAAlgorithm<double, Tensor<double>, Tensor<double>>(options);
        var network = (NeuralNetwork<double>)algorithm.GetMetaModel();
        var task = TensorTask();
        var input = CAVIAContextHelper<double>.ConcatenateTensorWithContext(task.QueryInput, new Vector<double>(new[] { 0.0 }));
        _ = network.Predict(input);
        var norm = network.Layers.OfType<BatchNormalizationLayer<double>>().Single();
        var mean = norm.GetRunningMean().ToArray();
        var variance = norm.GetRunningVariance().ToArray();
        var before = network.Predict(input).ToArray();

        var adapted = (CAVIAModel<double, Tensor<double>, Tensor<double>>)algorithm.Adapt(task);

        Assert.Equal(mean, norm.GetRunningMean().ToArray());
        Assert.Equal(variance, norm.GetRunningVariance().ToArray());
        Assert.Equal(before, network.Predict(input).ToArray());
        Assert.NotNull(adapted.AdaptedContext);
    }
}
