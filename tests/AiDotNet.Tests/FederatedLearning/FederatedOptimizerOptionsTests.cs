using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.FederatedLearning;

/// <summary>
/// The clients of a federated run train with settings of that run. The optimizer it was configured with keeps its own, so
/// whatever trains with it next gives what a fresh optimizer gives.
/// </summary>
public class FederatedOptimizerOptionsTests
{
    private const int Epochs = 6;
    private const double Rate = 0.02;

    private static AdamWOptimizer<double, Matrix<double>, Vector<double>> Optimizer() => new(null,
        new AdamWOptimizerOptions<double, Matrix<double>, Vector<double>>
        {
            InitialLearningRate = Rate,
            MaxIterations = Epochs,
            Seed = 11,
            UseEarlyStopping = true,
            EarlyStoppingPatience = 100,
            LearningRateScheduler = new StepLRScheduler(Rate, stepSize: 1, gamma: 0.5),
            SchedulerStepMode = SchedulerStepMode.StepPerEpoch,
        });

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var x = new Matrix<double>(40, 4);
        var y = new Vector<double>(40);
        for (int row = 0; row < 40; row++)
        {
            for (int column = 0; column < 4; column++) x[row, column] = Math.Sin((row + 1.0) * (column + 1.3));
            y[row] = 0.7 * x[row, 0] - 0.3 * x[row, 1] + 0.2 * x[row, 3];
        }

        return (x, y);
    }

    private static double[] Train(AdamWOptimizer<double, Matrix<double>, Vector<double>> optimizer)
    {
        var (x, y) = Data();
        optimizer.SetModel(new LinearVectorModel(4));
        var result = optimizer.Optimize(new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        });
        return Assert.IsAssignableFrom<IParameterizable<double, Matrix<double>, Vector<double>>>(result.BestSolution)
            .GetParameters().ToArray();
    }

    [Fact(Timeout = 120000)]
    public async Task OptimizerOfAFederatedRun_TrainsNextLikeAFreshOne()
    {
        double[] expected = Train(Optimizer());

        var optimizer = Optimizer();
        var options = Assert.IsType<AdamWOptimizerOptions<double, Matrix<double>, Vector<double>>>(optimizer.GetOptions());
        var schedule = Assert.IsType<StepLRScheduler>(options.LearningRateScheduler);
        var (x, y) = Data();
        await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new LinearVectorModel(4))
            .ConfigureOptimizer(optimizer)
            .ConfigureFederatedLearning(new FederatedLearningOptions
            {
                NumberOfClients = 2,
                MaxRounds = 3,
                LocalEpochs = 2,
                LearningRate = 0.1,
                ClientSelectionFraction = 1.0,
                Seed = 3,
            })
            .BuildAsync();

        Assert.Same(options, optimizer.GetOptions());
        Assert.Equal(Epochs, options.MaxIterations);
        Assert.True(options.UseEarlyStopping);
        Assert.Equal(Rate, options.InitialLearningRate);
        Assert.Same(schedule, options.LearningRateScheduler);
        Assert.Equal(0, schedule.CurrentStep);
        Assert.Equal(expected, Train(optimizer));
    }
}
