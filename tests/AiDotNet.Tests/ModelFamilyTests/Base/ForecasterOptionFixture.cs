using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Reaches the forecaster options that Predict and two training steps never read: options of a pre-training method, of a
/// task or loss term that is off by default, and of a schedule that starts to matter after thousands of steps.
/// </summary>
internal static class ForecasterOptionFixture
{
    /// <summary>A probe of its own control group, or empty for an option the standard probe reaches.</summary>
    internal static string ControlGroup<T>(INeuralNetworkModel<T> network, string option)
        => IsPretraining(network, option) || UsesPaperSchedule(network, option)
            || network is Timer<T> && option == "UseAutoregressiveDecoding"
            || network is CCDM<T> && option is "ContrastiveTemperature" or "NumNegatives"
            || (network is UniTS<T> or GPT4TS<T>) && option == "NumClasses"
            || network is TimeGPT<T> && option is "FineTuningSteps" or "FineTuningLearningRate"
            || network is MOMENT<T> && option == "MaskRatio"
            || network is TimesFM<T> && option == "MaxContextLength"
            || ReadsTrainingLoop(network, option)
                ? "forecaster-" + option
                : string.Empty;

    private static bool IsPretraining<T>(INeuralNetworkModel<T> network, string option)
        => network is Timer<T> or SimMTM<T> or TimeMAE<T> && option == "MaskRatio"
            || network is SimMTM<T> && option == "SimilarityTemperature";

    /// <summary>The option acts in the loop over epochs and batches, which the standard probe's single steps never enter.</summary>
    private static bool ReadsTrainingLoop<T>(INeuralNetworkModel<T> network, string option)
        => network is TCN<T> && option is "Epochs" or "BatchSize";

    /// <summary>The probe needs the model's own scheduled optimizer, not the one the test fixture passes in.</summary>
    internal static bool UsesPaperSchedule<T>(INeuralNetworkModel<T> network, string option)
        => network is ChronosBolt<T> && option == "TotalSteps"
            || network is YingLong<T> && option == "TotalTrainingSteps"
            || network is Timer<T> && option == "LearningRateDecay";

    internal static int TrainingSteps<T>(INeuralNetworkModel<T> network, string option, int steps)
        => UsesPaperSchedule(network, option) && network is not Timer<T> ? Math.Max(steps, 4) : steps;

    /// <summary>
    /// Measures an option of the fitting loop (epochs, batch size) by fitting four windows with the model's own optimizer:
    /// single training steps have neither epochs nor batches.
    /// </summary>
    internal static void AssertFitSchedule<T>(Type fixtureType, string option, Func<INeuralNetworkModel<T>> create, int[] inputShape)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int features = inputShape.Length > 1 ? inputShape[inputShape.Length - 1] : 1;
        int steps = inputShape.Length > 1 ? inputShape[inputShape.Length - 2] : inputShape[0];
        Tensor<T> Wave(int[] shape, double phase)
        {
            var values = new Tensor<T>(shape);
            for (int i = 0; i < values.Length; i++) values[i] = ops.FromDouble(0.5 * Math.Sin(0.37 * i + phase));
            return values;
        }

        const int windows = 4;
        var input = Wave(inputShape.Length > 1 ? new[] { windows, steps, features } : new[] { windows, steps }, 0.1);

        INeuralNetworkModel<T> Create()
        {
            var model = create();
            OptionSensitivityFixtureSetup.UseConstructorDefaults(model);
            return model;
        }

        void Fit(INeuralNetworkModel<T> model)
        {
            var optimizer = (GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>)((IOwnTrainingSetup<T>)model).ResolveTrainingOptimizer();
            ((GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>>)optimizer.GetOptions()).UseTrainingLossAsFitness = true;
            var target = Wave(model.Predict(input).Shape.ToArray(), 1.3);
            optimizer.Optimize(new AiDotNet.Models.Inputs.OptimizationInputData<T, Tensor<T>, Tensor<T>>
            {
                XTrain = input, YTrain = target, XValidation = input, YValidation = target, XTest = input, YTest = target,
            });
            if (optimizer.CurrentStep == 0) throw new InvalidOperationException("The fit made no update.");
        }

        var probe = new OptionSensitivityProbe<INeuralNetworkModel<T>>(Create,
            model => OptionSensitivityHarness.Fingerprint(model.GetParameters().Concat(model.Predict(input).ToArray()).Select(ops.ToDouble)),
            Fit,
            options =>
            {
                options.GetType().GetProperty("Epochs")?.SetValue(options, 2);
                options.GetType().GetProperty("BatchSize")?.SetValue(options, 1);
            },
            controlGroup: "forecaster-fit-schedule");
        OptionSensitivityHarness.AssertChangesObservableBehaviour(fixtureType, option, probe);
    }

    /// <summary>Turns on what the option acts in, for the control and the candidate alike.</summary>
    internal static void PrepareOptions(ModelOptions options, string option)
    {
        string type = options.GetType().Name;
        if (type == "CCDMOptions`1" && option is "ContrastiveTemperature" or "NumNegatives") Set("ContrastiveWeight", 0.5);
        if (type == "UniTSOptions`1" && option == "NumClasses") Set("TaskType", "classification");
        if (type == "GPT4TSOptions`1" && option == "NumClasses")
        {
            // Only the classification projection reads the class count. Start with a valid binary head.
            Set("Task", AiDotNet.Enums.TimeSeriesFoundationModelTask.Classification);
            Set("NumClasses", 2);
        }
        if (type == "TimeGPTOptions`1" && option == "FineTuningLearningRate") Set("FineTuningSteps", 2);
        if (type == "MOMENTOptions`1" && option == "MaskRatio")
        {
            // Imputation returns its window. As 16 steps of 4 features, that window agrees with the fixture's
            // architecture, which states 64 values in and 16 out.
            Set("Task", AiDotNet.Enums.TimeSeriesFoundationModelTask.Imputation);
            Set("ContextLength", 16);
            Set("NumFeatures", 4);
            Set("PatchLength", 4);
        }
        // Two epochs of the four windows, two at a time.
        if (type == "TCNOptions`1" && option is "Epochs" or "BatchSize")
        {
            Set("Epochs", 2);
            Set("BatchSize", 2);
        }
        // The limit matters once it is below the context.
        if (type == "TimesFMOptions`1" && option == "MaxContextLength")
            Set(option, options.GetType().GetProperty("ContextLength")?.GetValue(options) ?? throw new InvalidOperationException());
        // The total first matters while the rate decays, so end the warmup after one step.
        if (type == "ChronosBoltOptions`1" && option == "TotalSteps") SetSchedule("TotalSteps");
        if (type == "YingLongOptions`1" && option == "TotalTrainingSteps") SetSchedule("TotalTrainingSteps");

        void SetSchedule(string total)
        {
            Set("WarmupSteps", 1);
            Set(total, 6);
        }

        void Set(string name, object value)
        {
            var property = options.GetType().GetProperty(name)
                ?? throw new InvalidOperationException($"{type} has no {name}.");
            property.SetValue(options, value);
        }
    }

    /// <summary>The output that reads the option, or null for the standard observation.</summary>
    internal static long? Observe<T>(INeuralNetworkModel<T> network, string option)
    {
        if (network is Timer<T> decoder && option == "UseAutoregressiveDecoding")
        {
            decoder.SetTrainingMode(false);
            return Fingerprint(decoder.AutoregressiveForecast(Series<T>(decoder.SequenceLength), 2 * decoder.PredictionHorizon));
        }

        if (network is MOMENT<T> && option == "MaskRatio")
        {
            network.SetTrainingMode(false);
            return Fingerprint(network.Predict(ImputationWindow<T>()));
        }

        if (network is TCN<T> looped && ReadsTrainingLoop(network, option))
        {
            // The loop can hand back an earlier epoch's weights, so the steps it took are observed beside the forecast.
            network.SetTrainingMode(false);
            return OptionSensitivityHarness.Combine(Fingerprint(network.Predict(TrainingWindows(looped).Inputs)),
                TrainingLoop(network).CurrentStep);
        }

        if (!IsPretraining(network, option)) return null;
        network.SetTrainingMode(false);
        return network switch
        {
            Timer<T> timer => Fingerprint(timer.MaskedPretraining(Series<T>(timer.SequenceLength))),
            SimMTM<T> model => Fingerprint(model.PretrainSimilarityWeightedReconstruction(Series<T>(model.SequenceLength), seed: 7).reconstructed),
            TimeMAE<T> model => Fingerprint(model.PretrainMaskedReconstruction(Series<T>(model.SequenceLength), seed: 7).reconstructed),
            _ => null,
        };
    }

    /// <summary>The training that reads the option: a step that ends an epoch, or fine-tuning. False for the standard steps.</summary>
    internal static bool TryTrain<T>(INeuralNetworkModel<T> network, Tensor<T> input, string option)
    {
        if (network is TimeGPT<T> fineTuned && option is "FineTuningSteps" or "FineTuningLearningRate")
        {
            network.SetTrainingMode(false);
            var goal = new Tensor<T>(network.Predict(input).Shape.ToArray());
            goal.Fill(MathHelper.GetNumericOperations<T>().One);
            fineTuned.FineTune(new List<Tensor<T>> { input }, new List<Tensor<T>> { goal });
            network.SetTrainingMode(false);
            return true;
        }

        if (network is MOMENT<T> && option == "MaskRatio")
        {
            network.SetTrainingMode(true);
            network.Train(ImputationWindow<T>(), ImputationWindow<T>());
            network.SetTrainingMode(false);
            return true;
        }

        if (network is TCN<T> looped && ReadsTrainingLoop(network, option))
        {
            // The model's own optimizer runs the loop, as it does when the builder trains the model. The standard probe
            // calls this once per training step; one run is enough.
            var optimizer = TrainingLoop(network);
            if (optimizer.CurrentStep > 0) return true;
            if (optimizer.GetOptions() is GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> settings)
            {
                settings.UseTrainingLossAsFitness = true;
                settings.Seed ??= 1337; // It shuffles the windows, which must not differ between the probe's runs.
            }

            var (inputs, targets) = TrainingWindows(looped);
            optimizer.Optimize(new AiDotNet.Models.Inputs.OptimizationInputData<T, Tensor<T>, Tensor<T>>
            {
                XTrain = inputs, YTrain = targets, XValidation = inputs, YValidation = targets, XTest = inputs, YTest = targets,
            });
            return true;
        }

        if (network is not Timer<T> || option != "LearningRateDecay") return false;
        network.SetTrainingMode(false);
        var target = new Tensor<T>(network.Predict(input).Shape.ToArray());
        target.Fill(MathHelper.GetNumericOperations<T>().One);
        network.SetTrainingMode(true);
        network.Train(input, target);
        network.SetTrainingMode(false);
        var timerOptimizer = typeof(Timer<T>).GetField("_optimizer", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(network)
            as GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>
            ?? throw new InvalidOperationException("Timer has no gradient-based optimizer.");
        timerOptimizer.OnEpochEnd();
        return true;
    }

    private static GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> TrainingLoop<T>(INeuralNetworkModel<T> network)
        => network is IOwnTrainingSetup<T> setup && setup.ResolveTrainingOptimizer() is GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer
            ? optimizer
            : throw new InvalidOperationException($"{network.GetType().Name} has no gradient-based optimizer of its own.");

    /// <summary>Four windows of one series, with the steps that follow each.</summary>
    private static (Tensor<T> Inputs, Tensor<T> Targets) TrainingWindows<T>(TCN<T> model)
    {
        const int windows = 4;
        var options = (TCNOptions<T>)model.GetOptions();
        int past = options.LookbackWindow, future = options.ForecastHorizon, features = model.NumFeatures;
        return (Series<T>(windows * past * features).Reshape(new[] { windows, past, features }), Series<T>(windows * future).Reshape(new[] { windows, future }));
    }

    private static Tensor<T> ImputationWindow<T>() => Series<T>(64).Reshape(new[] { 1, 16, 4 });

    private static Tensor<T> Series<T>(int length)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var series = new Tensor<T>(new[] { length });
        for (int t = 0; t < length; t++) series.SetFlat(t, ops.FromDouble(Math.Sin(0.37 * t) + 0.02 * t));
        return series;
    }

    private static long Fingerprint<T>(Tensor<T> values)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return OptionSensitivityHarness.Fingerprint(values.ToArray().Select(ops.ToDouble));
    }
}
