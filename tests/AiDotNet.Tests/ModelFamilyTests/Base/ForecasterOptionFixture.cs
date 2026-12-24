using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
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
            || network is UniTS<T> && option == "NumClasses"
            || network is TimeGPT<T> && option is "FineTuningSteps" or "FineTuningLearningRate"
                or "ConfidenceLevel" or "UseConformalPrediction"
            || network is MOMENT<T> && option == "MaskRatio"
            || network is TimesFM<T> && option == "MaxContextLength"
                ? "forecaster-" + option
                : string.Empty;

    private static bool IsPretraining<T>(INeuralNetworkModel<T> network, string option)
        => network is Timer<T> or SimMTM<T> or TimeMAE<T> && option == "MaskRatio"
            || network is SimMTM<T> && option == "SimilarityTemperature";

    /// <summary>The probe needs the model's own scheduled optimizer, not the one the test fixture passes in.</summary>
    internal static bool UsesPaperSchedule<T>(INeuralNetworkModel<T> network, string option)
        => network is ChronosBolt<T> && option == "TotalSteps"
            || network is YingLong<T> && option == "TotalTrainingSteps"
            || network is TOTO<T> && option is "StableSteps" or "DecaySteps"
            || network is Timer<T> && option == "LearningRateDecay";

    internal static int TrainingSteps<T>(INeuralNetworkModel<T> network, string option, int steps)
        => UsesPaperSchedule(network, option) && network is not Timer<T> ? Math.Max(steps, 4) : steps;

    /// <summary>Turns on what the option acts in, for the control and the candidate alike.</summary>
    internal static void PrepareOptions(ModelOptions options, string option)
    {
        string type = options.GetType().Name;
        if (type == "CCDMOptions`1" && option is "ContrastiveTemperature" or "NumNegatives") Set("ContrastiveWeight", 0.5);
        if (type == "UniTSOptions`1" && option == "NumClasses") Set("TaskType", "classification");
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
        // The limit matters once it is below the context.
        if (type == "TimesFMOptions`1" && option == "MaxContextLength")
            Set(option, options.GetType().GetProperty("ContextLength")?.GetValue(options) ?? throw new InvalidOperationException());
        // The total first matters while the rate decays, so end the warmup after one step.
        if (type == "ChronosBoltOptions`1" && option == "TotalSteps") SetSchedule("TotalSteps");
        if (type == "YingLongOptions`1" && option == "TotalTrainingSteps") SetSchedule("TotalTrainingSteps");
        // Both lengths first matter in the decay, so shorten the three phases until four steps reach its end.
        if (type == "TOTOOptions`1" && option is "StableSteps" or "DecaySteps")
        {
            Set("WarmupSteps", 1);
            Set("StableSteps", 1);
            Set("DecaySteps", 2);
        }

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

        if (network is TimeGPT<T> forecaster && option is "ConfidenceLevel" or "UseConformalPrediction")
        {
            network.SetTrainingMode(false);
            var series = Series<T>(forecaster.SequenceLength);
            // Without conformal prediction the model has its point forecast only.
            if (!forecaster.UseConformalPrediction) return Fingerprint(forecaster.Predict(series));
            var ops = MathHelper.GetNumericOperations<T>();
            var forecast = forecaster.Predict(series);
            var contexts = Enumerable.Repeat(series, 39).ToList();
            var actuals = Enumerable.Range(1, 39)
                .Select(error => AiDotNetEngine.Current.TensorAddScalar(forecast, ops.FromDouble(error))).ToList();
            forecaster.CalibrateConformalPrediction(contexts, actuals);
            return Fingerprint(forecaster.ForecastWithIntervals(series).Upper);
        }

        if (network is MOMENT<T> && option == "MaskRatio")
        {
            network.SetTrainingMode(false);
            return Fingerprint(network.Predict(ImputationWindow<T>()));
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

        if (network is not Timer<T> || option != "LearningRateDecay") return false;
        network.SetTrainingMode(false);
        var target = new Tensor<T>(network.Predict(input).Shape.ToArray());
        target.Fill(MathHelper.GetNumericOperations<T>().One);
        network.SetTrainingMode(true);
        network.Train(input, target);
        network.SetTrainingMode(false);
        var optimizer = typeof(Timer<T>).GetField("_optimizer", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(network)
            as GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>
            ?? throw new InvalidOperationException("Timer has no gradient-based optimizer.");
        optimizer.OnEpochEnd();
        return true;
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
