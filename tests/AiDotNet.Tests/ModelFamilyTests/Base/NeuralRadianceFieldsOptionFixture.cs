using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralRadianceFields.Data;
using AiDotNet.NeuralRadianceFields.Models;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Exercises <see cref="InstantNGP{T}"/> and <see cref="GaussianSplatting{T}"/> options whose
/// effect lives on their image-rendering, occupancy-grid, image-space training, densification,
/// spatial-index, or point-cloud-initialization APIs rather than the generic <c>[N, 6]</c>
/// point-query <c>Predict</c>/<c>Train</c> path.
/// </summary>
internal static class NeuralRadianceFieldsOptionFixture
{
    internal static bool HandlesInstantNGP(string option) => option is
        "RenderSamples" or "RenderNearBound"
        or "OccupancyDecay" or "OccupancyJitter" or "OccupancySamplesPerCell" or "OccupancyThreshold";

    internal static bool HandlesGaussianSplatting(string option) => option is
        "PositionLearningRate" or "ColorLearningRate" or "OpacityLearningRate"
        or "ScaleLearningRate" or "RotationLearningRate"
        or "EnableDensification" or "DensificationInterval"
        or "DensificationStartIteration" or "DensificationEndIteration"
        or "SplitGradientThreshold" or "GradientNormThreshold" or "GradientAccumulationWindow"
        or "SplitPositionJitter" or "SplitScaleFactor" or "SplitOpacityFactor" or "SplitOpacityMax"
        or "PruneOpacityThreshold" or "OpacityPruneThreshold" or "MaxGaussianCount"
        or "DefaultPointSpacing" or "InitialNeighborSearchScale"
        or "EnableSpatialIndex" or "SpatialIndexRadius";

    internal static long ObserveInstantNGP<T>(InstantNGP<T> sourceModel, string option)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var src = (InstantNGPOptions<T>)sourceModel.GetOptions();

        var options = new InstantNGPOptions<T>
        {
            Seed = src.Seed ?? 42,
            HashTableSize = 64,
            NumLevels = 2,
            FeaturesPerLevel = 2,
            FinestResolution = 32,
            CoarsestResolution = 8,
            MlpHiddenDim = 8,
            MlpNumLayers = 1,
            FeatureDim = 4,
            ColorHiddenDim = 8,
            ColorNumLayers = 1,
            LearningRate = src.LearningRate,
            UseOccupancyGrid = option is "OccupancyDecay" or "OccupancyJitter" or "OccupancySamplesPerCell" or "OccupancyThreshold",
            OccupancyGridResolution = 4,
            OccupancyUpdateInterval = 1,
            // The grid starts at one and keeps the larger of its decayed value and the sampled density, so for the first
            // updates the decayed start hides every sample. Without it the grid holds what the samples found.
            OccupancyDecay = option is "OccupancyJitter" or "OccupancySamplesPerCell" ? 0.0 : src.OccupancyDecay,
            OccupancyThreshold = src.OccupancyThreshold,
            OccupancySamplesPerCell = src.OccupancySamplesPerCell,
            OccupancyJitter = src.OccupancyJitter,
            RenderSamples = option is "RenderSamples" ? src.RenderSamples : 8,
            RenderNearBound = src.RenderNearBound,
            RenderFarBound = src.RenderFarBound,
            SceneMin = new Vector<T>(new[] { ops.FromDouble(-0.1), ops.FromDouble(-0.1), ops.FromDouble(-0.1) }),
            SceneMax = new Vector<T>(new[] { ops.FromDouble(0.1), ops.FromDouble(0.1), ops.FromDouble(0.1) }),
        };

        using var model = new InstantNGP<T>(options);

        var camPos = new Vector<T>(new[] { ops.Zero, ops.Zero, ops.Zero });
        var camRot = new Matrix<T>(3, 3);
        camRot[0, 0] = ops.One;
        camRot[1, 1] = ops.One;
        camRot[2, 2] = ops.One;

        if (option is "OccupancyDecay" or "OccupancyJitter" or "OccupancySamplesPerCell" or "OccupancyThreshold")
        {
            var input = new Tensor<T>(new[] { 2, 6 }, new Vector<T>(new[]
            {
                ops.FromDouble(0.01), ops.FromDouble(0.02), ops.FromDouble(0.03), ops.Zero, ops.Zero, ops.One,
                ops.FromDouble(-0.02), ops.FromDouble(0.01), ops.FromDouble(-0.01), ops.Zero, ops.One, ops.Zero,
            }));
            var target = new Tensor<T>(new[] { 2, 4 }, new Vector<T>(new[]
            {
                ops.FromDouble(0.5), ops.FromDouble(0.2), ops.FromDouble(0.8), ops.FromDouble(0.5),
                ops.FromDouble(0.1), ops.FromDouble(0.7), ops.FromDouble(0.3), ops.FromDouble(0.2),
            }));
            model.Train(input, target);
            model.Train(input, target);

            var rendered = model.RenderImage(camPos, camRot, imageWidth: 2, imageHeight: 2, focalLength: ops.FromDouble(2.0));
            var renderedFp = OptionSensitivityHarness.Fingerprint(
                Enumerable.Range(0, rendered.Length).Select(i => ops.ToDouble(rendered[i])));
            var flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
            var gridField = typeof(InstantNGP<T>).GetField("_occupancyGrid", flags);
            var bitfieldField = typeof(InstantNGP<T>).GetField("_occupancyBitfield", flags);
            long combined = renderedFp;
            if (gridField?.GetValue(model) is Tensor<T> occupancyGrid)
            {
                var gridFp = OptionSensitivityHarness.Fingerprint(
                    Enumerable.Range(0, occupancyGrid.Length).Select(i => ops.ToDouble(occupancyGrid[i])));
                combined = OptionSensitivityHarness.Combine(combined, gridFp);
            }
            if (bitfieldField?.GetValue(model) is uint[] bitfield)
            {
                var bitFp = OptionSensitivityHarness.Fingerprint(bitfield.Select(b => (double)b));
                combined = OptionSensitivityHarness.Combine(combined, bitFp);
            }
            return combined;
        }
        else
        {
            var rendered = model.RenderImage(camPos, camRot, imageWidth: 2, imageHeight: 2, focalLength: ops.FromDouble(2.0));
            return OptionSensitivityHarness.Fingerprint(
                Enumerable.Range(0, rendered.Length).Select(i => ops.ToDouble(rendered[i])));
        }
    }

    internal static long ObserveGaussianSplatting<T>(GaussianSplatting<T> sourceModel, string option)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var src = (GaussianSplattingOptions)sourceModel.GetOptions();

        if (option is "DefaultPointSpacing" or "InitialNeighborSearchScale")
        {
            var options = new GaussianSplattingOptions(src)
            {
                Seed = src.Seed ?? 42,
                ShDegree = 0,
                EnableSpatialIndex = false,
                MinScale = option == "InitialNeighborSearchScale" ? 0.1 : src.MinScale,
            };
            var cloud = new Matrix<T>(2, 3);
            if (option == "InitialNeighborSearchScale")
            {
                cloud[1, 0] = ops.FromDouble(0.01);
            }
            using var model = new GaussianSplatting<T>(options, initialPointCloud: cloud);
            var parameters = model.GetParameters();
            return OptionSensitivityHarness.Fingerprint(
                Enumerable.Range(0, parameters.Length).Select(i => ops.ToDouble(parameters[i])));
        }

        if (option is "EnableSpatialIndex" or "SpatialIndexRadius")
        {
            var options = new GaussianSplattingOptions(src)
            {
                Seed = src.Seed ?? 42,
                ShDegree = 0,
            };
            if (option == "SpatialIndexRadius")
            {
                options.EnableSpatialIndex = true;
            }
            var cloud = new Matrix<T>(2, 3);
            cloud[0, 0] = ops.Zero;
            cloud[1, 0] = ops.FromDouble(0.1);
            using var model = new GaussianSplatting<T>(options, initialPointCloud: cloud);
            // Query at cell 3 (x = 0.40, cellSize = 0.125) so gridRadius=2 excludes the Gaussians
            // while EnableSpatialIndex=false or SpatialIndexRadius=3 includes them.
            var query = new Tensor<T>(new[] { 1, 6 }, new Vector<T>(new[]
            {
                ops.FromDouble(0.40), ops.Zero, ops.Zero, ops.Zero, ops.Zero, ops.One,
            }));
            var output = model.Predict(query);
            return OptionSensitivityHarness.Fingerprint(
                Enumerable.Range(0, output.Length).Select(i => ops.ToDouble(output[i])));
        }

        if (option is "PositionLearningRate" or "ColorLearningRate" or "OpacityLearningRate"
            or "ScaleLearningRate" or "RotationLearningRate")
        {
            var options = new GaussianSplattingOptions(src)
            {
                Seed = src.Seed ?? 42,
                ShDegree = 0,
                EnableSpatialIndex = false,
                EnableDensification = false,
                MaxGaussians = 16,
            };
            using var model = new GaussianSplatting<T>(options);
            var loader = ImageTrainingDataLoaders.FromViews(BuildViews<T>(), seed: 17);
            model.TrainOnImageBatch(loader, raysPerBatch: 4, optimizerOptions: null);
            model.TrainOnImageBatch(loader, raysPerBatch: 4, optimizerOptions: null);
            var parameters = model.GetParameters();
            return OptionSensitivityHarness.Fingerprint(
                Enumerable.Range(0, parameters.Length).Select(i => ops.ToDouble(parameters[i])));
        }

        // Densification and pruning options: exercise via TrainOnImageBatch.
        var densifyOptions = new GaussianSplattingOptions(src)
        {
            Seed = src.Seed ?? 42,
            ShDegree = 0,
            EnableSpatialIndex = false,
            MaxGaussians = 64,
        };
        if (option != "EnableDensification") densifyOptions.EnableDensification = true;
        if (option != "DensificationStartIteration") densifyOptions.DensificationStartIteration = 1;
        if (option != "DensificationEndIteration") densifyOptions.DensificationEndIteration = 10_000;
        if (option != "DensificationInterval") densifyOptions.DensificationInterval = option == "GradientAccumulationWindow" ? 3 : 1;
        if (option == "SplitOpacityMax") densifyOptions.SplitOpacityFactor = 10.0;
        if (option != "GradientNormThreshold" && option != "SplitGradientThreshold")
        {
            densifyOptions.GradientNormThreshold = 1e-9;
        }
        else if (option == "SplitGradientThreshold")
        {
            densifyOptions.GradientNormThreshold = null;
        }
        if (option != "OpacityPruneThreshold" && option != "PruneOpacityThreshold")
        {
            densifyOptions.OpacityPruneThreshold = 0.005;
        }
        else if (option == "PruneOpacityThreshold")
        {
            densifyOptions.OpacityPruneThreshold = null;
        }
        if (option != "MaxGaussianCount")
        {
            densifyOptions.MaxGaussianCount = null;
        }

        using var densifyModel = new GaussianSplatting<T>(densifyOptions);
        var densifyLoader = ImageTrainingDataLoaders.FromViews(BuildViews<T>(), seed: 17);
        int steps = option is "DensificationEndIteration" or "DensificationInterval" or "GradientAccumulationWindow" ? 6 : 4;
        for (int step = 0; step < steps; step++)
        {
            densifyModel.TrainOnImageBatch(densifyLoader, raysPerBatch: 4, optimizerOptions: null);
        }

        var densifyParams = densifyModel.GetParameters();
        var countFp = OptionSensitivityHarness.Fingerprint(new[] { (double)densifyModel.GaussianCount });
        var paramsFp = OptionSensitivityHarness.Fingerprint(
            Enumerable.Range(0, densifyParams.Length).Select(i => ops.ToDouble(densifyParams[i])));
        return OptionSensitivityHarness.Combine(countFp, paramsFp);
    }

    private static ImageView<T>[] BuildViews<T>(int count = 2, int height = 4, int width = 4)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var views = new ImageView<T>[count];
        for (int v = 0; v < count; v++)
        {
            var photo = new T[height * width * 3];
            for (int i = 0; i < photo.Length; i++)
            {
                photo[i] = ops.FromDouble((i % 7) / 7.0);
            }

            var pose = new[] { ops.Zero, ops.Zero, ops.FromDouble(v * -1.0) };
            var rotation = new Matrix<T>(3, 3);
            rotation[0, 0] = ops.One;
            rotation[1, 1] = ops.One;
            rotation[2, 2] = ops.One;

            views[v] = new ImageView<T>(
                new Tensor<T>(new[] { height, width, 3 }, new Vector<T>(photo)),
                new Vector<T>(pose),
                rotation,
                focalLength: ops.Zero);
        }

        return views;
    }
}
