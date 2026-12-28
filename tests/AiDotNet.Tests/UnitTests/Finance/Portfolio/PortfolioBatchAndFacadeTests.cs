using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance.Portfolio;

/// <summary>
/// End-to-end verification of batched prediction, batched and AiModelBuilder training, small-universe
/// gradient flow, and bit-exact save/reload for <see cref="GraphAttentionPortfolio{T}"/> and
/// <see cref="SignatureInformedTransformer{T}"/>.
/// </summary>
public class PortfolioBatchAndFacadeTests
{
    private static Tensor<double> SyntheticReturnBatch(int batch, int steps, int assets, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var tensor = new Tensor<double>(new[] { batch, steps, assets });
        for (int b = 0; b < batch; b++)
        {
            for (int t = 0; t < steps; t++)
            {
                for (int a = 0; a < assets; a++)
                {
                    double drift = a < assets / 2 ? 0.004 : -0.002;
                    tensor[(b * steps + t) * assets + a] = drift + ((rng.NextDouble() - 0.5) * 0.01);
                }
            }
        }
        return tensor;
    }

    private static Tensor<double> SyntheticPriceBatch(int batch, int steps, int assets, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var tensor = new Tensor<double>(new[] { batch, steps, assets });
        for (int b = 0; b < batch; b++)
        {
            for (int a = 0; a < assets; a++)
            {
                double price = 100.0 + (5.0 * a) + (2.0 * b);
                for (int t = 0; t < steps; t++)
                {
                    price *= 1.0 + (a == 0 ? 0.003 : -0.001) + ((rng.NextDouble() - 0.5) * 0.015);
                    tensor[(b * steps + t) * assets + a] = price;
                }
            }
        }
        return tensor;
    }

    [Fact]
    public void GraphAttentionPortfolio_HandlesShortWindowWithoutReshapeCrash()
    {
        // Regression for [32, 6] window against default CorrelationWindow = 756 (previously threw
        // "Cannot reshape tensor with 192 elements to shape [6, 756]").
        const int assets = 6;
        var model = new GraphAttentionPortfolio<double>(new GraphAttentionPortfolioOptions<double>
        {
            NumAssets = assets,
            CorrelationWindow = 756,
            VolatilityLookback = 30,
            NumHeads = 2,
            AttentionFeatureDimension = 4,
            DropoutRate = 0.0,
            Seed = 42,
        });

        var shortPanel = new Tensor<double>(new[] { 32, assets });
        var rng = RandomHelper.CreateSeededRandom(7);
        for (int i = 0; i < shortPanel.Length; i++) shortPanel[i] = (rng.NextDouble() - 0.5) * 0.02;

        var scores = model.Predict(shortPanel);
        Assert.Equal(new[] { assets }, scores.Shape.ToArray());
        for (int i = 0; i < scores.Length; i++)
            Assert.False(double.IsNaN(scores[i]) || double.IsInfinity(scores[i]));

        var weights = model.OptimizePortfolio(shortPanel);
        Assert.Equal(assets, weights.Length);
        Assert.Equal(1.0, weights.ToArray().Sum(), 8);
    }

    [Fact]
    public void GraphAttentionPortfolio_SmallUniverseLearnsWithoutGradientCollapse()
    {
        // Small asset universe (4 assets) with L1 = 0: must not suffer BatchNorm collapse or dead-ReLU
        // lockup; training on Sharpe objective must update weights and improve or maintain finite Sharpe.
        const int assets = 4;
        const int windowLen = 24;
        const int horizon = 12;
        var model = new GraphAttentionPortfolio<double>(new GraphAttentionPortfolioOptions<double>
        {
            NumAssets = assets,
            CorrelationWindow = windowLen,
            VolatilityLookback = 5,
            NumHeads = 2,
            AttentionFeatureDimension = 4,
            DropoutRate = 0.0,
            L1Regularization = 0.0,
            Seed = 19,
        });

        var panel = SyntheticReturnBatch(1, windowLen + horizon, assets, 19);
        var window = new Tensor<double>(new[] { windowLen, assets });
        var holding = new Tensor<double>(new[] { horizon, assets });
        for (int t = 0; t < windowLen; t++)
            for (int a = 0; a < assets; a++) window[t, a] = panel[0, t, a];
        for (int t = 0; t < horizon; t++)
            for (int a = 0; a < assets; a++) holding[t, a] = panel[0, windowLen + t, a];

        var beforeParams = model.GetParameters().ToArray();
        double beforeLoss = model.PortfolioLoss(model.OptimizePortfolio(window), holding);
        for (int step = 0; step < 30; step++)
            model.Train(window, holding);
        var afterParams = model.GetParameters().ToArray();
        double afterLoss = model.PortfolioLoss(model.OptimizePortfolio(window), holding);

        Assert.Contains(Enumerable.Range(0, beforeParams.Length), i => Math.Abs(beforeParams[i] - afterParams[i]) > 1e-8);
        Assert.False(double.IsNaN(afterLoss) || double.IsInfinity(afterLoss));
        Assert.True(afterLoss < beforeLoss, $"Expected Sharpe loss to decrease on small universe: before={beforeLoss:G6}, after={afterLoss:G6}");
    }

    [Fact(Timeout = 120000)]
    public async Task GraphAttentionPortfolio_TrainsThroughAiModelBuilder_BatchedPredict_AndSaveReloadBitExact()
    {
        await Task.Yield();
        const int batch = 4;
        const int windowLen = 20;
        const int horizon = 10;
        const int assets = 6;

        var options = new GraphAttentionPortfolioOptions<double>
        {
            NumAssets = assets,
            CorrelationWindow = windowLen,
            VolatilityLookback = 5,
            NumHeads = 2,
            AttentionFeatureDimension = 4,
            DropoutRate = 0.0,
            L1Regularization = 1e-3,
            Seed = 101,
        };
        var model = new GraphAttentionPortfolio<double>(options);
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                MaxIterations = 3,
                BatchSize = 2,
                UseEarlyStopping = false,
                InitialLearningRate = 1e-3,
                Seed = 101,
            });

        var x = SyntheticReturnBatch(batch, windowLen, assets, 101);
        var y = SyntheticReturnBatch(batch, horizon, assets, 202);
        var before = model.GetParameters().ToArray();

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();

        var after = model.GetParameters().ToArray();
        Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != after[i]);

        // Batched rank-3 Predict -> [batch, assets]
        var pred3d = result.Predict(x);
        Assert.Equal(new[] { batch, assets }, pred3d.Shape.ToArray());

        // Flattened rank-2 Predict [batch, windowLen * assets] -> [batch, assets]
        var xFlat = new Tensor<double>(x.ToArray(), new[] { batch, windowLen * assets });
        var predFlat = result.Predict(xFlat);
        Assert.Equal(new[] { batch, assets }, predFlat.Shape.ToArray());
        for (int i = 0; i < pred3d.Length; i++)
            Assert.Equal(pred3d[i], predFlat[i], 12);

        // Save/Reload bit-exact
        var bytes = model.Serialize();
        var reloaded = new GraphAttentionPortfolio<double>(options);
        reloaded.Deserialize(bytes);
        var predReloaded = reloaded.Predict(x);
        Assert.Equal(pred3d.Shape.ToArray(), predReloaded.Shape.ToArray());
        for (int i = 0; i < pred3d.Length; i++)
            Assert.Equal(pred3d[i], predReloaded[i], 12);
    }

    [Fact]
    public void SignatureInformedTransformer_BatchedPredict_HandlesRank3_FlattenedRank2_AndSingleStepBatch()
    {
        const int batch = 5;
        const int lookback = 10;
        const int assets = 6;

        var model = new SignatureInformedTransformer<double>(new SignatureInformedTransformerOptions<double>
        {
            NumAssets = assets,
            LookbackWindow = lookback,
            ModelDimension = 16,
            NumHeads = 2,
            DropoutRate = 0.0,
            Seed = 33,
        });

        var x3d = SyntheticPriceBatch(batch, lookback, assets, 33);
        var pred3d = model.Predict(x3d);
        Assert.Equal(new[] { batch, assets }, pred3d.Shape.ToArray());

        // Flattened rank-2 [batch, lookback * assets] -> [batch, assets]
        var xFlat = new Tensor<double>(x3d.ToArray(), new[] { batch, lookback * assets });
        var predFlat = model.Predict(xFlat);
        Assert.Equal(new[] { batch, assets }, predFlat.Shape.ToArray());
        for (int i = 0; i < pred3d.Length; i++)
            Assert.Equal(pred3d[i], predFlat[i], 12);

        // LookbackWindow == 1 tabular batch [batch, assets] -> [batch, assets]
        var singleStepModel = new SignatureInformedTransformer<double>(new SignatureInformedTransformerOptions<double>
        {
            NumAssets = assets,
            LookbackWindow = 1,
            ModelDimension = 16,
            NumHeads = 2,
            DropoutRate = 0.0,
            Seed = 33,
        });
        var tabularBatch = new Tensor<double>(new[] { batch, assets });
        var rng = RandomHelper.CreateSeededRandom(34);
        for (int i = 0; i < tabularBatch.Length; i++) tabularBatch[i] = 100.0 + (rng.NextDouble() * 10.0);

        var predTabular = singleStepModel.Predict(tabularBatch);
        Assert.Equal(new[] { batch, assets }, predTabular.Shape.ToArray());
        for (int i = 0; i < predTabular.Length; i++)
            Assert.False(double.IsNaN(predTabular[i]) || double.IsInfinity(predTabular[i]));
    }

    [Fact(Timeout = 120000)]
    public async Task SignatureInformedTransformer_TrainsThroughAiModelBuilder_AndSaveReloadBitExact()
    {
        await Task.Yield();
        const int batch = 4;
        const int lookback = 10;
        const int assets = 6;

        var options = new SignatureInformedTransformerOptions<double>
        {
            NumAssets = assets,
            LookbackWindow = lookback,
            ModelDimension = 16,
            NumHeads = 2,
            DropoutRate = 0.0,
            CVaRAlpha = 0.8,
            Seed = 55,
        };
        var model = new SignatureInformedTransformer<double>(options);
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                MaxIterations = 3,
                BatchSize = 2,
                UseEarlyStopping = false,
                InitialLearningRate = 1e-3,
                Seed = 55,
            });

        var x = SyntheticPriceBatch(batch, lookback, assets, 55);
        var y = new Tensor<double>(new[] { batch, assets });
        var rng = RandomHelper.CreateSeededRandom(66);
        for (int i = 0; i < y.Length; i++) y[i] = (rng.NextDouble() - 0.5) * 0.5;
        var before = model.GetParameters().ToArray();

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();

        var after = model.GetParameters().ToArray();
        Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != after[i]);

        var pred = result.Predict(x);
        Assert.Equal(new[] { batch, assets }, pred.Shape.ToArray());
        for (int i = 0; i < pred.Length; i++)
            Assert.False(double.IsNaN(pred[i]) || double.IsInfinity(pred[i]));

        // Save/Reload bit-exact on the trained model instance
        var predModel = model.Predict(x);
        var bytes = model.Serialize();
        var reloaded = new SignatureInformedTransformer<double>(options);
        reloaded.Deserialize(bytes);
        var predReloaded = reloaded.Predict(x);
        Assert.Equal(predModel.Shape.ToArray(), predReloaded.Shape.ToArray());
        for (int i = 0; i < predModel.Length; i++)
            Assert.Equal(predModel[i], predReloaded[i], 12);
    }
}
