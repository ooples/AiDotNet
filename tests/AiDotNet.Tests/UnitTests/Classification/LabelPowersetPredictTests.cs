using AiDotNet.Classification.MultiLabel;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

public class LabelPowersetPredictTests
{
    [Fact]
    public void Predict_DecodesPredictedClassCombination_NotMarginalThreshold()
    {
        // Three training label combinations: [1,1,0], [1,0,1], [0,1,1] — never [1,1,1].
        // Near the origin, all three classes have ~1/3 probability, so each label's marginal
        // probability is ~2/3 > 0.5. Thresholding marginals would predict the unseen [1,1,1],
        // whereas Label Powerset must decode the argmax class combination.
        var x = new Matrix<double>(new double[,]
        {
            { -1.0,  0.0 }, {  1.0,  0.0 }, {  0.0, -1.0 }, {  0.0,  1.0 }, // class 0: [1,1,0] (4 samples -> highest prior)
            { -1.0,  0.1 }, {  1.0, -0.1 }, {  0.1,  1.0 },                 // class 1: [1,0,1] (3 samples)
            { -1.0, -0.1 }, {  1.0,  0.1 }, { -0.1,  1.0 },                 // class 2: [0,1,1] (3 samples)
        });
        var y = new Matrix<double>(new double[,]
        {
            { 1, 1, 0 }, { 1, 1, 0 }, { 1, 1, 0 }, { 1, 1, 0 },
            { 1, 0, 1 }, { 1, 0, 1 }, { 1, 0, 1 },
            { 0, 1, 1 }, { 0, 1, 1 }, { 0, 1, 1 },
        });

        var lp = new LabelPowerset<double>(() => new GaussianNaiveBayes<double>());
        lp.Train(x, y);

        var query = new Matrix<double>(new double[,] { { 0.0, 0.0 } });
        var probs = lp.PredictProbabilities(query);
        var pred = lp.Predict(query);

        // Verify marginal probabilities are all > 0.5 at this query point
        Assert.True(probs[0, 0] > 0.5 && probs[0, 1] > 0.5 && probs[0, 2] > 0.5,
            $"Expected all marginal probs > 0.5, got [{probs[0, 0]}, {probs[0, 1]}, {probs[0, 2]}].");

        // LabelPowerset.Predict must NOT predict the unseen [1, 1, 1] combination
        double sum = pred[0, 0] + pred[0, 1] + pred[0, 2];
        Assert.Equal(2.0, sum);
    }

    [Fact]
    public void LabelPowerset_SerializeDeserializeAndClone_PreservePredictions()
    {
        var x = new Matrix<double>(new double[,]
        {
            { 0.0, 0.0 }, { 0.1, 0.2 },
            { 5.0, 5.0 }, { 5.2, 4.9 },
            { 0.0, 5.0 }, { 0.2, 5.1 },
        });
        var y = new Matrix<double>(new double[,]
        {
            { 1, 0, 0 }, { 1, 0, 0 },
            { 0, 1, 1 }, { 0, 1, 1 },
            { 1, 0, 1 }, { 1, 0, 1 },
        });

        var lp = new LabelPowerset<double>(() => new GaussianNaiveBayes<double>());
        lp.Train(x, y);

        var loaded = new LabelPowerset<double>(() => new GaussianNaiveBayes<double>());
        loaded.Deserialize(lp.Serialize());
        var cloned = (LabelPowerset<double>)lp.Clone();

        var expectedPred = lp.Predict(x);
        var expectedProbs = lp.PredictProbabilities(x);

        foreach (var copy in new[] { loaded, cloned })
        {
            var pred = copy.Predict(x);
            var probs = copy.PredictProbabilities(x);
            for (int i = 0; i < x.Rows; i++)
            {
                for (int j = 0; j < y.Columns; j++)
                {
                    Assert.Equal(expectedPred[i, j], pred[i, j]);
                    Assert.Equal(expectedProbs[i, j], probs[i, j], 12);
                }
            }
        }
    }

    [Fact]
    public void BinaryRelevance_SerializeDeserializeAndClone_PreservePredictions()
    {
        var x = new Matrix<double>(new double[,]
        {
            { 0.0, 0.0 }, { 0.1, 0.2 },
            { 5.0, 5.0 }, { 5.2, 4.9 },
            { 0.0, 5.0 }, { 0.2, 5.1 },
        });
        var y = new Matrix<double>(new double[,]
        {
            { 1, 0, 0 }, { 1, 0, 0 },
            { 0, 1, 1 }, { 0, 1, 1 },
            { 1, 0, 1 }, { 1, 0, 1 },
        });

        var br = new BinaryRelevance<double>(() => new GaussianNaiveBayes<double>());
        br.Train(x, y);

        var loaded = new BinaryRelevance<double>(() => new GaussianNaiveBayes<double>());
        loaded.Deserialize(br.Serialize());
        var cloned = (BinaryRelevance<double>)br.Clone();

        var expectedPred = br.Predict(x);
        var expectedProbs = br.PredictProbabilities(x);

        foreach (var copy in new[] { loaded, cloned })
        {
            var pred = copy.Predict(x);
            var probs = copy.PredictProbabilities(x);
            for (int i = 0; i < x.Rows; i++)
            {
                for (int j = 0; j < y.Columns; j++)
                {
                    Assert.Equal(expectedPred[i, j], pred[i, j]);
                    Assert.Equal(expectedProbs[i, j], probs[i, j], 12);
                }
            }
        }
    }
}
