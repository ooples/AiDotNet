using System;
using System.Threading.Tasks;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Streaming;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>Online k-means takes new rows one by one or together, with the same result.</summary>
public class OnlineKMeansPartialFitTests
{
    private static readonly Matrix<double> Data = Matrix<double>(Case("birch", "in-parts"), "data");

    [Fact(Timeout = 120000)]
    public async Task OnlineKMeans_RowByRow_IsTheSameAsAllAtOnce()
    {
        await Task.Yield();
        var together = new OnlineKMeans<double>(new OnlineKMeansOptions<double> { NumClusters = 4, Seed = 5 });
        var single = new OnlineKMeans<double>(new OnlineKMeansOptions<double> { NumClusters = 4, Seed = 5 });
        var first = Data.GetSubMatrix(0, 0, 120, Data.Columns);
        var second = Data.GetSubMatrix(120, 0, 40, Data.Columns);
        together.PartialFit(first);
        single.PartialFit(first);
        together.PartialFit(second);
        for (int i = 0; i < second.Rows; i++) single.PartialFit(second.GetRow(i));

        Assert.Equal(160, together.TotalPointsSeen);
        Assert.Equal(160, single.TotalPointsSeen);
        Assert.Equal(single.Predict(Data).ToArray(), together.Predict(Data).ToArray());
        Assert.Equal(single.ClusterCenters?.ToArray(), together.ClusterCenters?.ToArray());
        Assert.Throws<ArgumentException>(() => together.PartialFit(new Matrix<double>(4, 2)));
    }
}
