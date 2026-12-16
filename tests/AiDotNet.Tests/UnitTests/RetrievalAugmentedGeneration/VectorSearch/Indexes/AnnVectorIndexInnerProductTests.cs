using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.LinearAlgebra;
using AiDotNet.RetrievalAugmentedGeneration.VectorSearch.Indexes;
using Xunit;

namespace AiDotNetTests.UnitTests.RetrievalAugmentedGeneration.VectorSearch.Indexes
{
    /// <summary>
    /// Regression tests for issue #2976: raw inner-product PQ / IVF-PQ recall on <see cref="AnnVectorIndex{T}"/>.
    /// Reproduces the issue's benchmark (3000 vectors, d = 32, 30 Gaussian clusters shifted by +0.5, 60 queries,
    /// nlist 32, nprobe 8, m 8, ksub 256, seed 42), where recall@10 was 0.22 (PQ) and 0.008 (IVF-PQ) against
    /// faiss's 0.62 for both. The expected recalls come from faiss itself on the same data.
    /// </summary>
    public class AnnVectorIndexInnerProductTests
    {
        private const int Dim = 32;
        private const int Count = 3000;
        private const int Queries = 60;
        private const int ClusterCount = 30;
        private const int K = 10;

        // Drawn with the shared ReferenceLcg(2976) exactly as the faiss reference script does: 30 centers 0.5 N(0, I),
        // then each vector picks a center (floor(30 u)) and adds N(0, I) + 0.5.
        private static (double[][] data, double[][] queries) MakeData()
        {
            var rng = new AiDotNet.Tests.IntegrationTests.AnomalyDetection.ReferenceLcg(2976);
            var centers = new double[ClusterCount][];
            for (int c = 0; c < ClusterCount; c++)
            {
                centers[c] = new double[Dim];
                for (int d = 0; d < Dim; d++) centers[c][d] = 0.5 * rng.Normal();
            }

            double[] Sample()
            {
                var center = centers[Math.Min((int)(rng.Uniform() * ClusterCount), ClusterCount - 1)];
                var v = new double[Dim];
                for (int d = 0; d < Dim; d++) v[d] = center[d] + rng.Normal() + 0.5;
                return v;
            }

            var data = new double[Count][];
            for (int i = 0; i < Count; i++) data[i] = Sample();
            var queries = new double[Queries][];
            for (int i = 0; i < Queries; i++) queries[i] = Sample();
            return (data, queries);
        }

        private static double Dot(double[] a, double[] b)
        {
            double s = 0.0;
            for (int i = 0; i < a.Length; i++) s += a[i] * b[i];
            return s;
        }

        // Review regression: candidates must be ranked by (approximate) inner product, not by L2 to a scaled query.
        // Stored (1, 1000) and (0, 0) .. (0, 6), query (1, 0), k = 1: the target's inner product is 1 and every
        // distractor's is 0, but ||lambda q - x||^2 ranks all seven distractors ahead of the target (its ||x||^2 is
        // 10^6), so a scaled-L2 pool of 4 never contained it and the exact re-rank could not recover it.
        [Theory]
        [InlineData(AnnVectorIndexType.Pq)]
        [InlineData(AnnVectorIndexType.IvfPq)]
        public void InnerProductQuantizedIndexes_LargeNormDoesNotHideTheBestInnerProductMatch(AnnVectorIndexType type)
        {
            var index = new AnnVectorIndex<double>(
                type, 2, AnnVectorMetric.InnerProduct, nlist: 2, nprobe: 1, m: 2, ksub: 8, seed: 42);
            index.Add("target", new Vector<double>(new[] { 1.0, 1000.0 }));
            for (int j = 0; j <= 6; j++)
                index.Add("d" + j, new Vector<double>(new[] { 0.0, j }));

            var results = index.Search(new Vector<double>(new[] { 1.0, 0.0 }), 1);

            var hit = Assert.Single(results);
            Assert.Equal("target", hit.Id);
            Assert.Equal(1.0, hit.Score, 10);
        }

        // faiss-cpu 1.16.1 on this exact data (float32, one thread): IndexPQ(32, M=8, nbits=8, METRIC_INNER_PRODUCT)
        // recall@10 = 0.6483; IndexIVFPQ(IndexFlatIP, 32, nlist=32, M=8, nbits=8, METRIC_INNER_PRODUCT) with
        // nprobe 8 recall@10 = 0.6200. The buggy inner-product path gave 0.22 / 0.008 on the issue's benchmark.
        [Theory]
        [InlineData(AnnVectorIndexType.Pq, 0.6483)]
        [InlineData(AnnVectorIndexType.IvfPq, 0.6200)]
        public void InnerProductQuantizedIndexes_RecallMatchesFaissAndScoresAreExactInnerProducts(AnnVectorIndexType type,
            double faissRecall)
        {
            var (data, queries) = MakeData();
            var index = new AnnVectorIndex<double>(
                type, Dim, AnnVectorMetric.InnerProduct, nlist: 32, nprobe: 8, m: 8, ksub: 256, seed: 42);
            var byId = new Dictionary<string, double[]>();
            for (int i = 0; i < data.Length; i++)
            {
                string id = "v" + i;
                byId[id] = data[i];
                index.Add(id, new Vector<double>(data[i]));
            }

            double hits = 0.0;
            foreach (var q in queries)
            {
                var truth = new HashSet<string>(
                    byId.OrderByDescending(kv => Dot(q, kv.Value)).Take(K).Select(kv => kv.Key));

                var results = index.Search(new Vector<double>(q), K);

                Assert.Equal(K, results.Count);
                for (int r = 0; r < results.Count; r++)
                {
                    // Scores are the true inner products, best first.
                    Assert.Equal(Dot(q, byId[results[r].Id]), results[r].Score, 3);
                    if (r > 0) Assert.True(results[r - 1].Score >= results[r].Score);
                }

                hits += results.Count(r => truth.Contains(r.Id));
            }

            double recall = hits / (Queries * K);
            // At least faiss's recall on the same data, less a small allowance for k-means initialisation differences.
            Assert.True(recall >= faissRecall - 0.03,
                $"{type} inner-product recall@10 = {recall:F3}, faiss reaches {faissRecall:F4}.");
        }
    }
}
